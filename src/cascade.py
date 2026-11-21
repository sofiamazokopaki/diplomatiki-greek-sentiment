"""Καταρράκτης και συμβούλιο από τα αρχεία προβλέψεων (data/preds). Δεν καλεί κανένα μοντέλο.

Η ιδέα (ίδια με το πιλοτικό, FrugalGPT):
  1. Απαντά πρώτα το φθηνό μοντέλο (πρώτο στάδιο) με ετικέτα και βεβαιότητα.
  2. Αν η βεβαιότητα είναι ≥ τ, κρατάμε την απάντησή του.
  3. Αλλιώς αποφασίζει το συμβούλιο με ζυγισμένη ψήφο. Τα βάρη είναι το macro-F1 κάθε μέλους στο validation.
     Η απάντηση του πρώτου σταδίου έχει ήδη πληρωθεί, οπότε μπορεί να ψηφίζει χωρίς επιπλέον κόστος.

Κανόνες (από το πιλοτικό):
  - Το τ και τα βάρη επιλέγονται ΜΟΝΟ στο validation. Το test μόνο για την αναφορά.
  - Το τ είναι το μικρότερο που κρατά το macro-F1 εντός ΑΝΟΧΗΣ από το «συμβούλιο πάντα» στο validation.
  - Η σταθερότητα του τ ελέγχεται με επαναδειγματοληψία (bootstrap) του validation.
  - Χωρίς βαθμονόμηση: είναι μονότονη, άρα δεν αλλάζει ποια posts κλιμακώνονται (βλ. πιλοτικό §11.2).

Κόστος: πρώτο στάδιο σε όλα + μέλη του συμβουλίου μόνο στα κλιμακωμένα. Χρόνος: πρώτο στάδιο +
το πιο αργό μέλος του συμβουλίου (τα μέλη καλούνται παράλληλα) στα κλιμακωμένα.

Χρήση:
  python src/cascade.py
  python src/cascade.py --first openai__zs_en_target      (άλλο πρώτο στάδιο, για σύγκριση)
"""
import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import load, macro_prf, bootstrap_f1, mcnemar_exact   # noqa: E402

DATA = "data/dataset.csv"
TOLERANCE = 0.02
TAUS = [round(0.30 + 0.01 * i, 2) for i in range(71)]     # 0,30 … 1,00

MODELS = {
    "jev": "jev__zs_el_target",
    "gemini": "gemini__zs_el_target_fs6s0",
    "openai": "openai__zs_en_target",
}
COUNCILS = {
    "Gemini": ["gemini"],
    "Gemini+OpenAI+πρώτο στάδιο": ["gemini", "openai", "FIRST"],
}


def table(split, files):
    """Ένας πίνακας ανά split: label + για κάθε μοντέλο pred, conf, cost, latency."""
    gold = pd.read_csv(DATA, keep_default_na=False, dtype={"id": str})
    gold = gold[gold["split"] == split][["id", "label"]]
    t = gold.copy()
    for key, name in files.items():
        _, df = load(name, gold)
        df = df[["id", "pred", "conf", "cost_usd", "latency_s"]].rename(
            columns=lambda c: c if c == "id" else f"{key}_{c}")
        t = t.merge(df, on="id", how="inner")
    return t.reset_index(drop=True)


def weights(val, keys):
    return {k: macro_prf(val["label"].tolist(), val[f"{k}_pred"].tolist())[2] for k in keys}


def council_vote(t, members, w):
    """Ζυγισμένη ψήφος. Ισοπαλία → το μέλος με το μεγαλύτερο βάρος."""
    order = sorted(members, key=lambda k: -w[k])
    out = []
    for _, r in t.iterrows():
        score = {}
        for k in members:
            score[r[f"{k}_pred"]] = score.get(r[f"{k}_pred"], 0) + w[k]
        best = max(score.values())
        out.append(next(r[f"{k}_pred"] for k in order if score[r[f"{k}_pred"]] == best))
    return pd.Series(out, index=t.index)


def run(t, first, members, w, tau):
    """Προβλέψεις, ποσοστό κλιμάκωσης, κόστος/1000 και μέσος χρόνος για ένα τ."""
    council = council_vote(t, members, w)
    esc = t[f"{first}_conf"].fillna(0) < tau
    pred = t[f"{first}_pred"].where(~esc, council)
    paid = [k for k in members if k != first]
    cost = t[f"{first}_cost_usd"] + esc * sum(t[f"{k}_cost_usd"] for k in paid)
    lat = t[f"{first}_latency_s"] + esc * (t[[f"{k}_latency_s" for k in paid]].max(axis=1) if paid else 0)
    return pred, esc.mean(), 1000 * cost.mean(), lat.mean()


def f1(y, p):
    return macro_prf(list(y), list(p))[2]


def choose_tau(t, first, members, w):
    target = f1(t["label"], council_vote(t, members, w)) - TOLERANCE
    for tau in TAUS:
        if f1(t["label"], run(t, first, members, w, tau)[0]) >= target:
            return tau
    return 1.0


def tau_stability(val, first, members, w, n=300, seed=0):
    rnd = random.Random(seed)
    taus = []
    for _ in range(n):
        s = val.iloc[[rnd.randrange(len(val)) for _ in range(len(val))]].reset_index(drop=True)
        taus.append(choose_tau(s, first, members, w))
    return pd.Series(taus)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="jev", help="κλειδί πρώτου σταδίου (jev ή openai)")
    args = ap.parse_args()
    first = args.first
    keys = list(MODELS)

    val, test = table("validation", MODELS), table("test", MODELS)
    w = weights(val, keys)
    print("Βάρη (macro-F1 στο validation):", {k: round(v, 3) for k, v in w.items()})
    print(f"Πρώτο στάδιο: {first} · ανοχή: {TOLERANCE}\n")

    rows, curves = [], []
    for k in keys:   # κάθε μοντέλο μόνο του, για αναφορά
        rows.append({"σύστημα": f"{k} μόνο", "τ": None, "κλιμάκωση_%": None,
                     "F1_test": round(f1(test["label"], test[f"{k}_pred"]), 3),
                     "F1_95%": "[{:.2f}, {:.2f}]".format(*bootstrap_f1(test["label"].tolist(), test[f"{k}_pred"].tolist())),
                     "$_ανά_1000": round(1000 * test[f"{k}_cost_usd"].mean(), 4),
                     "χρόνος_s": round(test[f"{k}_latency_s"].mean(), 3)})

    best_pred = {}
    for cname, raw in COUNCILS.items():
        members = [first if m == "FIRST" else m for m in raw]
        members = list(dict.fromkeys(members))
        always = council_vote(test, members, w)
        paid = [k for k in members if k != first]
        rows.append({"σύστημα": f"συμβούλιο πάντα: {cname}", "τ": None, "κλιμάκωση_%": 100.0,
                     "F1_test": round(f1(test["label"], always), 3),
                     "F1_95%": "[{:.2f}, {:.2f}]".format(*bootstrap_f1(test["label"].tolist(), always.tolist())),
                     "$_ανά_1000": round(1000 * sum(test[f"{k}_cost_usd"] for k in set(members)).mean(), 4),
                     "χρόνος_s": round(test[[f"{k}_latency_s" for k in members]].max(axis=1).mean(), 3)})

        tau = choose_tau(val, first, members, w)
        pred, esc, cost, lat = run(test, first, members, w, tau)
        best_pred[cname] = pred
        rows.append({"σύστημα": f"καταρράκτης: {first} → {cname}", "τ": tau, "κλιμάκωση_%": round(100 * esc, 1),
                     "F1_test": round(f1(test["label"], pred), 3),
                     "F1_95%": "[{:.2f}, {:.2f}]".format(*bootstrap_f1(test["label"].tolist(), pred.tolist())),
                     "$_ανά_1000": round(cost, 4), "χρόνος_s": round(lat, 3)})

        stab = tau_stability(val, first, members, w)
        esc_range = [round(100 * (val[f"{first}_conf"].fillna(0) < q).mean(), 1) for q in stab.quantile([0.05, 0.95])]
        print(f"[{cname}] τ = {tau} · σταθερότητα (300 bootstrap του validation): "
              f"90% των τ στο [{stab.quantile(0.05):.2f}, {stab.quantile(0.95):.2f}] → κλιμάκωση {esc_range[0]}–{esc_range[1]}%")

        for tt in TAUS[::2] + [1.0]:
            p, e, c, l = run(test, first, members, w, tt)
            curves.append({"συμβούλιο": cname, "τ": tt, "κλιμάκωση_%": round(100 * e, 1),
                           "F1_test": round(f1(test["label"], p), 3), "$_ανά_1000": round(c, 4)})

    pd.set_option("display.width", 250)
    print("\n=== Test ===")
    print(pd.DataFrame(rows).to_string(index=False))
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/cascade_summary.csv", index=False)

    # Στατιστικοί έλεγχοι στο test (McNemar, ίδιες αναρτήσεις)
    print("\n=== McNemar στο test ===")
    y = test["label"]
    comps = [(f"καταρράκτης→{c}", best_pred[c], "gemini μόνο", test["gemini_pred"]) for c in best_pred]
    comps += [(f"καταρράκτης→{c}", best_pred[c], f"{first} μόνο", test[f"{first}_pred"]) for c in best_pred]
    for na, a, nb, b in comps:
        ca, cb = (a == y), (b == y)
        oa, ob = int((ca & ~cb).sum()), int((~ca & cb).sum())
        print(f"{na} έναντι {nb}: σωστό μόνο το Α {oa} · μόνο το Β {ob} · p = {mcnemar_exact(oa, ob):.3f}")

    out = Path("results/cascade_curve.csv")
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(curves).to_csv(out, index=False)
    print(f"\nΚαμπύλη ποιότητας-κόστους ανά τ: {out}")


if __name__ == "__main__":
    main()
