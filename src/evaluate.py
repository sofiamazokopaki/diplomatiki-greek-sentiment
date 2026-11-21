"""Μετρικές από τα αρχεία προβλέψεων (data/preds). Δεν καλεί κανένα μοντέλο.

Παραδείγματα:
  python src/evaluate.py --data data/dokimastika_posts.csv --split train
  python src/evaluate.py --data data/dokimastika_posts.csv --split train --pair openai__zs_el_full gemini__zs_el_full
  python src/evaluate.py --data data/dataset.csv --split validation --no-conflicts

Για κάθε αρχείο: πλήθος, έγκυρες απαντήσεις, σφάλματα, ορθότητα, macro-F1 (με 95% διάστημα bootstrap),
macro precision και recall, ECE (όπου υπάρχουν πιθανότητες), μέση βεβαιότητα, κόστος ανά 1.000,
χρόνος απόκρισης (μέσος και p95). Οι άκυρες απαντήσεις και τα σφάλματα μετρούν ως λάθη.
Με --pair: έλεγχος McNemar ανάμεσα σε δύο αρχεία, στις ίδιες αναρτήσεις.
"""
import argparse
import math
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import LABELS   # noqa: E402
from providers import PRICES, cost_usd   # noqa: E402

PRED_DIR = Path("data/preds")


def macro_prf(y, p):
    P, R, F = [], [], []
    for lab in LABELS:
        tp = sum(1 for a, b in zip(y, p) if a == lab and b == lab)
        fp = sum(1 for a, b in zip(y, p) if a != lab and b == lab)
        fn = sum(1 for a, b in zip(y, p) if a == lab and b != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        P.append(prec); R.append(rec); F.append(f1)
    present = [i for i, lab in enumerate(LABELS) if lab in y]   # μόνο ετικέτες που υπάρχουν στα δεδομένα
    k = len(present) or 1
    return (sum(P[i] for i in present) / k, sum(R[i] for i in present) / k, sum(F[i] for i in present) / k)


def bootstrap_f1(y, p, n=1000, seed=0):
    rnd = random.Random(seed)
    idx = range(len(y))
    vals = []
    for _ in range(n):
        s = [rnd.choice(idx) for _ in idx]
        vals.append(macro_prf([y[i] for i in s], [p[i] for i in s])[2])
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def ece(correct, conf, bins=10):
    pairs = [(c, k) for c, k in zip(conf, correct) if c == c]   # χωρίς κενές τιμές
    if not pairs:
        return None
    total = len(pairs)
    e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        grp = [(c, k) for c, k in pairs if (lo < c <= hi) or (b == 0 and c == 0)]
        if grp:
            e += len(grp) / total * abs(sum(k for _, k in grp) / len(grp) - sum(c for c, _ in grp) / len(grp))
    return e


def mcnemar_exact(b, c):
    """Ακριβής έλεγχος McNemar: b = σωστό μόνο το Α, c = σωστό μόνο το Β."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(name, gold):
    path = PRED_DIR / (name if name.endswith(".csv") else f"{name}.csv")
    df = pd.read_csv(path, dtype={"id": str}, keep_default_na=False)
    df = gold.merge(df, on="id", how="inner")
    for c in ["conf", "p_positive", "p_negative", "p_neutral", "latency_s", "cost_usd",
              "tokens_in", "tokens_out", "tokens_thought"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["correct"] = (df["pred"] == df["label"]).astype(int)
    # Το κόστος ξαναϋπολογίζεται από τα tokens με τις τρέχουσες τιμές του providers.py,
    # ώστε μια διόρθωση τιμής να περνά σε όλα τα αρχεία χωρίς νέα εκτέλεση.
    prov = path.stem.split("__")[0]
    if prov in PRICES and PRICES[prov]["in"] is not None:
        df["cost_usd"] = [cost_usd(prov, a or 0, b or 0, c or 0) if e == "" else float("nan")
                          for a, b, c, e in zip(df["tokens_in"].fillna(0), df["tokens_out"].fillna(0),
                                                df["tokens_thought"].fillna(0), df["error"])]
    return path.stem, df


def summarize(stem, df):
    y, p = df["label"].tolist(), df["pred"].tolist()
    prec, rec, f1 = macro_prf(y, p)
    lo, hi = bootstrap_f1(y, p) if len(df) >= 10 else (float("nan"), float("nan"))
    ok = df[df["error"] == ""]
    lat = ok["latency_s"].dropna()
    return {
        "αρχείο": stem, "n": len(df),
        "έγκυρες_%": round(100 * ok["valid"].astype(int).mean(), 1) if len(ok) else 0,
        "σφάλματα": int((df["error"] != "").sum()),
        "ορθότητα": round(df["correct"].mean(), 3),
        "macro_F1": round(f1, 3), "F1_95%": f"[{lo:.2f}, {hi:.2f}]",
        "precision": round(prec, 3), "recall": round(rec, 3),
        "ECE": None if (e := ece(df["correct"].tolist(), df["conf"].tolist())) is None else round(e, 3),
        "μέση_βεβαιότητα": None if df["conf"].isna().all() else round(df["conf"].mean(), 3),
        "$_ανά_1000": None if ok["cost_usd"].isna().all() else round(1000 * ok["cost_usd"].mean(), 4),
        "χρόνος_s": round(lat.mean(), 3) if len(lat) else None,
        "χρόνος_p95_s": round(lat.quantile(0.95), 3) if len(lat) else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--files", nargs="*", help="συγκεκριμένα αρχεία από το data/preds (χωρίς .csv)")
    ap.add_argument("--pair", nargs=2, metavar=("Α", "Β"))
    ap.add_argument("--by-phenomenon", action="store_true")
    ap.add_argument("--no-conflicts", action="store_true",
                    help="χωρίς τις αναρτήσεις με αντιφατική ετικέτα στα διπλά τους (label_conflict)")
    args = ap.parse_args()

    gold = pd.read_csv(args.data, keep_default_na=False, dtype={"id": str})
    if args.split != "all":
        gold = gold[gold["split"].isin(args.split.split(","))]
    if args.no_conflicts:
        if "label_conflict" not in gold.columns:
            raise SystemExit("Το αρχείο δεδομένων δεν έχει στήλη label_conflict (τρέξε ξανά το prepare_data.py).")
        n0 = len(gold)
        gold = gold[gold["label_conflict"].astype(str).str.lower() != "true"]
        print(f"Χωρίς αντιφατικές ετικέτες: {n0} → {len(gold)} αναρτήσεις\n")
    keep = ["id", "label"] + (["phenomenon"] if "phenomenon" in gold.columns else [])
    gold = gold[keep]

    if args.pair:
        (sa, a), (sb, b) = load(args.pair[0], gold), load(args.pair[1], gold)
        m = a[["id", "correct"]].merge(b[["id", "correct"]], on="id", suffixes=("_a", "_b"))
        only_a = int(((m.correct_a == 1) & (m.correct_b == 0)).sum())
        only_b = int(((m.correct_a == 0) & (m.correct_b == 1)).sum())
        print(f"{sa} έναντι {sb} · κοινές αναρτήσεις: {len(m)}")
        print(f"Σωστό μόνο το Α: {only_a} · σωστό μόνο το Β: {only_b} · McNemar p = {mcnemar_exact(only_a, only_b):.3f}")
        return

    names = args.files or sorted(f.stem for f in PRED_DIR.glob("*.csv"))
    if not names:
        raise SystemExit("Δεν υπάρχουν αρχεία στο data/preds.")
    rows = []
    for name in names:
        stem, df = load(name, gold)
        if df.empty:
            continue
        rows.append(summarize(stem, df))
        if args.by_phenomenon and "phenomenon" in df.columns:
            for ph, g in df.groupby("phenomenon"):
                print(f"  {stem} · {ph}: n={len(g)}, macro-F1={macro_prf(g.label.tolist(), g.pred.tolist())[2]:.3f}")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
