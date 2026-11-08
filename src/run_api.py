"""Τρέχει ΕΝΑ μοντέλο με ΕΝΑ prompt σε ΕΝΑ κομμάτι των δεδομένων και γράφει τις προβλέψεις
στο data/preds, σε κοινή μορφή για όλα τα μοντέλα.

Παραδείγματα:
  python src/run_api.py --model gemini --prompt zs_el_full --data data/dokimastika_posts.csv --split train
  python src/run_api.py --model openai --prompt zs_el_full --data data/dokimastika_posts.csv --split train --limit 5
  python src/run_api.py --model dummy  --prompt zs_el_full --data data/dokimastika_posts.csv --split all

Χαρακτηριστικά:
  - Γράφει κάθε ανάρτηση μόλις τελειώσει. Αν διακοπεί, το ξανατρέχεις και συνεχίζει από εκεί που σταμάτησε.
  - Αν ο πάροχος ζητήσει αναμονή ή υπάρξει σφάλμα δικτύου, ξαναδοκιμάζει (έως 5 φορές, με αυξανόμενη αναμονή).
  - Αν μια ανάρτηση αποτύχει οριστικά, γράφεται το σφάλμα και η εκτέλεση συνεχίζει.
  - Οι 2 πρώτες κλήσεις είναι προθέρμανση και δεν καταγράφονται (για σωστό χρόνο απόκρισης).
"""
import argparse
import csv
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import get_prompt, build_system, build_user, LABELS   # noqa: E402
from labels import parse_answer                                    # noqa: E402
from providers import get_provider, cost_usd                       # noqa: E402

COLUMNS = ["id", "pred", "conf", "p_positive", "p_negative", "p_neutral",
           "raw_answer", "valid", "error",
           "tokens_in", "tokens_out", "tokens_thought", "latency_s", "cost_usd",
           "model", "model_version", "prompt", "with_parent", "run", "run_at"]


def load_data(path):
    """Διαβάζει τα δεδομένα. Χρειάζονται στήλες id, text, label, split και στόχος (target ή keyword)."""
    df = pd.read_csv(path, keep_default_na=False, dtype={"id": str})
    if "target" not in df.columns and "keyword" in df.columns:
        df = df.rename(columns={"keyword": "target"})
    missing = {"id", "text", "target", "label", "split"} - set(df.columns)
    if missing:
        raise SystemExit(f"Λείπουν στήλες από το {path}: {', '.join(sorted(missing))}")
    if df["id"].duplicated().any():
        raise SystemExit("Υπάρχουν διπλά id στα δεδομένα.")
    return df


def pick_shots(df, k, seed):
    """k παραδείγματα few-shot ΜΟΝΟ από το train, ισόποσα ανά ετικέτα όσο γίνεται."""
    train = df[df["split"] == "train"]
    rnd = random.Random(seed)
    by_label = {lab: train[train["label"] == lab].index.tolist() for lab in LABELS}
    chosen = []
    while len(chosen) < k and any(by_label.values()):
        for lab in LABELS:
            if by_label[lab] and len(chosen) < k:
                chosen.append(by_label[lab].pop(rnd.randrange(len(by_label[lab]))))
    rnd.shuffle(chosen)
    return [(train.at[i, "target"], train.at[i, "text"], train.at[i, "label"]) for i in chosen], \
           set(train.loc[chosen, "id"])


def call_with_retry(provider, system, user, prompt_name, tries=5):
    wait = 2.0
    for attempt in range(1, tries + 1):
        try:
            t0 = time.perf_counter()
            out = provider.classify(system, user, prompt_name)
            return out, time.perf_counter() - t0, None
        except SystemExit:
            raise
        except Exception as e:          # σφάλμα δικτύου, όριο ρυθμού κ.λπ.
            if attempt == tries:
                return None, None, f"{type(e).__name__}: {str(e)[:300]}"
            time.sleep(wait)
            wait *= 2


def main():
    ap = argparse.ArgumentParser(description="Εκτέλεση ενός μοντέλου μέσω API")
    ap.add_argument("--model", required=True, help="openai, gemini, jev ή dummy")
    ap.add_argument("--prompt", required=True, help="όνομα prompt από το prompts.py")
    ap.add_argument("--data", required=True, help="αρχείο δεδομένων (CSV)")
    ap.add_argument("--split", required=True, help="train, validation, test, all, ή π.χ. validation,test")
    ap.add_argument("--limit", type=int, default=None, help="μόνο οι πρώτες N αναρτήσεις (για δοκιμή)")
    ap.add_argument("--with-parent", action="store_true", help="με την αρχική ανάρτηση (μόνο για το ΕΕ4)")
    ap.add_argument("--shots", type=int, default=0, help="παραδείγματα few-shot από το train")
    ap.add_argument("--shot-seed", type=int, default=0)
    ap.add_argument("--run", type=int, default=1, help="αριθμός επανάληψης (για μέτρηση αστάθειας)")
    ap.add_argument("--tag", default="", help="προαιρετική ετικέτα στο όνομα του αρχείου (π.χ. dokimi)")
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    load_dotenv()
    get_prompt(args.prompt)
    df = load_data(args.data)

    shots, shot_ids = ([], set())
    prompt_label = args.prompt
    if args.shots:
        shots, shot_ids = pick_shots(df, args.shots, args.shot_seed)
        prompt_label = f"{args.prompt}+fs{args.shots}s{args.shot_seed}"
    if args.with_parent:
        prompt_label += "+parent"
    system = build_system(args.prompt, shots)

    splits = None if args.split == "all" else set(args.split.split(","))
    rows = df if splits is None else df[df["split"].isin(splits)]
    rows = rows[~rows["id"].isin(shot_ids)]        # ποτέ πρόβλεψη σε ανάρτηση που είναι παράδειγμα
    if args.limit:
        rows = rows.head(args.limit)
    if rows.empty:
        raise SystemExit("Δεν βρέθηκαν αναρτήσεις για αυτό το split.")

    name = f"{args.model}__{prompt_label.replace('+', '_')}"
    if args.run > 1:
        name += f"__run{args.run}"
    if args.tag:
        name += f"__{args.tag}"
    out_path = Path("data/preds") / f"{name}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done = set()
    if out_path.exists():
        prev = pd.read_csv(out_path, dtype={"id": str}, keep_default_na=False)
        done = set(prev.loc[prev["error"] == "", "id"])
        if (prev["error"] != "").any():   # ξαναγράφουμε χωρίς τις αποτυχημένες, για να ξαναδοκιμαστούν
            prev[prev["error"] == ""].to_csv(out_path, index=False)
    todo = rows[~rows["id"].isin(done)]

    print(f"Μοντέλο: {args.model} · prompt: {prompt_label} · αρχείο: {out_path}")
    print(f"Αναρτήσεις: {len(rows)} · ήδη έτοιμες: {len(rows) - len(todo)} · για εκτέλεση: {len(todo)}")
    if todo.empty:
        print("Τίποτα να γίνει.")
        return

    provider = get_provider(args.model)
    for _ in range(args.warmup):                      # προθέρμανση, δεν καταγράφεται
        call_with_retry(provider, system, build_user(args.prompt, todo.iloc[0], args.with_parent), args.prompt)

    new_file = not out_path.exists()
    answers = get_prompt(args.prompt)["answers"]
    n_ok = n_err = n_invalid = 0
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        if new_file:
            w.writeheader()
        for i, (_, row) in enumerate(todo.iterrows(), 1):
            user = build_user(args.prompt, row, args.with_parent)
            out, dt, err = call_with_retry(provider, system, user, args.prompt)
            rec = {c: "" for c in COLUMNS}
            rec.update({"id": row["id"], "model": args.model, "prompt": prompt_label,
                        "with_parent": int(args.with_parent), "run": args.run,
                        "run_at": datetime.now().isoformat(timespec="seconds")})
            if err:
                rec["error"] = err
                n_err += 1
            else:
                pred = parse_answer(out["raw_answer"], answers)
                rec.update({k: ("" if out[k] is None else out[k]) for k in
                            ["p_positive", "p_negative", "p_neutral", "conf",
                             "tokens_in", "tokens_out", "tokens_thought", "model_version"]})
                rec["raw_answer"] = (out["raw_answer"] or "").strip()
                rec["pred"] = pred or ""
                rec["valid"] = int(pred is not None)
                rec["latency_s"] = round(dt, 4)
                c = cost_usd(args.model, out["tokens_in"], out["tokens_out"], out["tokens_thought"])
                rec["cost_usd"] = "" if c is None else c
                n_ok += 1
                n_invalid += int(pred is None)
            w.writerow(rec)
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} · σφάλματα: {n_err} · άκυρες απαντήσεις: {n_invalid}")

    print(f"\nΤέλος. Επιτυχείς: {n_ok} · σφάλματα: {n_err} · άκυρες απαντήσεις: {n_invalid}")
    if n_err:
        print("Ξανατρέξε την ίδια εντολή για να ξαναδοκιμαστούν μόνο όσες απέτυχαν.")


if __name__ == "__main__":
    main()
