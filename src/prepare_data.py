"""Φάση 2 · Από τις εξαγωγές του Mentionlytics (data/raw/*.xlsx) στο καθαρό σύνολο data/dataset.csv.

Χρήση (από τον φάκελο diplomatiki):
  python src/prepare_data.py

Βήματα (με τη σειρά, και καταγραφή πόσες γραμμές φεύγουν σε καθένα):
  1. Ένωση όλων των αρχείων, μόνο οι στήλες που χρειαζόμαστε (ποτέ προφίλ, τοποθεσία, links, engagement)
  2. Διπλές γραμμές (ίδιο ID) έξω
  3. Μόνο Language = el
  4. Retweets έξω (Category = Retweets ή κείμενο που αρχίζει με «RT @»)
  5. Χωρίς ετικέτα έξω
  6. Κείμενο: Content, ή Title όταν το Content είναι κενό. Στα άρθρα (News, Websites) μπαίνει μπροστά ο τίτλος.
     Πολύ μεγάλα κείμενα κόβονται στους ~1.000 χαρακτήρες. Κενά κείμενα έξω.
  7. Ανωνυμοποίηση: @ονόματα → @user, links → <link>
  8. Διπλά κείμενα έξω (μετά από κανονικοποίηση). Κρατιέται η παλιότερη εμφάνιση, ώστε διπλό ανάμεσα
     σε παλιά και νέα περίοδο να μένει στο train και να μη διαρρέει στο test.
  9. Διαχωρισμός ανά χρονικό παράθυρο: παλιότερα παράθυρα → train, νεότερα → validation και test
     (τυχαία, ισόποσα ανά πρόσωπο και ετικέτα, σταθερός σπόρος 42).
"""
import argparse
import re
import sys
import unicodedata
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/dataset.csv")
REPORT = Path("data/prepare_report.md")

KEEP = ["ID", "Date", "Channel", "Category", "Language", "Tracker", "Keyword", "Title", "Content", "Sentiment"]
LABELS = {"positive", "negative", "neutral"}
SPLIT_DATE = "2026-06-01"     # πριν → train, μετά → validation/test
N_VALIDATION = 1000
MAX_CHARS = 1000
SEED = 42

GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
# Λατινικά γράμματα που μοιάζουν με ελληνικά (π.χ. το «X» στο «Xάρης»)
HOMOGLYPHS = str.maketrans("ABEHIKMNOPTXYZaeiokopxy", "ΑΒΕΗΙΚΜΝΟΡΤΧΥΖαειοκορχυ")


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def fix_greek_name(name):
    """Διορθώνει λατινικά γράμματα μέσα σε ελληνικές λέξεις (μόνο σε λέξεις που έχουν ήδη ελληνικά)."""
    words = []
    for w in nfc(name).split(" "):
        words.append(w.translate(HOMOGLYPHS) if GREEK.search(w) else w)
    return " ".join(words)


def anonymize(text):
    text = re.sub(r"https?://\S+|www\.\S+", "<link>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "<email>", text)                 # email
    text = re.sub(r"(?<![\w@])@[A-Za-z0-9_\.]{1,50}", "@user", text)            # @ονόματα χρηστών
    text = re.sub(r"@user(?=\w)", "@user ", text)                                 # κενό αν κολλάει σε λέξη
    return text


def cut(text, n=MAX_CHARS):
    if len(text) <= n:
        return text, False
    short = text[:n]
    if " " in short[-80:]:
        short = short[: short.rfind(" ")]
    return short.rstrip() + " …", True


def norm_for_dupes(text):
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")      # χωρίς τόνους
    t = re.sub(r"<link>|<email>|@user", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)                                        # χωρίς σημεία στίξης και emoji
    return re.sub(r"\s+", " ", t).strip()


def person_from_file(name):
    return nfc(Path(name).stem).split("_-_")[0].split(" - ")[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(RAW))
    args = ap.parse_args()
    files = sorted(Path(args.raw).glob("*.xlsx"))
    if not files:
        raise SystemExit(f"Δεν βρέθηκαν αρχεία .xlsx στο {args.raw}")

    log = []

    def step(msg, df):
        log.append((msg, len(df)))
        print(f"  {msg:<62} {len(df):>6}")

    print("Καθαρισμός:")
    parts = []
    for f in files:
        d = pd.read_excel(f, sheet_name="mentions", dtype={"ID": str})
        missing = set(KEEP) - set(d.columns)
        if missing:
            raise SystemExit(f"Στο {f.name} λείπουν στήλες: {', '.join(sorted(missing))}")
        d = d[KEEP].copy()
        d["source_file"] = nfc(f.stem)
        d["person"] = person_from_file(f.name)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    step(f"1. Όλα τα αρχεία ({len(files)})", df)

    df = df.drop_duplicates("ID")
    step("2. Χωρίς διπλές γραμμές (ίδιο ID)", df)

    df = df[df["Language"].astype(str).str.strip().str.lower() == "el"]
    step("3. Μόνο ελληνικά", df)

    for c in ["Content", "Title", "Category", "Channel", "Tracker", "Keyword"]:
        df[c] = df[c].fillna("").map(nfc).str.strip()
    is_rt = (df["Category"] == "Retweets") | df["Content"].str.match(r"^RT @")
    df = df[~is_rt]
    step("4. Χωρίς retweets", df)

    df["label"] = df["Sentiment"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(LABELS)]
    step("5. Με έγκυρη ετικέτα", df)

    df["_body"] = df["Content"].where(df["Content"] != "", df["Title"])   # το σώμα, χωρίς τον τίτλο, για τα διπλά
    texts, truncated = [], []
    for _, r in df.iterrows():
        content, title = r["Content"], r["Title"]
        body = content if content else title
        if r["Category"] in ("News", "Websites") and title and content and not content.startswith(title[:40]):
            body_cut, tr = cut(content, MAX_CHARS)
            body = f"{title}\n{body_cut}"
        else:
            body, tr = cut(body, MAX_CHARS)
        texts.append(body)
        truncated.append(tr)
    df["text"] = texts
    df["truncated"] = truncated
    df = df[df["text"].str.strip() != ""]
    step("6. Με κείμενο (κενά έξω, μεγάλα κομμένα)", df)

    df["text"] = df["text"].map(anonymize)
    df["date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.sort_values("date", kind="stable")
    # Διπλά: ίδιο κείμενο ή ίδιο σώμα άρθρου με άλλον τίτλο (αναδημοσιεύσεις σε άλλα sites)
    df["_norm"] = df["text"].map(norm_for_dupes)
    df["_norm_body"] = df["_body"].map(lambda t: norm_for_dupes(anonymize(t))[:600])
    df = df[df["_norm"] != ""]
    key = df["_norm_body"].where(df["_norm_body"].str.len() >= 30, df["_norm"])   # πολύ σύντομα: ολόκληρο το κείμενο
    df["_key"] = key + " || " + df["Tracker"]     # ίδιο κείμενο για άλλον στόχο δεν είναι διπλό (άλλη ερώτηση)
    groups = df.groupby("_key")["label"].nunique()
    conflicts = int((groups > 1).sum())
    n_dup_groups = int((df.groupby("_key").size() > 1).sum())
    # Οι ομάδες με διαφορετικές ετικέτες, για έλεγχο με το χέρι (data/conflicts.csv, εκτός GitHub)
    conf = df[df["_key"].isin(groups[groups > 1].index)].copy()
    conf["group"] = conf.groupby("_key", sort=False).ngroup()
    conf[["group", "ID", "date", "Tracker", "Channel", "label", "text"]].to_csv(
        "data/conflicts.csv", index=False)
    # Σήμανση: η ανάρτηση που κρατιέται έχει διπλά με άλλη ετικέτα. Μένει στα δεδομένα·
    # η αξιολόγηση δίνει νούμερα με και χωρίς αυτές (evaluate.py --no-conflicts).
    df["label_conflict"] = df["_key"].map(groups > 1).fillna(False).astype(bool)
    df = df.drop_duplicates("_key", keep="first")
    df = df.drop_duplicates(["_norm", "Tracker"], keep="first")
    n_nodate = int(df["date"].isna().sum())
    if n_nodate:
        print(f"  ⚠ {n_nodate} αναρτήσεις χωρίς ημερομηνία: βγαίνουν, γιατί δεν μπορούν να μπουν σε χρονικό παράθυρο")
        df = df[df["date"].notna()]
    step("7-8. Ανωνυμοποίηση και χωρίς διπλά κείμενα", df)

    df["target"] = df["Tracker"].map(fix_greek_name)
    df["phenomenon"] = ""
    has_latin = df["text"].str.contains(r"[A-Za-z]{3,}")
    df.loc[~df["text"].str.contains(GREEK) & has_latin, "phenomenon"] = "greeklish_candidate"

    # 9. Διαχωρισμός ανά χρονικό παράθυρο
    early = df["date"] < pd.Timestamp(SPLIT_DATE)
    df["split"] = ""
    df.loc[early, "split"] = "train"
    late = df[~early]
    frac = min(1.0, N_VALIDATION / max(len(late), 1))
    val_idx = late.groupby(["person", "label"]).sample(frac=frac, random_state=SEED).index
    df.loc[late.index, "split"] = "test"
    df.loc[val_idx, "split"] = "validation"

    # Ασφάλεια: κανένα κείμενο του validation/test να μην υπάρχει και στο train (ούτε για άλλον στόχο)
    seen = set(df.loc[df["split"] == "train", "_norm"]) | set(df.loc[df["split"] == "train", "_norm_body"])
    leak = (df["split"] != "train") & (df["_norm"].isin(seen) | df["_norm_body"].isin(seen))
    if leak.any():
        print(f"  Αφαιρέθηκαν {int(leak.sum())} αναρτήσεις validation/test με κείμενο που υπάρχει και στο train")
        log.append(("Αφαίρεση κειμένων validation/test που υπάρχουν στο train", int(len(df) - leak.sum())))
        df = df[~leak]

    df = df.rename(columns={"ID": "id", "Channel": "channel", "Category": "category", "Keyword": "keyword"})
    out_cols = ["id", "date", "source_file", "person", "channel", "category", "target", "keyword",
                "text", "label", "split", "phenomenon", "truncated", "label_conflict"]
    df = df[out_cols].sort_values(["split", "date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    # Αναφορά (εσωτερική, μένει στο data/)
    dist = pd.crosstab(df["split"], df["label"], margins=True, margins_name="σύνολο")
    pct = pd.crosstab(df["split"], df["label"], normalize="index").round(3)
    per = pd.crosstab([df["split"], df["person"]], df["label"])
    lines = ["# Αναφορά προετοιμασίας δεδομένων", "", "## Βήματα", "", "| Βήμα | Γραμμές |", "| --- | --- |"]
    lines += [f"| {m} | {n} |" for m, n in log]
    lines += ["", f"Ομάδες διπλών κειμένων: {n_dup_groups} · από αυτές με διαφορετική ετικέτα: {conflicts}",
              "(Ως διπλά μετρούν και αναδημοσιεύσεις του ίδιου άρθρου με άλλον τίτλο.)",
              "Αναρτήσεις με αντιφατική ετικέτα στα διπλά τους (label_conflict) ανά κομμάτι: "
              + ", ".join(f"{k} {v}" for k, v in df.groupby("split")["label_conflict"].sum().items()),
              f"Κομμένα μεγάλα κείμενα: {int(df['truncated'].sum())}",
              f"Πιθανά greeklish (χωρίς ελληνικά γράμματα): {int((df['phenomenon'] == 'greeklish_candidate').sum())}",
              "", "## Κατανομή ανά κομμάτι", "", dist.to_string(),
              "", pct.to_string(), "", "## Ανά πρόσωπο", "", per.to_string(),
              "", "## Ανά κανάλι", "", pd.crosstab(df["split"], df["channel"]).to_string(),
              "", "## Στόχοι", "", df["target"].value_counts().to_string()]
    REPORT.write_text("\n".join(lines), encoding="utf-8")

    print(f"\nΑποθηκεύτηκε: {OUT} ({len(df)} αναρτήσεις) · αναφορά: {REPORT}")
    print("\nΚατανομή ανά κομμάτι:")
    print(dist.to_string())
    print("\nΠοσοστά:")
    print(pct.to_string())
    print(f"\nΔιπλά κείμενα με διαφορετική ετικέτα: {conflicts} · κομμένα: {int(df['truncated'].sum())}"
          f" · πιθανά greeklish: {int((df['phenomenon'] == 'greeklish_candidate').sum())}")


if __name__ == "__main__":
    main()
