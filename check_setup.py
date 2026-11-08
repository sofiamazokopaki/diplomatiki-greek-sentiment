"""Έλεγχος ότι όλα είναι στη θέση τους. Δεν καλεί κανένα API, δεν κοστίζει τίποτα.
Χρήση:  python check_setup.py
"""
import os
import subprocess
import sys
from pathlib import Path

ok = True


def check(cond, good, bad):
    global ok
    print(("  ✔ " + good) if cond else ("  ✘ " + bad))
    ok = ok and cond


print("1. Αρχεία κώδικα")
for f in ["src/prompts.py", "src/labels.py", "src/providers.py", "src/run_api.py", "src/evaluate.py", "src/prepare_data.py"]:
    check(Path(f).exists(), f, f"λείπει το {f}")
dupes = [p.name for p in Path(".").rglob("*") if "(1)" in p.name or "(2)" in p.name]
check(not dupes, "κανένα διπλό αρχείο με «(1)»", f"διπλά αρχεία: {', '.join(dupes)}")

print("2. Ασφάλεια")
gi = Path(".gitignore").read_text(encoding="utf-8").splitlines() if Path(".gitignore").exists() else []
for line in [".env", "data/", "results/"]:
    check(line in [g.strip() for g in gi] and line in gi, f".gitignore αγνοεί το {line}",
          f".gitignore: λείπει (ή έχει κενά) η γραμμή {line}")
try:
    tracked = subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
    check(".env" not in tracked and not any(t.startswith("data/") for t in tracked),
          "το git δεν παρακολουθεί ούτε .env ούτε data/", "ΠΡΟΣΟΧΗ: το git παρακολουθεί .env ή data/")
except FileNotFoundError:
    print("  (το git δεν βρέθηκε, παραλείπεται)")

print("3. Κλειδιά (χωρίς να εμφανίζονται)")
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    check(False, "", "λείπει το python-dotenv")
for k in ["OPENAI_API_KEY", "GEMINI_API_KEY", "JEV_API_KEY"]:
    v = os.environ.get(k, "")
    check(bool(v) and v.isascii() and " " not in v, f"{k} υπάρχει",
          f"{k}: λείπει ή έχει μη λατινικούς χαρακτήρες/κενά")

print("4. Βιβλιοθήκες")
for mod in ["pandas", "openpyxl", "openai", "google.genai", "requests", "dotenv"]:
    try:
        __import__(mod)
        check(True, mod, "")
    except ImportError:
        check(False, "", f"λείπει η βιβλιοθήκη {mod}")

print("5. Δεδομένα")
data = Path("data/dokimastika_posts.csv")
check(data.exists(), str(data), f"λείπει το {data}")
raw = sorted(Path("data/raw").glob("*.xlsx"))
check(len(raw) > 0, f"data/raw: {len(raw)} αρχεία Excel", "data/raw: δεν υπάρχουν αρχεία Excel")
if Path("data/dataset.csv").exists():
    print("  ✔ data/dataset.csv υπάρχει")

print("6. Δοκιμή της διαδικασίας με ψεύτικο μοντέλο (χωρίς κλήσεις)")
if data.exists():
    out = Path("data/preds/dummy__zs_el_full__check.csv")
    if out.exists():
        out.unlink()
    r = subprocess.run([sys.executable, "src/run_api.py", "--model", "dummy", "--prompt", "zs_el_full",
                        "--data", str(data), "--split", "train", "--limit", "5", "--tag", "check"],
                       capture_output=True, text=True)
    check(r.returncode == 0 and out.exists(), "run_api.py δουλεύει", "run_api.py απέτυχε:\n" + r.stderr[-800:])
    if out.exists():
        out.unlink()

print("\nΟΛΑ ΕΝΤΑΞΕΙ ✔" if ok else "\nΥΠΑΡΧΟΥΝ ΠΡΟΒΛΗΜΑΤΑ ✘ (δες τα σημάδια ✘ παραπάνω)")
