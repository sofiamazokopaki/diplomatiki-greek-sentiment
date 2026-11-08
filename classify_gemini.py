# Β4α2 · Gemini: ταξινόμηση συναισθήματος με το prompt zs_el_full
# Χρήση:  python classify_gemini.py 1                          (μία ανάρτηση, 3.5 Flash-Lite)
#         python classify_gemini.py 1 gemini-3.1-flash-lite    (μία ανάρτηση, άλλο μοντέλο)
#         python classify_gemini.py 12                         (12 αναρτήσεις του train, όπως στο OpenAI)

import sys, time, math
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()
client = genai.Client()

MODEL = sys.argv[2] if len(sys.argv) > 2 else "gemini-3.5-flash-lite"
PRICES = {   # $ ανά εκατ. tokens (είσοδος, έξοδος) · να επαληθευτούν στον επίσημο τιμοκατάλογο
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
}
PRICE_IN, PRICE_OUT = PRICES.get(MODEL, (0.0, 0.0))

# Το prompt zs_el_full, αυτούσιο (Παράρτημα Β.1 της πιλοτικής αναφοράς)
SYSTEM = """Είσαι σύστημα ανάλυσης συναισθήματος για αναρτήσεις social media στα ελληνικά. Θα σου δοθεί μια ανάρτηση και η εταιρεία στην οποία αναφέρεται.

Κατέταξε τη στάση του συντάκτη απέναντι στην εταιρεία σε μία από τρεις κατηγορίες:
- positive: ικανοποίηση, έπαινος ή ευχαριστίες.
- negative: παράπονο, θυμός, απογοήτευση ή επίκριση.
- neutral: ερώτηση, ανακοίνωση, πληροφορία ή πρόθεση χωρίς αξιολόγηση.

Κανόνες:
- Αν η ανάρτηση είναι ειρωνική, κατάταξέ την με βάση αυτό που εννοεί ο συντάκτης, όχι με βάση τις λέξεις που χρησιμοποιεί.
- Αν η ανάρτηση έχει και θετικά και αρνητικά στοιχεία, επίλεξε την κυρίαρχη στάση.

Απάντησε μόνο με μία λέξη: positive, negative ή neutral."""

USE_LOGPROBS = True   # γίνεται False μόνο του αν το μοντέλο δεν δίνει logprobs


def make_config(with_logprobs):
    kw = dict(
        system_instruction=SYSTEM,
        temperature=0,
        max_output_tokens=16,
        thinking_config=types.ThinkingConfig(thinking_level="minimal"),  # χωρίς «σκέψη», όπως στο OpenAI
    )
    if with_logprobs:
        kw.update(response_logprobs=True, logprobs=3)   # για τη βεβαιότητα, όπως στο OpenAI
    return types.GenerateContentConfig(**kw)


def make_user(row):
    s = f"Εταιρεία: {row['keyword']}\n"
    if row["parent_text"]:
        s += f"Ανάρτηση στην οποία απαντά: {row['parent_text']}\n"
    return s + f"Ανάρτηση: {row['text']}"


def call(row):
    """Στέλνει την ανάρτηση. Αν το μοντέλο δεν δίνει logprobs, το σημειώνει και ξαναστέλνει χωρίς."""
    global USE_LOGPROBS
    while True:
        t0 = time.time()
        try:
            resp = client.models.generate_content(
                model=MODEL, contents=make_user(row), config=make_config(USE_LOGPROBS))
            return resp, time.time() - t0
        except errors.ClientError as e:
            if USE_LOGPROBS and "logprobs" in str(e).lower():
                print(f"⚠ Το {MODEL} δεν δίνει logprobs: συνεχίζω χωρίς βεβαιότητα.\n")
                USE_LOGPROBS = False
            else:
                raise


def classify_gemini(row):
    out = {"id": row["id"], "label": row["label"], "phenomenon": row["phenomenon"]}
    resp, dt = call(row)
    out["latency_s"] = round(dt, 3)
    out["answer"] = (resp.text or "").strip().lower()
    out["model_version"] = resp.model_version

    # Βεβαιότητα: πιθανότητα του πρώτου token της απάντησης (αν υπάρχουν logprobs)
    try:
        lp = resp.candidates[0].logprobs_result.chosen_candidates[0].log_probability
        out["conf"] = round(math.exp(lp), 4)
    except Exception:
        out["conf"] = None

    u = resp.usage_metadata
    out["tokens_in"] = u.prompt_token_count or 0
    out["tokens_out"] = u.candidates_token_count or 0
    out["tokens_thought"] = u.thoughts_token_count or 0      # χρεώνονται ως έξοδος
    out["cost_usd"] = (out["tokens_in"] * PRICE_IN
                       + (out["tokens_out"] + out["tokens_thought"]) * PRICE_OUT) / 1e6
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    df = pd.read_csv("data/dokimastika_posts.csv", keep_default_na=False)
    sample = df[df["split"] == "train"].head(n)

    rows = [classify_gemini(r) for _, r in sample.iterrows()]
    res = pd.DataFrame(rows)
    res["correct"] = res["answer"] == res["label"]

    print(res[["id", "label", "answer", "conf", "tokens_in", "tokens_out",
               "tokens_thought", "latency_s"]].to_string(index=False))
    print(f"\nΜοντέλο: {MODEL} · έκδοση: {res['model_version'].iloc[0]}")
    print(f"Logprobs (βεβαιότητα): {'ναι' if USE_LOGPROBS else 'όχι'}")
    print(f"Σωστές: {res['correct'].sum()}/{len(res)}")
    print(f"Μέσος χρόνος: {res['latency_s'].mean():.2f} s ανά ανάρτηση")
    print(f"Κόστος ανά 1.000 αναρτήσεις: {res['cost_usd'].mean() * 1000:.3f} $")

    Path("results").mkdir(exist_ok=True)
    res.to_csv(f"results/{MODEL}_dokimi.csv", index=False)   # μόνο id και αποτελέσματα, όχι κείμενα