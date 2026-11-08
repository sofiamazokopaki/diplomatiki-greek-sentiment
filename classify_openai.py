# Β4α (τοπική εκδοχή) · OpenAI: ίδιο prompt και ίδια είσοδος με το Gemini
# Χρήση:  python classify_openai.py 1     (μία ανάρτηση, έλεγχος)

import sys, time, math
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from classify_gemini import SYSTEM, make_user   # κοινό prompt και κοινή μορφή εισόδου

load_dotenv()
client = OpenAI()

MODEL = "gpt-5.4-nano-2026-03-17"
PRICE_IN, PRICE_OUT = 0.20, 1.25   # $ ανά εκατ. tokens · να επαληθευτούν στον τιμοκατάλογο


def classify_openai(row):
    out = {"id": row["id"], "label": row["label"], "phenomenon": row["phenomenon"]}
    t0 = time.time()
    resp = client.responses.create(
        model=MODEL,
        input=[{"role": "system", "content": SYSTEM},
               {"role": "user", "content": make_user(row)}],
        reasoning={"effort": "none"},               # χωρίς «σκέψη»
        max_output_tokens=16,
        include=["message.output_text.logprobs"],   # για τη βεβαιότητα
        top_logprobs=3,
    )
    out["latency_s"] = round(time.time() - t0, 3)
    out["answer"] = resp.output_text.strip().lower()
    out["model_version"] = resp.model

    # Βεβαιότητα: πιθανότητα του πρώτου token της απάντησης
    try:
        msg = [o for o in resp.output if o.type == "message"][0]
        out["conf"] = round(math.exp(msg.content[0].logprobs[0].logprob), 4)
    except Exception:
        out["conf"] = None

    u = resp.usage
    out["tokens_in"] = u.input_tokens
    out["tokens_out"] = u.output_tokens
    out["tokens_thought"] = getattr(getattr(u, "output_tokens_details", None), "reasoning_tokens", 0) or 0
    out["cost_usd"] = (u.input_tokens * PRICE_IN + u.output_tokens * PRICE_OUT) / 1e6
    return out


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    df = pd.read_csv("data/dokimastika_posts.csv", keep_default_na=False)
    sample = df[df["split"] == "train"].head(n)
    res = pd.DataFrame([classify_openai(r) for _, r in sample.iterrows()])
    print(res[["id", "label", "answer", "conf", "tokens_in", "tokens_out", "latency_s"]].to_string(index=False))
    print(f"\nΈκδοση: {res['model_version'].iloc[0]}")
