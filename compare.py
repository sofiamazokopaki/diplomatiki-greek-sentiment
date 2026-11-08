# Σύγκριση OpenAI και Gemini στις ίδιες αναρτήσεις, με την ίδια ακριβώς είσοδο
# Χρήση:  python compare.py          (όλες οι αναρτήσεις του train)

from pathlib import Path
import pandas as pd
from classify_gemini import classify_gemini, MODEL as GEMINI_MODEL
from classify_openai import classify_openai, MODEL as OPENAI_MODEL

df = pd.read_csv("data/dokimastika_posts.csv", keep_default_na=False)
sample = df[df["split"] == "train"]
print(f"{len(sample)} αναρτήσεις του train\n")

all_rows = []
for name, fn in [("openai", classify_openai), ("gemini", classify_gemini)]:
    for _, r in sample.iterrows():
        o = fn(r)
        o["model"] = name
        all_rows.append(o)
res = pd.DataFrame(all_rows)
res["correct"] = res["answer"] == res["label"]

# Πίνακας δίπλα δίπλα: μία γραμμή ανά ανάρτηση
side = res.pivot(index="id", columns="model", values=["answer", "conf"])
side.columns = [f"{m}_{c}" for c, m in side.columns]
side = sample.set_index("id")[["label", "phenomenon"]].join(side)
print(side[["label", "phenomenon", "openai_answer", "openai_conf", "gemini_answer"]].to_string())

# Σύνοψη ανά μοντέλο
summ = res.groupby("model").agg(
    correct=("correct", "sum"), n=("correct", "size"),
    tokens_in=("tokens_in", "mean"), tokens_out=("tokens_out", "mean"),
    latency_s=("latency_s", "mean"), cost_per_1000=("cost_usd", lambda x: x.mean() * 1000),
    version=("model_version", "first"),
).round(3)
print("\n", summ.to_string())

wrong = res[~res["correct"]][["model", "id", "label", "answer", "phenomenon", "conf"]]
print("\nΛάθη:\n", wrong.to_string(index=False) if len(wrong) else "κανένα")

Path("results").mkdir(exist_ok=True)
res.to_csv("results/compare_train.csv", index=False)   # μόνο id και αποτελέσματα, όχι κείμενα
