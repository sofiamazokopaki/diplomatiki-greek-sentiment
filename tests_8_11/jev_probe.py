# Δοκιμή του jev σε μία ανάρτηση: τυπώνει ολόκληρη την απάντηση,
# για να δούμε τη μορφή της πριν γράψουμε το classify_jev.py
# Χρήση:  python jev_probe.py

import os, json, time
import requests
import pandas as pd
from dotenv import load_dotenv
from prompts import make_user, JEV_QUESTIONS

load_dotenv()
KEY = os.environ["JEV_API_KEY"]

df = pd.read_csv("data/dokimastika_posts.csv", keep_default_na=False)
row = df[df["id"] == "t001"].iloc[0]

t0 = time.time()
resp = requests.post(
    "https://api.typesafe.ai/v1/systemone",
    headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
    json={"model": "jev-1.13.0", "state": make_user(row), "questions": JEV_QUESTIONS},
    timeout=30,
)
print("Κωδικός:", resp.status_code, "| χρόνος:", round(time.time() - t0, 2), "s\n")
print(json.dumps(resp.json(), ensure_ascii=False, indent=2))
