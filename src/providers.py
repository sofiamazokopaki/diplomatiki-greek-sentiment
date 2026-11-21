"""Οι πάροχοι (OpenAI, Gemini, jev): ίδιος τρόπος κλήσης, ίδια μορφή εξόδου.

Κάθε πάροχος έχει μία συνάρτηση classify(system, user, prompt_name) που επιστρέφει λεξικό με:
  raw_answer, p_positive, p_negative, p_neutral (ή None), conf (ή None),
  tokens_in, tokens_out, tokens_thought, model_version
Τον χρόνο και το κόστος τα υπολογίζει το run_api.py, ίδια για όλους.
"""
import math
import os

from prompts import get_prompt, LABELS
from labels import probs_from_top_logprobs

# Τιμές σε $ ανά εκατομμύριο tokens (είσοδος, έξοδος).
# verified=False: η τιμή δεν έχει επαληθευτεί στον επίσημο τιμοκατάλογο. Να γίνει πριν τα τελικά νούμερα.
PRICES = {
    # Επαλήθευση 20/11/2026: developers.openai.com/api/docs/models/gpt-5.4-nano (Standard, χωρίς cache/batch)
    "openai": {"in": 0.20, "out": 1.25, "verified": True},
    # Επαλήθευση 20/11/2026: ai.google.dev/gemini-api/docs/pricing (Standard tier· η έξοδος περιλαμβάνει τα tokens σκέψης)
    "gemini": {"in": 0.30, "out": 2.50, "verified": True},
    # jev: δεν υπάρχει δημόσιος τιμοκατάλογος. «Παρατηρούμενη» τιμή από τη χρέωση στην κονσόλα:
    # συνολικά $0,21 (υπόλοιπο $5,00 → $4,79, 21/11/2026) για 3.500 αναρτήσεις (dokimi + validation + test),
    # 4.861.240 tokens εισόδου + 136.500 εξόδου → $0,21 / 4,998 εκατ. ≈ $0,042 ανά εκατ., ίδια για είσοδο και έξοδο.
    # Σύνολο προς σύνολο, γιατί η κονσόλα πέρασε τη χρέωση του validation με καθυστέρηση
    # (20/11 έδειχνε μόνο $0,01). Στρογγυλοποίηση σε cents: περιθώριο ±$0,005 (±2,5%).
    "jev":    {"in": 0.042, "out": 0.042, "verified": "observed"},
    "dummy":  {"in": 0.0,  "out": 0.0,  "verified": True},
}

MODELS = {
    "openai": "gpt-5.4-nano-2026-03-17",
    "gemini": "gemini-3.5-flash-lite",
    "jev":    "jev-1.13.0",
    "dummy":  "dummy",
}


def _empty(model):
    return {"raw_answer": None, "p_positive": None, "p_negative": None, "p_neutral": None,
            "conf": None, "tokens_in": 0, "tokens_out": 0, "tokens_thought": 0,
            "model_version": model}


class OpenAIProvider:
    name = "openai"

    def __init__(self):
        from openai import OpenAI
        self.client = OpenAI()
        self.model = MODELS["openai"]

    def classify(self, system, user, prompt_name):
        r = self.client.responses.create(
            model=self.model,
            input=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            reasoning={"effort": "none"},              # χωρίς «σκέψη»
            max_output_tokens=16,
            include=["message.output_text.logprobs"],  # για τις πιθανότητες
            top_logprobs=20,                           # οι 20 πιθανότερες λέξεις στην πρώτη θέση
        )
        out = _empty(r.model)
        out["raw_answer"] = r.output_text
        out["tokens_in"] = r.usage.input_tokens
        details = getattr(r.usage, "output_tokens_details", None)
        out["tokens_thought"] = getattr(details, "reasoning_tokens", 0) or 0
        # στο OpenAI τα output_tokens περιλαμβάνουν και τη «σκέψη»· τα χωρίζουμε για να μη μετρηθούν δύο φορές
        out["tokens_out"] = r.usage.output_tokens - out["tokens_thought"]
        try:
            msg = [o for o in r.output if o.type == "message"][0]
            first = msg.content[0].logprobs[0]
            top = [(t.token, t.logprob) for t in (first.top_logprobs or [])] or [(first.token, first.logprob)]
            p = probs_from_top_logprobs(top, get_prompt(prompt_name)["answers"])
            if p:
                out.update({f"p_{lab}": p[lab] for lab in LABELS})
                out["conf"] = max(p.values())
        except (IndexError, AttributeError, TypeError):
            pass
        return out


class GeminiProvider:
    name = "gemini"

    def __init__(self):
        from google import genai
        from google.genai import types
        self.client = genai.Client()
        self.types = types
        self.model = MODELS["gemini"]

    def classify(self, system, user, prompt_name):
        cfg = self.types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            max_output_tokens=16,
            thinking_config=self.types.ThinkingConfig(thinking_level="minimal"),  # χωρίς «σκέψη»
            # Χωρίς logprobs: το gemini-3.5-flash-lite δεν τα υποστηρίζει (8/11)
        )
        r = self.client.models.generate_content(model=self.model, contents=user, config=cfg)
        out = _empty(r.model_version or self.model)
        out["raw_answer"] = r.text
        u = r.usage_metadata
        out["tokens_in"] = u.prompt_token_count or 0
        out["tokens_out"] = u.candidates_token_count or 0
        out["tokens_thought"] = u.thoughts_token_count or 0
        return out


class JevProvider:
    name = "jev"
    URL = "https://api.typesafe.ai/v1/systemone"

    def __init__(self):
        import requests
        self.requests = requests
        self.key = os.environ["JEV_API_KEY"]
        self.model = MODELS["jev"]

    def classify(self, system, user, prompt_name):
        spec = get_prompt(prompt_name).get("jev")
        if spec is None:
            raise SystemExit(f"Το prompt «{prompt_name}» δεν έχει εκδοχή για το jev.")
        questions = {"sentiment": {"type": "choice", **spec}}
        resp = self.requests.post(
            self.URL,
            headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            json={"model": self.model, "state": user, "questions": questions},
            timeout=60,
        )
        resp.raise_for_status()
        j = resp.json()
        a = j["answers"]["sentiment"]
        out = _empty(j.get("model", self.model))
        out["raw_answer"] = a.get("choice")
        probs = a.get("probabilities") or {}
        if probs:
            out.update({f"p_{lab}": float(probs.get(lab, 0.0)) for lab in LABELS})
        out["conf"] = a.get("confidence")          # η βεβαιότητα που δηλώνει το ίδιο το jev
        out["tokens_in"] = j.get("usage", {}).get("input_tokens", 0)
        out["tokens_out"] = j.get("usage", {}).get("output_tokens", 0)
        return out


class DummyProvider:
    """Ψεύτικος πάροχος για έλεγχο της διαδικασίας χωρίς κλήσεις και χωρίς κόστος."""
    name = "dummy"

    def __init__(self):
        self.model = MODELS["dummy"]

    def classify(self, system, user, prompt_name):
        import random, zlib
        rnd = random.Random(zlib.crc32(user.encode("utf-8")))
        p = [rnd.random() for _ in LABELS]
        s = sum(p)
        p = {lab: v / s for lab, v in zip(LABELS, p)}
        best = max(p, key=p.get)
        out = _empty(self.model)
        out["raw_answer"] = get_prompt(prompt_name)["answers"][best] + "."
        out.update({f"p_{lab}": p[lab] for lab in LABELS})
        out["conf"] = p[best]
        out["tokens_in"], out["tokens_out"] = len(user) // 4, 1
        return out


PROVIDERS = {"openai": OpenAIProvider, "gemini": GeminiProvider, "jev": JevProvider, "dummy": DummyProvider}


def get_provider(name):
    if name not in PROVIDERS:
        raise SystemExit(f"Άγνωστο μοντέλο «{name}». Διαθέσιμα: {', '.join(PROVIDERS)}")
    return PROVIDERS[name]()


def cost_usd(provider, tokens_in, tokens_out, tokens_thought):
    pr = PRICES[provider]
    if pr["in"] is None or pr["out"] is None:
        return None
    return (tokens_in * pr["in"] + (tokens_out + tokens_thought) * pr["out"]) / 1e6
