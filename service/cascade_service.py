"""Production: καταρράκτης jev → Gemini για μία ανάρτηση τη φορά.

Ίδια λογική με την έρευνα (src/cascade.py), αλλά online:
  1. Απαντά το jev με ετικέτα και βεβαιότητα.
  2. Αν η βεβαιότητα είναι ≥ τ (0,51, επιλεγμένο στο validation), κρατάμε την απάντησή του.
  3. Αλλιώς ρωτάμε το Gemini 3.5 Flash-Lite και κρατάμε τη δική του απάντηση.

Τα prompts έρχονται αυτούσια από το src/prompts.py, ώστε το production να τρέχει
ακριβώς ό,τι αξιολογήθηκε στη διπλωματική.

Συμπεριφορά σε σφάλματα (ποτέ σιωπηλά, πάντα με warning στο αποτέλεσμα):
  - jev εκτός → πάμε κατευθείαν στο Gemini        (warning: jev_unavailable)
  - Gemini εκτός → κρατάμε την απάντηση του jev    (warning: escalation_failed)
  - Άκυρη απάντηση jev → κλιμάκωση στο Gemini      (warning: jev_invalid_answer)
  - Και τα δύο εκτός → ClassificationError
Προσωρινά σφάλματα (δίκτυο, timeout, 429, 5xx) ξαναδοκιμάζονται με εκθετική αναμονή.

Το κείμενο των αναρτήσεων δεν γράφεται ποτέ στα logs.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from labels import parse_answer          # noqa: E402
from prompts import PROMPTS, build_system, build_user   # noqa: E402
from providers import MODELS, PRICES     # noqa: E402

PROMPT = "zs_el_target"
DEFAULT_TAU = 0.51          # results/cascade_summary.csv: καταρράκτης jev → Gemini
JEV_URL = "https://api.typesafe.ai/v1/systemone"

log = logging.getLogger("sentiment.cascade")


class ClassificationError(RuntimeError):
    """Κανένας πάροχος δεν έδωσε έγκυρη απάντηση."""


@dataclass(frozen=True)
class Settings:
    jev_api_key: Optional[str]
    gemini_api_key: Optional[str]
    tau: float = DEFAULT_TAU
    jev_timeout_s: float = 10.0
    gemini_timeout_s: float = 15.0
    max_attempts: int = 3
    max_text_chars: int = 5000
    shots_path: Optional[str] = None
    jev_model: str = MODELS["jev"]
    gemini_model: str = MODELS["gemini"]

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            jev_api_key=env("JEV_API_KEY"),
            gemini_api_key=env("GEMINI_API_KEY") or env("GOOGLE_API_KEY"),
            tau=float(env("CASCADE_TAU", DEFAULT_TAU)),
            jev_timeout_s=float(env("JEV_TIMEOUT_S", 10)),
            gemini_timeout_s=float(env("GEMINI_TIMEOUT_S", 15)),
            max_attempts=int(env("MAX_ATTEMPTS", 3)),
            max_text_chars=int(env("MAX_TEXT_CHARS", 5000)),
            shots_path=env("FEWSHOT_PATH") or None,
            jev_model=env("JEV_MODEL", MODELS["jev"]),
            gemini_model=env("GEMINI_MODEL", MODELS["gemini"]),
        )


@dataclass
class Call:
    """Η απάντηση ενός παρόχου."""
    label: Optional[str]
    confidence: Optional[float]
    tokens_in: int
    tokens_out: int
    model_version: str
    raw: Optional[str] = None


@dataclass
class Result:
    label: str
    confidence: Optional[float]      # βεβαιότητα jev· None όταν απάντησε το Gemini (δεν δίνει πιθανότητες)
    source: str                      # "jev" | "gemini" | "jev_fallback"
    escalated: bool
    jev_label: Optional[str]
    jev_confidence: Optional[float]
    cost_usd: float
    latency_ms: int
    models: dict
    request_id: str
    prompt: str = PROMPT
    tau: float = DEFAULT_TAU
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cost(provider: str, c: Call) -> float:
    p = PRICES[provider]
    return (c.tokens_in * p["in"] + c.tokens_out * p["out"]) / 1e6


def _is_transient(e: BaseException) -> bool:
    """Δίκτυο, timeout, 429 και 5xx ξαναδοκιμάζονται· τα 4xx (π.χ. λάθος κλειδί) όχι."""
    code = getattr(e, "code", None)
    if not isinstance(code, int):
        code = getattr(getattr(e, "response", None), "status_code", None)
    if isinstance(code, int):
        return code == 429 or code >= 500
    return not isinstance(e, (ValueError, KeyError, TypeError))


def _load_shots(path: Optional[str]):
    """Προαιρετικά παραδείγματα few-shot για το Gemini: JSON λίστα με {target, text, label}.
    Το αρχείο δεν μπαίνει ποτέ στο git (περιέχει αναρτήσεις πελάτη)."""
    if not path:
        return None
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    shots = [(i["target"], i["text"], i["label"]) for i in items]
    bad = [s for s in shots if s[2] not in ("positive", "negative", "neutral")]
    if bad:
        raise ValueError(f"Άκυρη ετικέτα σε {len(bad)} παραδείγματα του {path}")
    return shots


class SentimentCascade:
    def __init__(self, settings: Settings,
                 jev_fn: Optional[Callable[[str, str], Call]] = None,
                 gemini_fn: Optional[Callable[[str, str], Call]] = None):
        self.s = settings
        p = PROMPTS[PROMPT]
        self._jev_spec = p["jev"]
        self._answers = p["answers"]
        self._shots = _load_shots(settings.shots_path)
        self._gemini_system = build_system(PROMPT, self._shots)
        self._session = None
        self._gemini_client = None
        retrying = retry(retry=retry_if_exception(_is_transient), reraise=True,
                         stop=stop_after_attempt(settings.max_attempts),
                         wait=wait_exponential_jitter(initial=0.5, max=4))
        self._jev = retrying(jev_fn or self._call_jev)
        self._gemini = retrying(gemini_fn or self._call_gemini)

    @property
    def few_shot(self) -> int:
        return len(self._shots or [])

    # --- πάροχοι -------------------------------------------------------------
    def _call_jev(self, text: str, target: str) -> Call:
        if not self.s.jev_api_key:
            raise RuntimeError("JEV_API_KEY λείπει")
        if self._session is None:
            import requests
            self._session = requests.Session()
        user = build_user(PROMPT, {"target": target, "text": text})
        r = self._session.post(
            JEV_URL,
            headers={"Authorization": f"Bearer {self.s.jev_api_key}"},
            json={"model": self.s.jev_model, "state": user,
                  "questions": {"sentiment": {"type": "choice", **self._jev_spec}}},
            timeout=self.s.jev_timeout_s,
        )
        r.raise_for_status()
        j = r.json()
        a = j["answers"]["sentiment"]
        u = j.get("usage", {})
        return Call(label=parse_answer(a.get("choice"), self._answers),
                    confidence=a.get("confidence"),
                    tokens_in=u.get("input_tokens", 0), tokens_out=u.get("output_tokens", 0),
                    model_version=j.get("model", self.s.jev_model), raw=a.get("choice"))

    def _call_gemini(self, text: str, target: str) -> Call:
        if not self.s.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY λείπει")
        from google.genai import types
        if self._gemini_client is None:
            from google import genai
            self._gemini_client = genai.Client(
                api_key=self.s.gemini_api_key,
                http_options=types.HttpOptions(timeout=int(self.s.gemini_timeout_s * 1000)))
        cfg = types.GenerateContentConfig(
            system_instruction=self._gemini_system, temperature=0, max_output_tokens=16,
            thinking_config=types.ThinkingConfig(thinking_level="minimal"))
        r = self._gemini_client.models.generate_content(
            model=self.s.gemini_model, contents=build_user(PROMPT, {"target": target, "text": text}), config=cfg)
        u = r.usage_metadata
        return Call(label=parse_answer(r.text, self._answers), confidence=None,
                    tokens_in=u.prompt_token_count or 0,
                    tokens_out=(u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
                    model_version=r.model_version or self.s.gemini_model, raw=r.text)

    # --- καταρράκτης ---------------------------------------------------------
    def classify(self, text: str, target: str, request_id: Optional[str] = None) -> Result:
        rid = request_id or uuid.uuid4().hex
        text, target = (text or "").strip(), (target or "").strip()
        if not text or not target:
            raise ValueError("Χρειάζονται και κείμενο και στόχος.")
        warnings = []
        if len(text) > self.s.max_text_chars:
            text = text[: self.s.max_text_chars]
            warnings.append("text_truncated")

        t0 = time.perf_counter()
        cost, models = 0.0, {}

        jev = None
        try:
            jev = self._jev(text, target)
            cost += _cost("jev", jev)
            models["jev"] = jev.model_version
            if jev.label is None:
                warnings.append("jev_invalid_answer")
        except Exception as e:                       # noqa: BLE001
            warnings.append("jev_unavailable")
            log.warning("jev failed", extra={"request_id": rid, "error": type(e).__name__})

        jev_ok = jev is not None and jev.label is not None
        escalate = not jev_ok or (jev.confidence or 0.0) < self.s.tau

        def done(label, conf, source, escalated):
            res = Result(label=label, confidence=conf, source=source, escalated=escalated,
                         jev_label=jev.label if jev else None,
                         jev_confidence=jev.confidence if jev else None,
                         cost_usd=round(cost, 8), latency_ms=int(1000 * (time.perf_counter() - t0)),
                         models=models, request_id=rid, tau=self.s.tau, warnings=warnings)
            log.info("classified", extra={"request_id": rid, "source": source, "escalated": escalated,
                                          "label": label, "latency_ms": res.latency_ms,
                                          "cost_usd": res.cost_usd, "warnings": warnings})
            return res

        if not escalate:
            return done(jev.label, jev.confidence, "jev", False)

        gem = None
        try:
            gem = self._gemini(text, target)
            cost += _cost("gemini", gem)
            models["gemini"] = gem.model_version
            if gem.label is None:
                warnings.append("gemini_invalid_answer")
        except Exception as e:                       # noqa: BLE001
            log.warning("gemini failed", extra={"request_id": rid, "error": type(e).__name__})

        if gem is not None and gem.label is not None:
            return done(gem.label, None, "gemini", True)
        if jev_ok:
            warnings.append("escalation_failed")
            return done(jev.label, jev.confidence, "jev_fallback", True)
        log.error("all providers failed", extra={"request_id": rid})
        raise ClassificationError("Κανένας πάροχος δεν έδωσε έγκυρη απάντηση.")
