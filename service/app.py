"""HTTP API για τον καταρράκτη (FastAPI).

Εκκίνηση:  uvicorn service.app:app --host 0.0.0.0 --port 8000
Endpoints:
  POST /v1/classify         μία ανάρτηση
  POST /v1/classify/batch   έως MAX_BATCH αναρτήσεις, παράλληλα
  GET  /healthz             η διεργασία ζει
  GET  /readyz              υπάρχουν τα κλειδιά των παρόχων
  GET  /metrics             μετρητές (αιτήματα, κλιμακώσεις, αποτυχίες, κόστος)
Πιστοποίηση: header X-API-Key = SERVICE_API_KEY (υποχρεωτικό, εκτός αν ALLOW_NO_AUTH=1 για τοπικές δοκιμές).
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from service import __version__
from service.cascade_service import ClassificationError, SentimentCascade, Settings

MAX_BATCH = int(os.environ.get("MAX_BATCH", 100))
BATCH_CONCURRENCY = int(os.environ.get("BATCH_CONCURRENCY", 8))


# --- logs σε JSON (χωρίς το κείμενο των αναρτήσεων) ---------------------------
class JsonFormatter(logging.Formatter):
    KEYS = ("request_id", "source", "escalated", "label", "latency_ms", "cost_usd", "warnings", "error")

    def format(self, r):
        d = {"ts": self.formatTime(r), "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        d.update({k: getattr(r, k) for k in self.KEYS if hasattr(r, k)})
        return json.dumps(d, ensure_ascii=False)


def _setup_logging():
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger("sentiment")
    root.handlers[:] = [h]
    root.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    root.propagate = False


# --- μετρητές ----------------------------------------------------------------
class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.d = {"requests": 0, "escalated": 0, "fallbacks": 0, "failures": 0, "cost_usd": 0.0,
                  "by_source": {"jev": 0, "gemini": 0, "jev_fallback": 0}}

    def record(self, res=None, failed=False):
        with self._lock:
            self.d["requests"] += 1
            if failed:
                self.d["failures"] += 1
                return
            self.d["escalated"] += res.escalated
            self.d["fallbacks"] += res.source == "jev_fallback"
            self.d["cost_usd"] += res.cost_usd
            self.d["by_source"][res.source] += 1

    def snapshot(self):
        with self._lock:
            d = json.loads(json.dumps(self.d))
        ok = d["requests"] - d["failures"]
        d["escalation_rate"] = round(d["escalated"] / ok, 4) if ok else None
        d["cost_per_1000_usd"] = round(1000 * d["cost_usd"] / ok, 4) if ok else None
        return d


# --- εφαρμογή ----------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    if not os.environ.get("SERVICE_API_KEY") and os.environ.get("ALLOW_NO_AUTH") != "1":
        raise RuntimeError("Ορίστε SERVICE_API_KEY (ή ALLOW_NO_AUTH=1 μόνο για τοπικές δοκιμές).")
    if getattr(app.state, "cascade", None) is None:
        app.state.cascade = SentimentCascade(Settings.from_env())
    app.state.metrics = Metrics()
    app.state.pool = ThreadPoolExecutor(max_workers=BATCH_CONCURRENCY)
    yield
    app.state.pool.shutdown(wait=False)


app = FastAPI(title="Greek stance classifier (jev → Gemini cascade)", version=__version__, lifespan=lifespan)


def require_key(x_api_key: Optional[str] = Header(default=None)):
    expected = os.environ.get("SERVICE_API_KEY")
    if not expected:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Λάθος ή κενό X-API-Key")


class ClassifyIn(BaseModel):
    text: str = Field(min_length=1, max_length=20000, description="Το κείμενο της ανάρτησης")
    target: str = Field(min_length=1, max_length=200, description="Ο στόχος (πρόσωπο, κόμμα, οργανισμός)")
    id: Optional[str] = Field(default=None, max_length=200, description="Δικό σας id, επιστρέφεται αυτούσιο")


class BatchIn(BaseModel):
    items: list[ClassifyIn] = Field(min_length=1)


def _one(request: Request, item: ClassifyIn) -> dict:
    try:
        res = request.app.state.cascade.classify(item.text, item.target)
    except ClassificationError:
        request.app.state.metrics.record(failed=True)
        raise
    request.app.state.metrics.record(res)
    out = res.to_dict()
    out["id"] = item.id
    return out


@app.post("/v1/classify", dependencies=[Depends(require_key)])
def classify(item: ClassifyIn, request: Request):
    try:
        return _one(request, item)
    except ClassificationError:
        raise HTTPException(status_code=503, detail="Οι πάροχοι δεν είναι διαθέσιμοι. Δοκιμάστε ξανά.")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/v1/classify/batch", dependencies=[Depends(require_key)])
def classify_batch(body: BatchIn, request: Request):
    if len(body.items) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"Έως {MAX_BATCH} αναρτήσεις ανά αίτημα")

    def safe(item):
        try:
            return _one(request, item)
        except ClassificationError:
            return {"id": item.id, "error": "providers_unavailable"}
        except ValueError as e:
            return {"id": item.id, "error": str(e)}

    return {"results": list(request.app.state.pool.map(safe, body.items))}


@app.get("/healthz")
def healthz():
    return {"status": "ok", "version": __version__}


@app.get("/readyz")
def readyz(request: Request):
    s = request.app.state.cascade.s
    missing = [k for k, v in {"JEV_API_KEY": s.jev_api_key, "GEMINI_API_KEY": s.gemini_api_key}.items() if not v]
    if missing:
        raise HTTPException(status_code=503, detail={"missing": missing})
    return {"status": "ready", "tau": s.tau, "jev_model": s.jev_model, "gemini_model": s.gemini_model,
            "few_shot": request.app.state.cascade.few_shot}


@app.get("/metrics", dependencies=[Depends(require_key)])
def metrics(request: Request):
    return request.app.state.metrics.snapshot()
