"""Έλεγχοι χωρίς κλήσεις σε APIs: οι πάροχοι αντικαθίστανται από ψεύτικους."""
import os

import pytest
from fastapi.testclient import TestClient

from service.cascade_service import Call, ClassificationError, SentimentCascade, Settings, _is_transient

S = Settings(jev_api_key="x", gemini_api_key="y", max_attempts=2)


def jev(label="negative", conf=0.9):
    return lambda text, target: Call(label, conf, 1000, 3, "jev-1.13.0")


def gem(label="positive"):
    return lambda text, target: Call(label, None, 1200, 2, "gemini-3.5-flash-lite")


def boom(*_):
    raise ConnectionError("down")


class Counter:
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def __call__(self, *a):
        self.n += 1
        return self.fn(*a)


def test_confident_jev_is_kept_and_gemini_not_called():
    g = Counter(gem())
    r = SentimentCascade(S, jev_fn=jev(conf=0.9), gemini_fn=g).classify("κείμενο", "Στόχος")
    assert (r.label, r.source, r.escalated, g.n) == ("negative", "jev", False, 0)
    assert r.cost_usd > 0 and r.warnings == []


def test_threshold_is_inclusive():
    r = SentimentCascade(S, jev_fn=jev(conf=0.51), gemini_fn=gem()).classify("κ", "σ")
    assert r.source == "jev"


def test_low_confidence_escalates_to_gemini():
    r = SentimentCascade(S, jev_fn=jev(conf=0.40), gemini_fn=gem("positive")).classify("κ", "σ")
    assert (r.label, r.source, r.escalated, r.confidence) == ("positive", "gemini", True, None)
    assert r.jev_label == "negative" and r.jev_confidence == 0.40


def test_jev_down_goes_to_gemini():
    r = SentimentCascade(S, jev_fn=boom, gemini_fn=gem()).classify("κ", "σ")
    assert r.source == "gemini" and "jev_unavailable" in r.warnings


def test_invalid_jev_answer_escalates():
    r = SentimentCascade(S, jev_fn=jev(label=None), gemini_fn=gem()).classify("κ", "σ")
    assert r.source == "gemini" and "jev_invalid_answer" in r.warnings


def test_gemini_down_falls_back_to_jev():
    r = SentimentCascade(S, jev_fn=jev(conf=0.3), gemini_fn=boom).classify("κ", "σ")
    assert (r.label, r.source) == ("negative", "jev_fallback") and "escalation_failed" in r.warnings


def test_both_down_raises():
    with pytest.raises(ClassificationError):
        SentimentCascade(S, jev_fn=boom, gemini_fn=boom).classify("κ", "σ")


def test_transient_errors_are_retried():
    calls = Counter(boom)
    SentimentCascade(S, jev_fn=calls, gemini_fn=gem()).classify("κ", "σ")
    assert calls.n == S.max_attempts


def test_client_errors_are_not_retried():
    class E(Exception):
        code = 401
    assert not _is_transient(E()) and _is_transient(type("E", (Exception,), {"code": 503})())


def test_empty_input_rejected_and_long_text_truncated():
    c = SentimentCascade(Settings(jev_api_key="x", gemini_api_key="y", max_text_chars=10),
                         jev_fn=jev(), gemini_fn=gem())
    with pytest.raises(ValueError):
        c.classify("  ", "σ")
    assert "text_truncated" in c.classify("α" * 50, "σ").warnings


def test_prompt_matches_the_thesis():
    from prompts import PROMPTS
    c = SentimentCascade(S, jev_fn=jev(), gemini_fn=gem())
    assert c._gemini_system == PROMPTS["zs_el_target"]["system"] and c.few_shot == 0


def test_fewshot_file(tmp_path):
    p = tmp_path / "shots.json"
    p.write_text('[{"target": "Α", "text": "καλό", "label": "positive"}]', encoding="utf-8")
    c = SentimentCascade(Settings(jev_api_key="x", gemini_api_key="y", shots_path=str(p)), jev_fn=jev(), gemini_fn=gem())
    assert c.few_shot == 1 and "καλό" in c._gemini_system


# --- HTTP ---------------------------------------------------------------------
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SERVICE_API_KEY", "secret")
    from service.app import app
    app.state.cascade = SentimentCascade(S, jev_fn=jev(conf=0.3), gemini_fn=gem("neutral"))
    with TestClient(app) as c:
        yield c
    app.state.cascade = None


H = {"X-API-Key": "secret"}


def test_auth_required(client):
    assert client.post("/v1/classify", json={"text": "κ", "target": "σ"}).status_code == 401
    assert client.post("/v1/classify", json={"text": "κ", "target": "σ"}, headers={"X-API-Key": "no"}).status_code == 401


def test_classify_endpoint(client):
    r = client.post("/v1/classify", json={"text": "κ", "target": "σ", "id": "42"}, headers=H)
    assert r.status_code == 200
    j = r.json()
    assert (j["label"], j["source"], j["id"]) == ("neutral", "gemini", "42")


def test_batch_and_metrics(client):
    items = [{"text": f"κ{i}", "target": "σ", "id": str(i)} for i in range(5)]
    r = client.post("/v1/classify/batch", json={"items": items}, headers=H)
    assert [x["id"] for x in r.json()["results"]] == [str(i) for i in range(5)]
    m = client.get("/metrics", headers=H).json()
    assert m["requests"] == 5 and m["escalation_rate"] == 1.0


def test_validation_and_health(client):
    assert client.post("/v1/classify", json={"text": "", "target": "σ"}, headers=H).status_code == 422
    assert client.get("/healthz").json()["status"] == "ok"
    assert client.get("/readyz").status_code == 200


def test_providers_down_returns_503(client):
    from service.app import app
    app.state.cascade = SentimentCascade(S, jev_fn=boom, gemini_fn=boom)
    assert client.post("/v1/classify", json={"text": "κ", "target": "σ"}, headers=H).status_code == 503
