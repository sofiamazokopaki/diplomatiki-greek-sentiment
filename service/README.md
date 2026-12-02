# Υπηρεσία production: στάση ελληνικών αναρτήσεων απέναντι σε στόχο

Καταρράκτης **jev 1.13 → Gemini 3.5 Flash-Lite**, όπως αξιολογήθηκε στη διπλωματική.
Δεν υπάρχει εκπαιδευμένο μοντέλο: η υπηρεσία καλεί δύο APIs με τα prompts του `src/prompts.py` (εκδοχή `zs_el_target`).

```
ανάρτηση + στόχος ──► jev ──(βεβαιότητα ≥ 0,51)──► ετικέτα
                       │
                       └─(βεβαιότητα < 0,51 ή σφάλμα)──► Gemini ──► ετικέτα
                                                          │
                                                          └─(σφάλμα)──► ετικέτα jev (fallback)
```

## Τι να περιμένετε (test, 2.480 αναρτήσεις, Αυγ.–Οκτ. 2026)

| | Macro-F1 | Ορθότητα | $ / 1.000 | Μέσος χρόνος |
|---|---|---|---|---|
| Καταρράκτης (με Gemini few-shot 6) | 0,605 | 0,659 | 0,16 | 0,34 s |
| jev μόνο | 0,596 | 0,657 | 0,06 | 0,22 s |

- Περίπου **22%** των αναρτήσεων πηγαίνει στο Gemini. Αν το ποσοστό στο `/metrics` απομακρυνθεί πολύ από αυτό, έχουν αλλάξει τα δεδομένα και το τ θέλει νέα βαθμονόμηση.
- Τα νούμερα μετρήθηκαν με το Gemini **few-shot 6**. Η υπηρεσία τρέχει από προεπιλογή **χωρίς παραδείγματα**, γιατί αυτά είναι αναρτήσεις πελάτη. Στο validation, το Gemini χωρίς παραδείγματα είχε 0,601 έναντι 0,640, άρα ο καταρράκτης αναμένεται λίγο κάτω από 0,605. Για few-shot, δείτε το `FEWSHOT_PATH`.
- Το κόστος του jev είναι παρατηρούμενο (≈ $0,042 ανά εκατ. tokens), γιατί δεν υπάρχει δημόσιος τιμοκατάλογος. Το `cost_usd` κάθε απάντησης είναι εκτίμηση από τα tokens.
- Τα μεγαλύτερα λάθη είναι στο όριο ουδέτερου και θετικού (βλ. Κεφάλαιο 4 της διπλωματικής).

## Εκτέλεση

```bash
cp service/.env.example service/.env      # συμπληρώστε τα κλειδιά· ΠΟΤΕ στο git
docker build -t greek-stance .
docker run --env-file service/.env -p 8000:8000 greek-stance
```

Χωρίς Docker:

```bash
pip install -r service/requirements.txt
set -a; source service/.env; set +a
uvicorn service.app:app --host 0.0.0.0 --port 8000 --workers 2
```

Ως βιβλιοθήκη Python:

```python
from service.cascade_service import SentimentCascade, Settings
cascade = SentimentCascade(Settings.from_env())
cascade.classify("Μπράβο στον δήμαρχο για το νέο πάρκο!", "Δήμαρχος").to_dict()
```

## API

Όλα τα `/v1/*` και το `/metrics` θέλουν header `X-API-Key: <SERVICE_API_KEY>`. Η τεκμηρίωση OpenAPI βρίσκεται στο `/docs`.

```bash
curl -s localhost:8000/v1/classify -H "X-API-Key: $SERVICE_API_KEY" -H 'Content-Type: application/json' \
  -d '{"id": "abc", "text": "Μπράβο στον δήμαρχο για το νέο πάρκο!", "target": "Δήμαρχος"}'
```

```json
{"label": "positive", "confidence": 0.97, "source": "jev", "escalated": false,
 "jev_label": "positive", "jev_confidence": 0.97, "cost_usd": 5.5e-05, "latency_ms": 414,
 "models": {"jev": "jev-1.13.0"}, "request_id": "…", "prompt": "zs_el_target", "tau": 0.51,
 "warnings": [], "id": "abc"}
```

| Endpoint | Τι κάνει |
|---|---|
| `POST /v1/classify` | μία ανάρτηση: `{text, target, id?}` |
| `POST /v1/classify/batch` | `{items: [...]}`, έως `MAX_BATCH` (100), παράλληλα |
| `GET /healthz` | η διεργασία ζει (για liveness probe) |
| `GET /readyz` | υπάρχουν τα κλειδιά (για readiness probe) |
| `GET /metrics` | αιτήματα, κλιμακώσεις, fallbacks, αποτυχίες, κόστος ανά 1.000 |

Πεδίο `source`: `jev` (σίγουρο jev), `gemini` (κλιμάκωση), `jev_fallback` (κλιμάκωση που απέτυχε, κρατήθηκε το jev).
Πεδίο `confidence`: η βεβαιότητα του jev. Είναι `null` όταν απαντά το Gemini, γιατί το Gemini δεν δίνει πιθανότητες.

Κωδικοί: `401` λάθος κλειδί, `413` μεγάλο batch, `422` άκυρη είσοδος, `503` και οι δύο πάροχοι εκτός (δοκιμάστε ξανά).

## Αξιοπιστία

- Timeouts: 10 s για το jev και 15 s για το Gemini. Έως 3 προσπάθειες με εκθετική αναμονή, μόνο για δίκτυο, timeout, 429 και 5xx.
- Fallback: αν το jev είναι εκτός, πάει απευθείας στο Gemini. Αν το Gemini είναι εκτός, κρατά το jev και βάζει `warnings: ["escalation_failed"]`.
- Τα logs είναι JSON (`request_id`, `source`, `latency_ms`, `cost_usd`, `warnings`) και **δεν περιέχουν το κείμενο των αναρτήσεων**.
- Η εικόνα Docker περιέχει μόνο κώδικα (λίστα επιτρεπόμενων στο `.dockerignore`) και τρέχει ως χρήστης χωρίς δικαιώματα root.
- Έλεγχοι: `pip install -r service/requirements-dev.txt && python -m pytest service/tests -q`. Δεν κάνουν κλήσεις σε APIs. Τρέχουν και στο GitHub Actions.

## Ρυθμίσεις (μεταβλητές περιβάλλοντος)

| Μεταβλητή | Προεπιλογή | |
|---|---|---|
| `SERVICE_API_KEY` | — | υποχρεωτικό (ή `ALLOW_NO_AUTH=1` μόνο τοπικά) |
| `JEV_API_KEY`, `GEMINI_API_KEY` | — | κλειδιά παρόχων |
| `CASCADE_TAU` | 0,51 | όριο κλιμάκωσης· μεγαλύτερο = περισσότερο Gemini, ακριβότερο |
| `JEV_TIMEOUT_S`, `GEMINI_TIMEOUT_S` | 10, 15 | |
| `MAX_ATTEMPTS` | 3 | |
| `MAX_TEXT_CHARS` | 5000 | μεγαλύτερα κείμενα κόβονται (`text_truncated`) |
| `MAX_BATCH`, `BATCH_CONCURRENCY` | 100, 8 | |
| `FEWSHOT_PATH` | — | JSON `[{"target","text","label"}]` για το Gemini. **Μόνο με άδεια χρήσης των αναρτήσεων.** Έξω από το git και την εικόνα (mount ως secret). |
| `JEV_MODEL`, `GEMINI_MODEL` | jev-1.13.0, gemini-3.5-flash-lite | αλλαγή μοντέλου = νέα αξιολόγηση |

## Δεν καλύπτονται εδώ (ευθύνη της υποδομής)

- TLS, rate limiting και περιορισμός IP: στο gateway ή load balancer.
- Αποθήκευση των κλειδιών: secret manager, όχι αρχεία.
- Συμβάσεις επεξεργασίας δεδομένων: οι αναρτήσεις στέλνονται σε TypeSafe (jev) και Google (Gemini).
- Παρακολούθηση ποιότητας: ένα μικρό δείγμα το μήνα να ελέγχεται από άνθρωπο, για να φαίνεται αν πέφτει η ποιότητα.
- Αλλαγή έκδοσης μοντέλου από τους παρόχους: οι εκδόσεις είναι καρφωμένες, αλλά οι πάροχοι μπορεί να τις αποσύρουν. Πριν από κάθε αλλαγή χρειάζεται νέα αξιολόγηση στο validation, με `src/run_api.py` και `src/cascade.py`.
