# Οδηγός του κώδικα (εκδοχή 2, 8/11/2026)

## Η ιδέα
Κάθε μοντέλο τρέχει **μία φορά** και γράφει τις προβλέψεις του σε ένα αρχείο στο `data/preds`.
Η αξιολόγηση και ο καταρράκτης διαβάζουν **μόνο** αυτά τα αρχεία και δεν ξαναρωτούν κανένα μοντέλο.

## Αρχεία
| Αρχείο | Τι κάνει |
| --- | --- |
| `src/prompts.py` | Όλα τα prompts, το καθένα με όνομα. Αλλαγές στο prompt γίνονται μόνο εδώ |
| `src/labels.py` | Μετατρέπει την απάντηση σε ετικέτα (π.χ. «Negative.» → negative) και υπολογίζει πιθανότητες |
| `src/providers.py` | OpenAI, Gemini, jev (και ένα ψεύτικο μοντέλο για δοκιμές). Εδώ είναι και οι τιμές |
| `src/run_api.py` | Τρέχει ένα μοντέλο με ένα prompt σε ένα κομμάτι των δεδομένων → `data/preds` |
| `src/evaluate.py` | Μετρικές από τα αρχεία προβλέψεων |
| `src/plots.py` | Διαγράμματα για το κείμενο (results/figures, PNG 300 dpi και SVG) |
| `src/cascade.py` | Καταρράκτης (jev → συμβούλιο) και συμβούλιο από τα αρχεία προβλέψεων: τ και βάρη από το validation, αναφορά στο test, σταθερότητα του τ με bootstrap. Χωρίς κόστος |
| `src/prepare_data.py` | Από τις εξαγωγές (`data/raw/*.xlsx`) στο καθαρό `data/dataset.csv`, με διαχωρισμό ανά χρονικό παράθυρο και αναφορά στο `data/prepare_report.md` |
| `check_setup.py` | Ελέγχει ότι όλα είναι στη θέση τους (χωρίς κόστος) |

## Prompts
| Όνομα | Πότε |
| --- | --- |
| `zs_el_full` | Το prompt του Colab, για τα συνθετικά δεδομένα (εταιρείες) |
| `zs_el_target` | Το βασικό prompt για τα πραγματικά δεδομένα: στάση απέναντι στον στόχο (πρόσωπο, κόμμα, οργανισμός ή θέμα) |
| `zs_en_target` | Παραλλαγή: οδηγίες στα αγγλικά |
| `zs_el_target_v1` | Πρώτη εκδοχή (ειδήσεις → neutral), μόνο για τεκμηρίωση |
| `zs_el_target_compact` | Παραλλαγή: απάντηση 1 / -1 / 0 (λιγότερα tokens εξόδου) |
| `--shots 3` ή `--shots 6` | Παραλλαγή few-shot: παραδείγματα μόνο από το train |
| `--with-parent` | Με την αρχική ανάρτηση: μόνο στα συνθετικά δεδομένα (ΕΕ4) |

## Εντολές (πάντα από τον φάκελο diplomatiki)
```
python check_setup.py
python src/prepare_data.py
python src/run_api.py --model gemini --prompt zs_el_full --data data/dokimastika_posts.csv --split train
python src/evaluate.py --data data/dokimastika_posts.csv --split train
python src/evaluate.py --data data/dataset.csv --split validation --no-conflicts
python src/cascade.py
python src/plots.py
python src/evaluate.py --data data/dokimastika_posts.csv --split train --pair openai__zs_el_full gemini__zs_el_full
```
Αν μια εκτέλεση διακοπεί, ξανατρέχεις την ίδια εντολή και συνεχίζει από εκεί που σταμάτησε.

## Μορφή των αρχείων προβλέψεων (ίδια για όλα τα μοντέλα)
`id, pred, conf, p_positive, p_negative, p_neutral, raw_answer, valid, error, tokens_in, tokens_out,
tokens_thought, latency_s, cost_usd, model, model_version, prompt, with_parent, run, run_at`

Τα `id`, `pred`, `conf` είναι επιβεβαιωμένα από τον κώδικα του πιλοτικού. Τα υπόλοιπα ονόματα
ελέγχονται απέναντι στο `cascade.py` όταν έρθει ο φάκελος του πιλοτικού.

## Κανόνες
1. Ό,τι ρυθμίζεται (τ, βαθμονόμηση, επιλογή prompt) ρυθμίζεται στο validation. Το test μόνο για την τελική αναφορά.
2. Τα εμπορικά μοντέλα τρέχουν σε validation και test.
3. Οι 2 πρώτες κλήσεις κάθε εκτέλεσης είναι προθέρμανση και δεν καταγράφονται.
4. Τιμές: OpenAI και Gemini επαληθευμένες (20/11). Το jev δεν έχει τιμοκατάλογο: η τιμή του είναι «παρατηρούμενη» από τη χρέωση της κονσόλας ($0,21 για 3.500 αναρτήσεις ≈ $0,042 ανά εκατ. tokens). Το evaluate.py ξαναϋπολογίζει το κόστος από τα tokens με τις τρέχουσες τιμές.

## Δεδομένα (Φάση 2)
- Είσοδος: οι έξι εξαγωγές στο `data/raw/` (ποτέ στο GitHub).
- Καθαρισμός: μόνο ελληνικά, χωρίς retweets, χωρίς ετικέτα έξω, τίτλος μπροστά στα άρθρα, κόψιμο στους ~1.000 χαρακτήρες,
  @ονόματα → @user, links → <link>, email → <email>, διπλά έξω (και αναδημοσιεύσεις του ίδιου άρθρου), κρατιέται η παλιότερη εμφάνιση.
- Διαχωρισμός ανά χρονικό παράθυρο: πριν τις 1/6/2026 → train· μετά → validation (1.000) και test, τυχαία και ισόποσα ανά πρόσωπο
  και ετικέτα (σπόρος 42). Κανένα κείμενο του validation/test δεν υπάρχει στο train.
- Ο στόχος (`target`) είναι το Tracker, διορθωμένο αν έχει λατινικά γράμματα μέσα σε ελληνικό όνομα.
- Στήλη `phenomenon`: `greeklish_candidate` για αναρτήσεις χωρίς ελληνικά γράμματα (να ελεγχθούν με το χέρι).
- Στήλη `label_conflict`: η ανάρτηση έχει διπλά (συνήθως αναδημοσιεύσεις της ίδιας είδησης) με άλλη ετικέτα.
  135 ομάδες από τις 751 ομάδες διπλών (18%), κυρίως στο όριο neutral/positive. Μένουν στα δεδομένα με την
  ετικέτα της παλιότερης εμφάνισης· η αξιολόγηση δίνει νούμερα με και χωρίς αυτές (`--no-conflicts`).
  Λίστα για έλεγχο: `data/conflicts.csv`. Στο validation η επίδραση είναι αμελητέα (macro-F1 ±0,003).

## Production υπηρεσία (service/)

Ο καταρράκτης jev → Gemini ως HTTP API (FastAPI) ή βιβλιοθήκη Python, με Dockerfile, έλεγχους και CI.
Οδηγίες: [service/README.md](service/README.md). Δεν αλλάζει τίποτα στον κώδικα της έρευνας· παίρνει τα prompts από το src/prompts.py.
