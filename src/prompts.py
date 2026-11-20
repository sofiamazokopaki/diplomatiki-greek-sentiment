"""Όλα τα prompts της εργασίας, το καθένα με όνομα.

Κάθε prompt ορίζει:
  system   : οι οδηγίες προς το μοντέλο
  user     : η μορφή του μηνύματος για κάθε ανάρτηση ({target} = στόχος, {text} = ανάρτηση)
  answers  : τι λέξη περιμένουμε για κάθε ετικέτα
  jev      : η ίδια οδηγία στη μορφή «ερώτηση επιλογής» του jev (όπου υπάρχει)

Οποιαδήποτε αλλαγή σε prompt γίνεται ΜΟΝΟ εδώ, ώστε όλα τα μοντέλα να παίρνουν το ίδιο μήνυμα.
"""

LABELS = ["positive", "negative", "neutral"]

_RULES_EL = """Κανόνες:
- Αν η ανάρτηση είναι ειρωνική, κατάταξέ την με βάση αυτό που εννοεί ο συντάκτης, όχι με βάση τις λέξεις που χρησιμοποιεί.
- Αν η ανάρτηση έχει και θετικά και αρνητικά στοιχεία, επίλεξε την κυρίαρχη στάση."""

_WORDS = {"positive": "positive", "negative": "negative", "neutral": "neutral"}

PROMPTS = {
    # Το prompt του Colab (Β3, 28/10), αυτούσιο. Για τα συνθετικά δεδομένα (φανταστικές εταιρείες).
    "zs_el_full": {
        "system": """Είσαι σύστημα ανάλυσης συναισθήματος για αναρτήσεις social media στα ελληνικά. Θα σου δοθεί μια ανάρτηση και η εταιρεία στην οποία αναφέρεται.

Κατέταξε τη στάση του συντάκτη απέναντι στην εταιρεία σε μία από τρεις κατηγορίες:
- positive: ικανοποίηση, έπαινος ή ευχαριστίες.
- negative: παράπονο, θυμός, απογοήτευση ή επίκριση.
- neutral: ερώτηση, ανακοίνωση, πληροφορία ή πρόθεση χωρίς αξιολόγηση.

""" + _RULES_EL + """

Απάντησε μόνο με μία λέξη: positive, negative ή neutral.""",
        "user": "Εταιρεία: {target}\nΑνάρτηση: {text}",
        "parent": "Ανάρτηση στην οποία απαντά: {parent}\n",
        "answers": _WORDS,
        "jev": {
            "instructions": (
                "Θα σου δοθεί μια ανάρτηση social media στα ελληνικά και η εταιρεία στην οποία αναφέρεται. "
                "Ποια είναι η στάση του συντάκτη απέναντι στην εταιρεία; "
                "Αν η ανάρτηση είναι ειρωνική, κρίνε με βάση αυτό που εννοεί ο συντάκτης, όχι με βάση τις λέξεις που χρησιμοποιεί. "
                "Αν η ανάρτηση έχει και θετικά και αρνητικά στοιχεία, επίλεξε την κυρίαρχη στάση."),
            "criteria": {
                "positive": "ικανοποίηση, έπαινος ή ευχαριστίες",
                "negative": "παράπονο, θυμός, απογοήτευση ή επίκριση",
                "neutral": "ερώτηση, ανακοίνωση, πληροφορία ή πρόθεση χωρίς αξιολόγηση"},
        },
    },

    # Το βασικό prompt για τα πραγματικά δεδομένα (Mentionlytics, ετικέτες ελεγμένες από άνθρωπο).
    # Κρίνει τη στάση απέναντι στον στόχο (πρόσωπο, κόμμα, οργανισμός ή θέμα), όχι τη γενική διάθεση.
    # Ίδια δομή και ίδιοι κανόνες με το zs_el_full, συν τρεις κανόνες για τον στόχο (20/11/2026).
    # v2: ο κανόνας για τις ειδήσεις ακολουθεί τη λογική των ετικετών (μέτρα/επιτυχίες → positive).
    # Η v1 (ειδήσεις → neutral) κρατιέται ως zs_el_target_v1: σε 100 του validation έβγαζε 33/39 θετικά ως neutral.
    "zs_el_target": {
        "system": """Είσαι σύστημα ανάλυσης συναισθήματος για αναρτήσεις social media και ειδησεογραφικών sites στα ελληνικά. Θα σου δοθεί μια ανάρτηση και ο στόχος στον οποίο αναφέρεται (πρόσωπο, κόμμα, οργανισμός ή θέμα).

Κατέταξε τη στάση της ανάρτησης απέναντι στον στόχο σε μία από τρεις κατηγορίες:
- positive: υποστήριξη, έπαινος, ικανοποίηση ή θετική παρουσίαση του στόχου.
- negative: επίκριση, παράπονο, θυμός, απογοήτευση ή αρνητική παρουσίαση του στόχου.
- neutral: είδηση, πληροφορία, ερώτηση ή αναφορά χωρίς αξιολόγηση του στόχου.

""" + _RULES_EL + """
- Κρίνε τη στάση απέναντι στον συγκεκριμένο στόχο, όχι τη γενική διάθεση του κειμένου.
- Ο στόχος μπορεί να αναφέρεται με το όνομά του, με την ιδιότητά του (π.χ. «ο δήμαρχος», «η υπουργός») ή με τον λογαριασμό του. Για ένα υπουργείο μετράει και η στάση απέναντι στον υπουργό του.
- Τα σχόλια και οι απαντήσεις σε αναρτήσεις του στόχου συνήθως απευθύνονται σε αυτόν («εσείς», «σας»).
- Σε ειδήσεις: μέτρα, ανακοινώσεις, πρωτοβουλίες ή επιτυχίες του στόχου με όφελος για τους πολίτες είναι positive. Επικρίσεις, προβλήματα, αποτυχίες ή συγκρούσεις του στόχου είναι negative. Neutral είναι μόνο όσα δεν έχουν καμία αξιολογική χροιά για τον στόχο (π.χ. πρόγραμμα, απλή αναφορά του ονόματος).

Απάντησε μόνο με μία λέξη: positive, negative ή neutral.""",
        "user": "Στόχος: {target}\nΑνάρτηση: {text}",
        "parent": "Ανάρτηση στην οποία απαντά: {parent}\n",
        "answers": _WORDS,
        "jev": {
            "instructions": (
                "Θα σου δοθεί μια ανάρτηση στα ελληνικά και ο στόχος στον οποίο αναφέρεται (πρόσωπο, κόμμα, οργανισμός ή θέμα). "
                "Ποια είναι η στάση της ανάρτησης απέναντι στον στόχο; "
                "Αν η ανάρτηση είναι ειρωνική, κρίνε με βάση αυτό που εννοεί ο συντάκτης, όχι με βάση τις λέξεις που χρησιμοποιεί. "
                "Αν η ανάρτηση έχει και θετικά και αρνητικά στοιχεία, επίλεξε την κυρίαρχη στάση. "
                "Κρίνε τη στάση απέναντι στον συγκεκριμένο στόχο, όχι τη γενική διάθεση του κειμένου. "
                "Ο στόχος μπορεί να αναφέρεται με το όνομά του, με την ιδιότητά του (π.χ. «ο δήμαρχος», «η υπουργός») ή με τον λογαριασμό του. "
                "Για ένα υπουργείο μετράει και η στάση απέναντι στον υπουργό του. "
                "Τα σχόλια και οι απαντήσεις σε αναρτήσεις του στόχου συνήθως απευθύνονται σε αυτόν («εσείς», «σας»). "
                "Σε ειδήσεις: μέτρα, ανακοινώσεις, πρωτοβουλίες ή επιτυχίες του στόχου με όφελος για τους πολίτες είναι θετικά. "
                "Επικρίσεις, προβλήματα, αποτυχίες ή συγκρούσεις του στόχου είναι αρνητικά. "
                "Ουδέτερα είναι μόνο όσα δεν έχουν καμία αξιολογική χροιά για τον στόχο (π.χ. πρόγραμμα, απλή αναφορά του ονόματος)."),
            "criteria": {
                "positive": "υποστήριξη, έπαινος, ικανοποίηση ή θετική παρουσίαση του στόχου",
                "negative": "επίκριση, παράπονο, θυμός, απογοήτευση ή αρνητική παρουσίαση του στόχου",
                "neutral": "είδηση, πληροφορία, ερώτηση ή αναφορά χωρίς αξιολόγηση του στόχου"},
        },
    },

    # Παραλλαγή ΕΕ3: οδηγίες στα αγγλικά, ανάρτηση στα ελληνικά (πρακτική που ανέφερε ο ειδικός).
    "zs_en_target": {
        "system": """You are a sentiment analysis system for Greek social media and news posts. You will receive a post and the target it refers to (a person, party, organisation or topic).

Classify the stance of the post towards the target into one of three categories:
- positive: support, praise, satisfaction or a positive portrayal of the target.
- negative: criticism, complaint, anger, disappointment or a negative portrayal of the target.
- neutral: news, information, a question or a mention without evaluating the target.

Rules:
- If the post is ironic, classify it by what the author means, not by the words used.
- If the post has both positive and negative elements, choose the dominant stance.
- Judge the stance towards this specific target, not the general mood of the text.
- The target may be referred to by name, by role (e.g. "the mayor", "the minister") or by its account. For a ministry, the stance towards its minister also counts.
- Comments and replies to the target's own posts are usually addressed to the target ("you").
- In news: measures, announcements, initiatives or achievements of the target that benefit citizens are positive. Criticism, problems, failures or conflicts of the target are negative. Only items with no evaluative tone towards the target (e.g. a schedule, a bare mention of the name) are neutral.

Answer with one word only: positive, negative or neutral.""",
        "user": "Target: {target}\nPost: {text}",
        "parent": "Post it replies to: {parent}\n",
        "answers": _WORDS,
    },

    # Παραλλαγή ΕΕ3: συμπιεσμένη έξοδος (όπως το «s:1» του Mentionlytics), λιγότερα tokens εξόδου.
    "zs_el_target_compact": {
        "system": None,   # συμπληρώνεται παρακάτω από το zs_el_target
        "user": "Στόχος: {target}\nΑνάρτηση: {text}",
        "parent": "Ανάρτηση στην οποία απαντά: {parent}\n",
        "answers": {"positive": "1", "negative": "-1", "neutral": "0"},
    },
}
# Η πρώτη εκδοχή (20/11/2026), κρατιέται για την τεκμηρίωση.
PROMPTS["zs_el_target_v1"] = dict(PROMPTS["zs_el_target"])
PROMPTS["zs_el_target_v1"]["system"] = PROMPTS["zs_el_target"]["system"].replace(
    '- Σε ειδήσεις: μέτρα, ανακοινώσεις, πρωτοβουλίες ή επιτυχίες του στόχου με όφελος για τους πολίτες είναι positive. Επικρίσεις, προβλήματα, αποτυχίες ή συγκρούσεις του στόχου είναι negative. Neutral είναι μόνο όσα δεν έχουν καμία αξιολογική χροιά για τον στόχο (π.χ. πρόγραμμα, απλή αναφορά του ονόματος).',
    '- Μια είδηση είναι positive ή negative μόνο αν παρουσιάζει τον στόχο ευνοϊκά ή δυσμενώς. Η απλή αναφορά σε δράσεις, δηλώσεις ή συναντήσεις του είναι neutral.')
PROMPTS["zs_el_target_v1"].pop("jev", None)

PROMPTS["zs_el_target_compact"]["system"] = PROMPTS["zs_el_target"]["system"].replace(
    "Απάντησε μόνο με μία λέξη: positive, negative ή neutral.",
    "Απάντησε μόνο με έναν αριθμό: 1 για positive, -1 για negative, 0 για neutral.")


def get_prompt(name):
    if name not in PROMPTS:
        raise SystemExit(f"Άγνωστο prompt «{name}». Διαθέσιμα: {', '.join(PROMPTS)}")
    return PROMPTS[name]


def build_system(name, shots=None):
    """Οι οδηγίες, με παραδείγματα few-shot στο τέλος αν δοθούν (λίστα από (target, text, label))."""
    p = get_prompt(name)
    s = p["system"]
    if shots:
        title = "Παραδείγματα:" if "Απάντησε" in s else "Examples:"
        ex = [p["user"].format(target=t, text=x) + f"\n→ {p['answers'][lab]}" for t, x, lab in shots]
        s = s + f"\n\n{title}\n\n" + "\n\n".join(ex)
    return s


def build_user(name, row, with_parent=False):
    """Το μήνυμα για μία ανάρτηση. Η αρχική ανάρτηση μπαίνει μόνο με with_parent=True (πείραμα ΕΕ4)."""
    p = get_prompt(name)
    s = ""
    if with_parent and str(row.get("parent_text", "") or "").strip():
        s += p["parent"].format(parent=row["parent_text"])
    return s + p["user"].format(target=row["target"], text=row["text"])
