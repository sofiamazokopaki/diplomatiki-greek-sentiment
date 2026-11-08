"""Β5 · Μετατροπή της απάντησης ενός μοντέλου σε ετικέτα, και πιθανότητες από logprobs."""
import math
import re
from prompts import LABELS


def parse_answer(raw, answers):
    """Επιστρέφει την ετικέτα (positive/negative/neutral) ή None αν η απάντηση δεν είναι έγκυρη.
    Δέχεται κεφαλαία, τελείες, κενά κ.λπ. (π.χ. «Negative.» → negative)."""
    if raw is None:
        return None
    t = str(raw).strip().lower()
    t = re.sub(r"[\s\"'«»`*.:,!;]+$", "", t)      # τελείες, εισαγωγικά κ.λπ. στο τέλος
    t = re.sub(r"^[\s\"'«»`*:]+", "", t)          # εισαγωγικά, αστεράκια στην αρχή (όχι το «-» του -1)
    for label, word in answers.items():
        if t == word.lower():
            return label
    # μία μόνο ετικέτα μέσα στην απάντηση (π.χ. «η απάντηση είναι negative»)
    found = [label for label, word in answers.items()
             if not word.lstrip("-").isdigit() and re.search(rf"\b{re.escape(word.lower())}\b", t)]
    return found[0] if len(found) == 1 else None


def probs_from_top_logprobs(top, answers):
    """Από τις πιθανότερες λέξεις στην πρώτη θέση της απάντησης (λίστα (token, logprob)),
    υπολογίζει πιθανότητα για καθεμία από τις τρεις ετικέτες, κανονικοποιημένη στις τρεις
    (όπως στο πιλοτικό). Επιστρέφει None αν δεν βρεθεί καμία ετικέτα."""
    mass = {lab: 0.0 for lab in LABELS}
    for token, logprob in top:
        tok = token.strip().lower()
        if not tok:
            continue
        matches = [lab for lab, word in answers.items() if word.lower().startswith(tok)]
        if len(matches) == 1:
            mass[matches[0]] += math.exp(logprob)
    total = sum(mass.values())
    if total == 0:
        return None
    return {lab: mass[lab] / total for lab in LABELS}
