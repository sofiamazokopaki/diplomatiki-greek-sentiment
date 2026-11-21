"""Διαγράμματα για το κείμενο της διπλωματικής, από τα αρχεία του results/. Δεν καλεί κανένα μοντέλο.

Χρήση (αφού τρέξει το src/cascade.py):
  python src/plots.py
Έξοδος: results/figures/*.png (300 dpi, για Word) και *.svg
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd   # noqa: E402

OUT = Path("results/figures")

# Χρώματα: οι δύο πρώτες θέσεις της επικυρωμένης κατηγορικής παλέτας (μπλε, πορτοκαλί).
# Τα μεμονωμένα μοντέλα σε μελάνι, με ετικέτα δίπλα: η ταυτότητα δεν στηρίζεται μόνο στο χρώμα.
SERIES = {"Gemini": "#2a78d6", "Gemini+OpenAI+πρώτο στάδιο": "#eb6834"}
LABEL = {"Gemini": "Καταρράκτης jev → Gemini",
         "Gemini+OpenAI+πρώτο στάδιο": "Καταρράκτης jev → συμβούλιο (Gemini + OpenAI + jev)"}
INK, MUTED, GRID, SURFACE = "#1f1f1e", "#6b6a64", "#e6e5e0", "#ffffff"
BOX = dict(boxstyle="round,pad=0.2", facecolor=SURFACE, edgecolor="none", alpha=0.9)


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def cascade_frontier():
    curve = pd.read_csv("results/cascade_curve.csv")
    summ = pd.read_csv("results/cascade_summary.csv")

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)

    for name, color in SERIES.items():
        c = curve[curve["συμβούλιο"] == name].sort_values("$_ανά_1000")
        ax.plot(c["$_ανά_1000"], c["F1_test"], color=color, linewidth=2, label=LABEL[name], zorder=2)
        sel = summ[summ["σύστημα"] == f"καταρράκτης: jev → {name}"].iloc[0]
        ax.scatter(sel["$_ανά_1000"], sel["F1_test"], s=70, color=color, edgecolor=SURFACE,
                   linewidth=2, zorder=4)
        tau = f"{sel['τ']:.2f}".replace(".", ",")
        ax.annotate(f"τ = {tau} · {sel['κλιμάκωση_%']:.0f}% στο συμβούλιο",
                    (sel["$_ανά_1000"], sel["F1_test"]),
                    xytext=(0, 14 if name == "Gemini" else -18), textcoords="offset points",
                    fontsize=8.5, color=INK, ha="center", bbox=BOX)

    singles = {"jev μόνο": "jev μόνο", "gemini μόνο": "Gemini μόνο (few-shot 6)",
               "openai μόνο": "OpenAI μόνο",
               "συμβούλιο πάντα: Gemini+OpenAI+πρώτο στάδιο": "Συμβούλιο πάντα"}
    offsets = {"jev μόνο": (8, -4), "gemini μόνο": (0, 12), "openai μόνο": (8, -4),
               "συμβούλιο πάντα: Gemini+OpenAI+πρώτο στάδιο": (0, -22)}
    for key, text in singles.items():
        r = summ[summ["σύστημα"] == key].iloc[0]
        lo, hi = [float(v) for v in r["F1_95%"].strip("[]").split(",")]
        ax.vlines(r["$_ανά_1000"], lo, hi, color=MUTED, linewidth=1.2, zorder=3)
        ax.scatter(r["$_ανά_1000"], r["F1_test"], s=56, marker="D", color=INK,
                   edgecolor=SURFACE, linewidth=2, zorder=5)
        dx, dy = offsets[key]
        ax.annotate(text, (r["$_ανά_1000"], r["F1_test"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.5, color=INK, ha="center" if dx == 0 else "left", bbox=BOX, zorder=6)

    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.6])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.2f}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
    ax.set_xlabel("Κόστος ανά 1.000 αναρτήσεις (λογαριθμική κλίμακα)", fontsize=9.5, color=INK)
    ax.set_ylabel("macro-F1 στο test", fontsize=9.5, color=INK)
    ax.set_title("Ποιότητα και κόστος: καταρράκτης, συμβούλιο και μεμονωμένα μοντέλα",
                 fontsize=11, color=INK, loc="left", pad=12)
    ax.vlines([], [], [], color=MUTED, linewidth=1.2, label="95% διάστημα εμπιστοσύνης (μεμονωμένα)")
    ax.legend(loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK)
    ax.set_ylim(0.53, 0.64)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"cascade_frontier.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"✔ {OUT / 'cascade_frontier.png'}")


if __name__ == "__main__":
    cascade_frontier()
