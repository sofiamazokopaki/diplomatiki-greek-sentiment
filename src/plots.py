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


# ---------------------------------------------------------------------------
# Μοντέλα: σταθερό χρώμα σε όλα τα διαγράμματα (θέσεις 1-3 της κατηγορικής παλέτας).
MODEL_COLOR = {"jev": "#2a78d6", "gemini": "#eb6834", "openai": "#1baf7a"}
MODEL_NAME = {"jev": "jev 1.13", "gemini": "Gemini 3.5 Flash-Lite", "openai": "GPT-5.4 nano"}
FINAL = {"jev": "jev__zs_el_target", "gemini": "gemini__zs_el_target_fs6s0", "openai": "openai__zs_en_target"}
LAB_EL = {"negative": "αρνητικό", "neutral": "ουδέτερο", "positive": "θετικό"}
ORDER = ["negative", "neutral", "positive"]
PERSON = {"ΔΟΥΚΑΣ": "Δούκας", "ΚΕΡΑΜΕΩΣ": "Κεραμέως", "ΠΙΕΡΡΑΚΑΚΗΣ": "Πιερρακάκης"}
# Ακολουθιακή κλίμακα ενός χρώματος (μπλε, ανοιχτό → σκούρο) για τους πίνακες λαθών.
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def comma(v, d=2):
    return f"{v:.{d}f}".replace(".", ",")


def preds(name, split):
    gold = pd.read_csv("data/dataset.csv", dtype={"id": str}, keep_default_na=False)
    gold = gold[gold["split"] == split][["id", "label", "person"]]
    p = pd.read_csv(f"data/preds/{name}.csv", dtype={"id": str}, keep_default_na=False)
    p["conf"] = pd.to_numeric(p["conf"], errors="coerce")
    return gold.merge(p[["id", "pred", "conf"]], on="id")


def model_legend(ax, keys, labels=None, **kw):
    """Υπόμνημα με ίσες κουκκίδες, ανεξάρτητα από το μέγεθος των σημείων στο διάγραμμα."""
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", linestyle="", markersize=8, color=MODEL_COLOR[k]) for k in keys]
    ax.legend(h, labels or [MODEL_NAME[k] for k in keys], frameon=False, fontsize=8.5, labelcolor=INK, **kw)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ["png", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print(f"✔ {OUT / (name + '.png')}")


def confusion():
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    for ax, (k, name) in zip(axes, FINAL.items()):
        d = preds(name, "test")
        m = pd.crosstab(d["label"], d["pred"]).reindex(index=ORDER, columns=ORDER, fill_value=0)
        pct = m.div(m.sum(axis=1), axis=0)
        ax.imshow(pct.values, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                v = pct.values[i, j]
                ax.text(j, i, f"{100 * v:.0f}%\n({m.values[i, j]})", ha="center", va="center",
                        fontsize=8.5, color="#ffffff" if v > 0.5 else INK)
        ax.set_xticks(range(3), [LAB_EL[x] for x in ORDER], fontsize=8.5, color=INK)
        ax.set_yticks(range(3), [LAB_EL[x] for x in ORDER], fontsize=8.5, color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(MODEL_NAME[k], fontsize=10, color=INK, pad=8)
        ax.set_xlabel("πρόβλεψη μοντέλου", fontsize=8.5, color=MUTED)
        if ax is axes[0]:
            ax.set_ylabel("ετικέτα (άνθρωπος)", fontsize=8.5, color=MUTED)
    fig.suptitle("Πίνακες λαθών στο test (ποσοστό ανά γραμμή, πλήθος σε παρένθεση)",
                 fontsize=11, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "confusion_test")


def per_person():
    import numpy as np
    from evaluate import macro_prf
    fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    persons = list(PERSON)
    offs = {"jev": -0.2, "gemini": 0.0, "openai": 0.2}
    for k, name in FINAL.items():
        d = preds(name, "test")
        vals = [macro_prf(d.loc[d["person"] == p, "label"].tolist(),
                          d.loc[d["person"] == p, "pred"].tolist())[2] for p in persons]
        y = np.arange(len(persons)) + offs[k]
        ax.scatter(vals, y, s=64, color=MODEL_COLOR[k], edgecolor=SURFACE, linewidth=2,
                   label=MODEL_NAME[k], zorder=3)
        for v, yy in zip(vals, y):
            ax.text(v + 0.006, yy, comma(v), va="center", fontsize=8, color=INK)
    n = preds(FINAL["jev"], "test")["person"].value_counts()
    ax.set_yticks(range(len(persons)), [f"{PERSON[p]} (n = {n[p]})" for p in persons], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0.45, 0.75)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(v)))
    ax.set_xlabel("macro-F1 στο test", fontsize=9.5, color=INK)
    ax.set_title("Ποιότητα ανά πρόσωπο", fontsize=11, color=INK, loc="left", pad=10)
    model_legend(ax, list(FINAL), loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=3)
    save(fig, "per_person_test")


def prompt_variants():
    import numpy as np
    from evaluate import macro_prf, bootstrap_f1
    variants = [("zs_el_target", "βασικό (ελληνικά)"), ("zs_en_target", "αγγλικές οδηγίες"),
                ("zs_el_target_compact", "compact (1 / -1 / 0)"), ("zs_el_target_fs3s0", "few-shot 3"),
                ("zs_el_target_fs6s0", "few-shot 6")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.grid(True, axis="x", color=GRID)
    ax.grid(False, axis="y")
    offs = {"jev": -0.22, "gemini": 0.0, "openai": 0.22}
    for k in ["jev", "gemini", "openai"]:
        first = True
        for i, (v, _) in enumerate(variants):
            path = Path(f"data/preds/{k}__{v}.csv")
            if not path.exists():
                continue
            d = preds(f"{k}__{v}", "validation")
            y, p = d["label"].tolist(), d["pred"].tolist()
            f1 = macro_prf(y, p)[2]
            lo, hi = bootstrap_f1(y, p)
            chosen = FINAL[k] == f"{k}__{v}"
            ax.hlines(i + offs[k], lo, hi, color=MODEL_COLOR[k], linewidth=1.2, alpha=0.6, zorder=2)
            ax.scatter(f1, i + offs[k], s=80 if chosen else 44, color=MODEL_COLOR[k],
                       edgecolor=INK if chosen else SURFACE, linewidth=1.6 if chosen else 1.5, zorder=3,
                       label=MODEL_NAME[k] if first else None)
            first = False
    ax.set_yticks(range(len(variants)), [t for _, t in variants], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: comma(v)))
    ax.set_xlabel("macro-F1 στο validation (γραμμή: 95% διάστημα εμπιστοσύνης)", fontsize=9.5, color=INK)
    ax.set_title("Εκδοχές prompt στο validation · με περίγραμμα η εκδοχή που επιλέχθηκε για το test",
                 fontsize=10.5, color=INK, loc="left", pad=10)
    model_legend(ax, ["jev", "gemini", "openai"], loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    save(fig, "prompt_variants_validation")


def calibration():
    import numpy as np
    fig, ax = plt.subplots(figsize=(5.6, 5.0), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(0.62, 0.66, "τέλεια βαθμονόμηση", rotation=45, fontsize=8, color=MUTED, ha="center")
    bins = np.linspace(0, 1, 11)
    labels = []
    for k in ["jev", "openai"]:
        d = preds(FINAL[k], "test").dropna(subset=["conf"])
        d["ok"] = (d["label"] == d["pred"]).astype(int)
        d["bin"] = pd.cut(d["conf"], bins, include_lowest=True)
        g = d.groupby("bin", observed=True).agg(conf=("conf", "mean"), acc=("ok", "mean"), n=("ok", "size"))
        g = g[g["n"] >= 20]   # λίγα posts → θορυβώδες σημείο, δεν δείχνεται
        ece = (abs(g["acc"] - g["conf"]) * g["n"]).sum() / g["n"].sum()
        ax.plot(g["conf"], g["acc"], color=MODEL_COLOR[k], linewidth=2, zorder=2)
        ax.scatter(g["conf"], g["acc"], s=12 + g["n"] / 8, color=MODEL_COLOR[k], edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)
        labels.append(f"{MODEL_NAME[k]} (ECE ≈ {comma(ece)})")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: comma(v, 1))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)
    ax.set_xlabel("δηλωμένη βεβαιότητα", fontsize=9.5, color=INK)
    ax.set_ylabel("πραγματική ορθότητα", fontsize=9.5, color=INK)
    ax.set_title("Βαθμονόμηση στο test (μέγεθος σημείου ∝ πλήθος)", fontsize=10.5, color=INK, loc="left", pad=10)
    model_legend(ax, ["jev", "openai"], labels, loc="upper left")
    save(fig, "calibration_test")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cascade_frontier()
    confusion()
    per_person()
    prompt_variants()
    calibration()
