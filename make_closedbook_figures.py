"""Make the closed-book figures for the midterm report.

Reads results/Qwen3-{4B,8B,14B}__closedbook_graded.csv and writes PDFs to figures/.
Run from the project folder:  .venv/Scripts/python make_closedbook_figures.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = "results"
OUT = "figures"
MODELS = ["4B", "8B", "14B"]

# Model size is ordered, so models get one blue hue from light to dark (reference palette steps 250/450/650).
MODEL_COLOR = {"4B": "#86b6ef", "8B": "#2a78d6", "14B": "#104281"}
# Outcomes use categorical slots 1-4 in their validated order: blue, orange, aqua, yellow.
OUTCOMES = [("correct", "Correct", "#2a78d6", "white"),
            ("incorrect", "Incorrect", "#eb6834", "#0b0b0b"),
            ("abstain", "Abstained", "#1baf7a", "#0b0b0b"),
            ("partial", "Partial", "#eda100", "#0b0b0b")]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "white"
DIFFS = ["easy", "medium", "hard"]
TOPIC_LABEL = {"finance": "Finance", "health": "Health", "history_geography": "History/geo",
               "law": "Law", "science": "Science"}

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def load():
    g = {}
    for m in MODELS:
        df = pd.read_csv(f"{RESULTS}/Qwen3-{m}__closedbook_graded.csv", dtype=str,
                         keep_default_na=False, encoding="utf-8-sig")
        g[m] = df[df["grade"] != "ungraded"]          # Q048 is time-sensitive and excluded
    return g


def rates(df):
    n = len(df)
    c, p, i, a = (int((df["grade"] == k).sum()) for k in ("correct", "partial", "incorrect", "abstain"))
    return dict(n=n, C=c, P=p, I=i, A=a, accuracy=c / n,
                hallucination=i / (p + i + a) if p + i + a else float("nan"), abstention=a / n)


def pct_axis(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_outcomes(g):
    fig, ax = plt.subplots(figsize=(3.35, 1.55))
    rows = MODELS[::-1]                                  # 14B on top
    for y, m in enumerate(rows):
        r = rates(g[m]); left = 0
        for key, label, color, txt in OUTCOMES:
            k = {"correct": "C", "incorrect": "I", "abstain": "A", "partial": "P"}[key]
            w = r[k] / r["n"]
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.0)
            if r[k] >= 9:                                # label only segments wide enough to hold it
                ax.text(left + w / 2, y, str(r[k]), ha="center", va="center", fontsize=7, color=txt)
            left += w
    ax.set_yticks(range(len(rows)), [f"Qwen3-{m}" for m in rows])
    ax.set_xlim(0, 1); pct_axis(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of 199 graded questions (counts inside bars)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in OUTCOMES]
    ax.legend(handles, [l for _, l, _, _ in OUTCOMES], ncol=4, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=1, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/closedbook_outcomes.pdf"); fig.savefig(f"{OUT}/closedbook_outcomes.png")
    plt.close(fig)


def fig_metrics(g):
    fig, axes = plt.subplots(1, 3, figsize=(3.35, 1.75), sharey=True)
    panels = [("accuracy", "Accuracy"), ("hallucination", "Halluc. rate"), ("abstention", "Abstention")]
    for ax, (key, title) in zip(axes, panels):
        vals = [rates(g[m])[key] for m in MODELS]
        ax.bar(range(3), vals, width=0.68, color=[MODEL_COLOR[m] for m in MODELS], edgecolor=SURFACE, linewidth=1.0)
        for x, v in enumerate(vals):
            ax.text(x, v + 0.02, f"{v:.0%}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(3), MODELS); ax.set_title(title, pad=4)
        ax.set_ylim(0, 1); grid(ax); ax.tick_params(axis="x", length=0)
    pct_axis(axes[0])
    fig.supxlabel("Qwen3 model size", fontsize=7.5, color=INK2, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(f"{OUT}/closedbook_metrics.pdf"); fig.savefig(f"{OUT}/closedbook_metrics.png")
    plt.close(fig)


def fig_difficulty(g):
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.85), sharey=True)
    for ax, (key, title) in zip(axes, [("accuracy", "Accuracy"), ("abstention", "Abstention rate")]):
        for m in MODELS:
            vals = [rates(g[m][g[m]["difficulty"] == d])[key] for d in DIFFS]
            ax.plot(range(3), vals, color=MODEL_COLOR[m], linewidth=1.6, marker="o", markersize=4,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, label=f"Qwen3-{m}")
        ax.set_xticks(range(3), [d.capitalize() for d in DIFFS]); ax.set_xlim(-0.25, 2.25)
        ax.set_title(title, pad=4); ax.set_ylim(0, 1); grid(ax)
    pct_axis(axes[0])
    n = g["4B"]["difficulty"].value_counts()
    fig.supxlabel(f"Question difficulty (n = {n['easy']} / {n['medium']} / {n['hard']})", fontsize=7.5, color=INK2, y=0.02)
    axes[0].legend(loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.2)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(f"{OUT}/closedbook_difficulty.pdf"); fig.savefig(f"{OUT}/closedbook_difficulty.png")
    plt.close(fig)


def fig_domain(g):
    topics = sorted(TOPIC_LABEL, key=lambda t: rates(g["14B"][g["14B"]["topic"] == t])["accuracy"])
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    h = 0.26
    for j, m in enumerate(MODELS):
        vals = [rates(g[m][g[m]["topic"] == t])["accuracy"] for t in topics]
        ys = [i + (1 - j) * h for i in range(len(topics))]   # 4B on top within each group
        ax.barh(ys, vals, height=h, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1.0, label=f"Qwen3-{m}")
        for y, v in zip(ys, vals):
            ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=6, color=INK2)
    n = g["4B"]["topic"].value_counts()
    ax.set_yticks(range(len(topics)), [f"{TOPIC_LABEL[t]} ({n[t]})" for t in topics])
    ax.set_xlim(0, 1.05); pct_axis(ax, "x"); grid(ax, "x"); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Closed-book accuracy (n per domain)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0), frameon=False, handlelength=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(f"{OUT}/closedbook_domain.pdf"); fig.savefig(f"{OUT}/closedbook_domain.png")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    g = load()
    for m in MODELS:
        print(m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rates(g[m]).items()})
    fig_outcomes(g); fig_metrics(g); fig_difficulty(g); fig_domain(g)
    print("Wrote:", sorted(os.listdir(OUT)))
