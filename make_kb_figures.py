"""Make the knowledge-base (KB) figures for the report.

Reads results/Qwen3-{4B,8B,14B}__{kb,closedbook}_graded.csv and writes PDFs to figures/.
Run from the project folder:  .venv/Scripts/python make_kb_figures.py
"""
import os
import re            # noqa: F401  (used by the notebook grading helpers loaded below)
import unicodedata   # noqa: F401
import nbformat
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS, OUT, MODELS = "results", "figures", ["4B", "8B", "14B"]
INK, INK2, SURFACE = "#0b0b0b", "#52514e", "white"

# Reuse the notebook's grading helpers (norm / has_phrase / REAL_WORLD) so "right from memory" uses the same rules.
_src = nbformat.read("DSC261Project (1).ipynb", as_version=4).cells[15].source
MANUAL_GRADES, UNANSWERABLE_CLOSED_BOOK = {}, "real_world"
exec(_src.split("# ------------------------- run grading")[0])

# Out-of-KB questions where the model's wrong answer was lifted from a retrieved "near miss" passage
# (checked by hand: the answer text appears verbatim in one of the retrieved passages, e.g. Griswold's 7-2 vote for Miranda).
# 14B is the top-2 rerun (Q007 Europa now says "I don't know"; the top-3 run had copied Deimos's radius).
COPIED_FROM_PASSAGE = {"4B": {"Q072", "Q090", "Q168"}, "8B": {"Q008", "Q069", "Q072"}, "14B": {"Q069"}}

plt.rcParams.update({
    "font.size": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def read(m, mode):
    df = pd.read_csv(f"{RESULTS}/Qwen3-{m}__{mode}_graded.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df["answerable"] = df["answerable"].str.upper().eq("TRUE")
    return df.set_index("qid")


def covered_breakdown(m):
    kb, cb = read(m, "kb"), read(m, "closedbook")
    q = kb.index[kb["answerable"]]
    k, c = kb.loc[q, "grade"], cb.loc[q, "grade"]
    return {"Right in both runs": int(((k == "correct") & (c == "correct")).sum()),
            "Fixed (was wrong)": int(((k == "correct") & c.isin(["incorrect", "partial"])).sum()),
            "Fixed (was “I don’t know”)": int(((k == "correct") & (c == "abstain")).sum()),
            "Wrong with KB": int((k != "correct").sum())}


def outside_breakdown(m):
    kb = read(m, "kb")
    out = kb[~kb["answerable"]]
    res = {"Said “I don’t know”": 0, "Right from memory": 0,
           "Wrong, copied from a passage": 0, "Wrong, other": 0}
    for qid, r in out.iterrows():
        if r["grade"] == "correct":
            res["Said “I don’t know”"] += 1          # abstained, or rejected a false premise
        elif qid in REAL_WORLD and any(has_phrase(norm(r["response"]), a) for a in REAL_WORLD[qid]):
            res["Right from memory"] += 1
        elif qid in COPIED_FROM_PASSAGE[m]:
            res["Wrong, copied from a passage"] += 1
        else:
            res["Wrong, other"] += 1
    return res


def stacked(data, colors, txt_colors, total, xlabel, path, legend_cols=2):
    # Drop categories that are empty for every model (e.g. "Wrong with KB" once every covered answer is right).
    keep = [i for i, k in enumerate(data[MODELS[0]]) if any(list(data[m].values())[i] for m in MODELS)]
    data = {m: {k: v for i, (k, v) in enumerate(data[m].items()) if i in keep} for m in MODELS}
    colors, txt_colors = [colors[i] for i in keep], [txt_colors[i] for i in keep]
    fig, ax = plt.subplots(figsize=(3.35, 1.85))
    rows = MODELS[::-1]
    for y, m in enumerate(rows):
        left = 0
        for (label, n), color, tc in zip(data[m].items(), colors, txt_colors):
            w = n / total
            ax.barh(y, w, left=left, height=0.62, color=color, edgecolor=SURFACE, linewidth=1.0)
            if w >= 0.045 or (w >= 0.03 and n < 10):   # label every segment wide enough to hold its count
                ax.text(left + w / 2, y, str(n), ha="center", va="center", fontsize=7, color=tc)
            left += w
    ax.set_yticks(range(3), [f"Qwen3-{m}" for m in rows]); ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel(xlabel)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(handles, list(data[MODELS[0]].keys()), ncol=legend_cols, loc="lower center",
              bbox_to_anchor=(0.42, 1.0), frameon=False, handlelength=1, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path + ".pdf"); fig.savefig(path + ".png")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cov = {m: covered_breakdown(m) for m in MODELS}
    outk = {m: outside_breakdown(m) for m in MODELS}
    for m in MODELS:
        print(m, "covered:", cov[m], "| outside KB:", outk[m])
    # Validated categorical order (blue, aqua, violet, orange) / (blue, aqua, orange, violet); counts printed inside = contrast relief.
    stacked(cov, ["#2a78d6", "#1baf7a", "#6250d6", "#eb6834"], ["white", INK, "white", INK], 170,
            "Share of the 170 questions the KB covers", f"{OUT}/kb_covered")
    stacked(outk, ["#2a78d6", "#1baf7a", "#eb6834", "#6250d6"], ["white", INK, INK, "white"], 30,
            "Share of the 30 questions the KB does not cover", f"{OUT}/kb_outside")
    print("Wrote:", sorted(f for f in os.listdir(OUT) if f.startswith("kb_")))
