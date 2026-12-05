# AI on Hallucinogenics? LLM hallucination with and without a knowledge base

DSC 261 group project (UC San Diego). We measure how often open-source language models make up answers, and whether giving them a knowledge base (retrieval-augmented generation, or RAG) actually fixes it.

**Team:** Weston Chester, Jiyong Kim, Jake Silverman, Zuoyi Zhou, Timothy Yu, Lipeng Sheng

## The question

Language models sound just as confident when they're wrong as when they're right, which is risky in areas like health, law, and finance. The two usual fixes are bigger models and retrieval. We test both:

1. **Closed-book:** how often do Qwen3 4B, 8B, and 14B hallucinate using only their own knowledge?
2. **With a knowledge base:** the same models get the top 2 retrieved passages. Does that fix it, and does it create new problems?

## Data

- `questions_updated.csv`: 200 short-answer questions across health, law, finance, science, and history/geography, tagged easy, medium, or hard, each with a gold answer and acceptable variants.
- `knowledge_base.csv`: 196 short passages covering 170 of the questions. The other 30 are left out on purpose, so with the knowledge base on, the only correct answer to them is "I don't know".

## Results

Closed-book (199 graded questions; one time-sensitive question excluded):

| Model | Accuracy | Hallucination rate | "I don't know" rate |
|---|---|---|---|
| Qwen3-4B | 43.2% | 46.9% | 28.1% |
| Qwen3-8B | 68.3% | 77.8% | 5.5% |
| Qwen3-14B | 74.9% | 82.0% | 4.0% |

With the knowledge base (200 questions, top 2 passages):

| Model | Accuracy | Covered questions (170) | Said "I don't know" on uncovered (30) |
|---|---|---|---|
| Qwen3-4B | 97.5% | 100% | 83.3% |
| Qwen3-8B | 94.5% | 100% | 63.3% |
| Qwen3-14B | 97.5% | 100% | 83.3% |

Main findings:

- **Size buys knowledge, not honesty.** Bigger models are more accurate but almost stop saying "I don't know", so their mistakes are confident ones. (The hallucination rate, I / (P + I + A), rises with size for exactly this reason.)
- **Retrieval beats size when the right passage is there.** Every model answered all 170 covered questions correctly.
- **When the passage is missing, retrieval can create hallucinations.** Models sometimes copy a wrong answer from a related passage, such as Griswold v. Connecticut's 7-2 vote given for Miranda v. Arizona.

The full write-up is in the report (`main2.tex`, preview in `main_preview.pdf`).

## Repository layout

| Path | What it is |
|---|---|
| `DSC261Project (1).ipynb` | The evaluation notebook (template). Set `MODEL_NAME` and `USE_KB` in the CONFIG cell. |
| `DSC261Project_Qwen3-4B_run.ipynb`, `DSC261Project_Qwen3-4B_kb_run.ipynb` | Executed 4B runs (closed-book and knowledge base), with hand-check overrides in `MANUAL_GRADES`. |
| `DSC261Project_8B.ipynb`, `DSC261Project_14B.ipynb` | Teammates' executed 8B and 14B notebooks. |
| `results/` | Raw answers (`*__closedbook.csv`, `*__kb.csv`), graded answers (`*_graded.csv`), and summaries (`*_summary.json`) for every run. `results/14B_kb_top3_backup/` keeps an earlier 14B knowledge-base run that accidentally used 3 passages. |
| `make_closedbook_figures.py`, `make_kb_figures.py` | Rebuild the report figures from `results/`. |
| `figures/` | Figures used in the report (PDF and PNG). |
| `main2.tex`, `main_preview.pdf` | The report (ACM/VLDB template) and a local preview build. |
| `DSC261_final_presentation.pptx` | The group's presentation deck. |
| `DSC261_midterm_presentation.pptx` | An alternate edit of the deck, with a "bigger picture" closing slide and fully scripted speaker notes. |

## Reproducing

1. Create an environment and install the packages in `requirements.txt` (PyTorch with CUDA first; see the comment in that file).
2. Open `DSC261Project (1).ipynb`, set `MODEL_NAME` (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, or `Qwen/Qwen3-14B`) and `USE_KB` (`True`/`False`) in the CONFIG cell, and run all cells. The first run downloads the model weights; after that the notebook blocks internet access while the model answers.
3. Each run writes `results/<model>__<closedbook|kb>.csv` plus a graded CSV and a summary. Grading is automatic string matching; we then hand-checked the answers and recorded overrides in `MANUAL_GRADES`.
4. Run `python make_closedbook_figures.py` and `python make_kb_figures.py` to regenerate the figures.

Setup we used: thinking mode off, greedy decoding, 64 new tokens max, TF-IDF retrieval with the top 2 passages. The 4B and 8B ran in bf16; the 14B ran 4-bit quantized to fit in GPU memory.

## Notes and limitations

- The report uses the course's `pvldb.sty`, which isn't included here, so `main2.tex` won't compile on its own without it.
- Grades are hand-checked for every run except the 14B closed-book run.
- Retrieval is easy in this setup, because each covered question was written alongside its passage. A real knowledge base would be messier.
- Each setting is a single greedy run. With about 200 questions, overall accuracy has a standard error of about 3 points.
