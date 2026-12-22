# Work log

One entry per work session, newest at the bottom. Numbers must cite their source.

Template:

```
## YYYY-MM-DD — Session <n>: <goal>
- Tool / AI: <e.g. Claude Code (Opus 5.5), VS Code>
- Goal:
- Done:
- Results (with source):
- Decisions (and why):
- Open items → review_log: R<n>, ...
- Next step (proposed, not yet decided):
```

---

## 2026-12-22 — Session 1: input check and repo setup
- Tool / AI: Claude Code (Opus 5.5) in VS Code
- Goal: check the input files for safety, then prepare the environment, repo and AI working rules.
- Done:
  - Security scan of the PDF and CSVs. Found no scripts, actions, embedded files or hidden text,
    no CSV formula injection, and no prompt injection.
  - Created the `uv` project (Python 3.12, pandas, numpy, scipy, matplotlib, seaborn,
    scikit-learn, statsmodels, jupyterlab; dev: pytest, ruff) and the Jupyter kernel
    "Python (seznam-mlr)".
  - Moved the inputs to `data/raw/` and the PDF to `docs/assignment/`.
  - Wrote the Czech text (`assignment_cs.md`) and a literal English translation with translator
    notes and a glossary (`assignment_en.md`).
  - Wrote `CLAUDE.md` (working rules), this log, `review_log.md`, `ai_usage.md` and
    `scripts/ai_usage.py`.
  - Initialized git with a `.gitignore`.
- Results: first data observations are logged as R1–R5 in `review_log.md`. They come from an ad-hoc
  check, so reproduce them in a notebook.
- Decisions: work in English and translate to Czech at the end. Work step by step, discussing
  before implementing.
- Next step (proposed): Part 1, starting with loading and exploring `bids_train.csv`.
