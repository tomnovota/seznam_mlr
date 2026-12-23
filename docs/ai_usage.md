# AI usage

How AI was used to solve this assignment, kept so it's transparent and can be discussed at the
interview if asked.

## Tools

- **Claude Code** (VS Code extension), model Claude Opus 5.5. Working rules: `CLAUDE.md`.
- Raw session transcripts (local only, not in the repo):
  `~/.claude/projects/-home-user-interviews-seznam-mlr/*.jsonl`
- For cost and plan usage, use `/usage` in Claude Code or `npx ccusage@latest` (reads the same
  transcripts).

## Role of AI vs. my own work

What the AI did, and what I decided, checked or wrote myself. Fill this in per session (see
`worklog.md`).

| Session | AI did | I decided / verified |
|---|---|---|
| 1 (2026-12-22) | Security scan of the inputs; environment and repo setup; draft translation of the assignment; working rules | Working rules and workflow; translation review: pending |
| 2 (2026-12-23) | Initial scan of the assignment and data; `seznam_mlr.data` + tests; exploration notebooks 00/01; exploration report; review log R6–R11 | Notebook structure, prep outputs, deferring R6; caught the wrong "midnight" claim (fixed); decided R4 (price 0 + reserve-price what-if) and R7 (fractional ties) |

## Sessions (generated)

Refresh with `uv run python scripts/ai_usage.py --write`. Times are UTC; token counts come from the
transcripts.

<!-- ai-usage:begin -->
| session | start (UTC) | end (UTC) | prompts | API calls | models | input | cache write | cache read | output |
|---|---|---|---|---|---|---|---|---|---|
| b4603258 | 2026-12-22 15:41 | 2026-12-22 17:34 | 6 | 34 | claude-opus-5-5 | 76 | 84,619 | 1,824,759 | 37,847 |
| 874aba25 | 2026-12-23 06:55 | 2026-12-23 09:08 | 5 | 39 | claude-opus-5-5 | 86 | 114,249 | 3,417,159 | 75,819 |
| **total** | | | 11 | 73 | | 162 | 198,868 | 5,241,918 | 113,666 |
<!-- ai-usage:end -->
