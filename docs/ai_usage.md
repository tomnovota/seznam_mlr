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

## Sessions (generated)

Refresh with `uv run python scripts/ai_usage.py --write`. Times are UTC; token counts come from the
transcripts.

<!-- ai-usage:begin -->
| session | start (UTC) | end (UTC) | prompts | API calls | models | input | cache write | cache read | output |
|---|---|---|---|---|---|---|---|---|---|
| b4603258 | 2026-12-22 15:41 | 2026-12-22 16:52 | 3 | 22 | claude-opus-5-5 | 46 | 75,426 | 952,575 | 24,205 |
| **total** | | | 3 | 22 | | 46 | 75,426 | 952,575 | 24,205 |
<!-- ai-usage:end -->
