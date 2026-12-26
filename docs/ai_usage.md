# AI usage

How AI was used to solve this assignment, kept so it's transparent and can be discussed at the
interview if asked.

## Tools

- **Claude Code** (VS Code extension), models Claude Opus 5.5 (sessions 1–5) and 5.6 (sessions 6–7). Working rules: `CLAUDE.md`.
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
| 3 (2026-12-23) | `seznam_mlr.auction` + tests; Part 1 notebook 02 (1.1–1.6) with checks and result texts; review log updates (R1, R4, R7, R9, R11, R12) | Approved each step; chose the WTP method (R9: within-auction regression); asked for a consistency audit and a final check of Part 1 (which caught wording/number errors in the AI's texts, fixed) |
| 4 (2026-12-23/24) | Part 2 notebook 03 (2.1–2.5 + reserve what-if) with checks and result texts; `run_online_auctions` / `online_second_price` + tests; recovered the exact prob formula; review log R13–R17 | Approved each step; proposed the what-if on monetising single-bidder auctions (AI suggested the score-based reserve); asked for an end-of-session correctness review; decided to revisit Part 1 in the light of Part 2 (R17 per-impression WTP, R11, R13) and approved its wording; confirmed the cleaning decisions |
| 5 (2026-12-24) | Part 3 notebook 04, `clickmodel.py` and caching + tests; nested CV, evening holdout, bootstrap; test predictions and revenue; review log R18–R23 | Challenged the initial plan as anchored on earlier notes; questioned the use of the test set, tuning and metrics; decided the training rows (R3), ÷10 (R6), the final model (R20) and to report the unstable selection rule (R23) |
| 6 (2026-12-24) | Outline and first draft of the submission notebook; review log R24 | Submission in English; what to leave out; direct explanation of the model choice (R24) |
| 7 (2026-12-26) | Revised the submission; Czech report and PDF; README | Section-by-section review of the draft with requested changes; edited the notebook directly; approved the revision plan; kept bidder + feature_2 (R25) |

## Sessions (generated)

Refresh with `uv run python scripts/ai_usage.py --write`. Times are UTC; token counts come from the
transcripts.

<!-- ai-usage:begin -->
| session | start (UTC) | end (UTC) | prompts | API calls | models | input | cache write | cache read | output |
|---|---|---|---|---|---|---|---|---|---|
| b4603258 | 2026-12-22 15:41 | 2026-12-22 17:34 | 6 | 34 | claude-opus-5-5 | 76 | 84,619 | 1,824,759 | 37,847 |
| 874aba25 | 2026-12-23 06:55 | 2026-12-23 09:08 | 5 | 41 | claude-opus-5-5 | 90 | 115,685 | 3,703,180 | 76,755 |
| e330e849 | 2026-12-23 09:13 | 2026-12-23 15:30 | 8 | 45 | claude-opus-5-5 | 106 | 115,170 | 3,970,467 | 63,786 |
| 317dd2bc | 2026-12-23 15:38 | 2026-12-23 16:57 | 10 | 65 | claude-opus-5-5 | 146 | 174,354 | 8,437,547 | 92,809 |
| 5ec09627 | 2026-12-23 17:00 | 2026-12-24 00:40 | 15 | 115 | claude-opus-5-5 | 258 | 478,283 | 19,683,659 | 158,660 |
| **total** | | | 44 | 300 | | 676 | 968,111 | 37,619,612 | 429,857 |
<!-- ai-usage:end -->
