"""Summarize Claude Code usage for this repo from the local session transcripts.

Claude Code stores transcripts as JSONL in ~/.claude/projects/<encoded repo path>/.
This script reads them (read-only) and prints one row per session: time span, number of
user prompts, models, and token counts. It doesn't estimate cost.

    uv run python scripts/ai_usage.py           # print a markdown table
    uv run python scripts/ai_usage.py --write   # also refresh the table in docs/ai_usage.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRANSCRIPTS = Path.home() / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(ROOT))
USAGE_DOC = ROOT / "docs" / "ai_usage.md"
BEGIN, END = "<!-- ai-usage:begin -->", "<!-- ai-usage:end -->"
TOKEN_KEYS = (
    "input_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "output_tokens",
)


def is_user_prompt(rec: dict) -> bool:
    """A prompt typed by the user, not a tool result or an injected meta message."""
    if rec.get("type") != "user" or rec.get("isMeta") or rec.get("isSidechain"):
        return False
    content = rec.get("message", {}).get("content")
    if isinstance(content, str):
        return True
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("type") == "text" for b in content
    )


def summarize() -> list[dict]:
    sessions: dict[str, dict] = defaultdict(
        lambda: {
            "times": [],
            "prompts": 0,
            "models": set(),
            "msg_ids": set(),
            **dict.fromkeys(TOKEN_KEYS, 0),
        }
    )
    for path in sorted(TRANSCRIPTS.rglob("*.jsonl")):
        # subagent transcripts live under <session-id>/...; count them toward the parent session
        rel = path.relative_to(TRANSCRIPTS)
        session_id = rel.parts[0] if len(rel.parts) > 1 else path.stem
        s = sessions[session_id]
        for line in path.open(encoding="utf-8"):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ts := rec.get("timestamp"):
                s["times"].append(ts)
            if is_user_prompt(rec):
                s["prompts"] += 1
            if rec.get("type") != "assistant":
                continue
            msg = rec.get("message", {})
            # one API response can be split over several records: count it once
            msg_id = msg.get("id") or rec.get("requestId") or rec.get("uuid")
            if msg_id in s["msg_ids"]:
                continue
            s["msg_ids"].add(msg_id)
            if (model := msg.get("model")) and not model.startswith("<"):
                s["models"].add(model)
            usage = msg.get("usage") or {}
            for k in TOKEN_KEYS:
                s[k] += usage.get(k) or 0

    rows = []
    for sid, s in sessions.items():
        if not s["times"]:
            continue
        rows.append(
            {
                "session": sid[:8],
                "start": min(s["times"])[:16].replace("T", " "),
                "end": max(s["times"])[:16].replace("T", " "),
                "prompts": s["prompts"],
                "api_calls": len(s["msg_ids"]),
                "models": ", ".join(sorted(s["models"])),
                **{k: s[k] for k in TOKEN_KEYS},
            }
        )
    return sorted(rows, key=lambda r: r["start"])


def to_markdown(rows: list[dict]) -> str:
    head = "| session | start (UTC) | end (UTC) | prompts | API calls | models | input | cache write | cache read | output |"
    sep = "|" + "---|" * 10
    lines = [head, sep]
    for r in rows:
        lines.append(
            f"| {r['session']} | {r['start']} | {r['end']} | {r['prompts']} | {r['api_calls']} "
            f"| {r['models']} | " + " | ".join(f"{r[k]:,}" for k in TOKEN_KEYS) + " |"
        )
    if rows:
        tot = {k: sum(r[k] for r in rows) for k in ("prompts", "api_calls", *TOKEN_KEYS)}
        lines.append(
            f"| **total** | | | {tot['prompts']} | {tot['api_calls']} | | "
            + " | ".join(f"{tot[k]:,}" for k in TOKEN_KEYS)
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write", action="store_true", help=f"update the table in {USAGE_DOC.name}"
    )
    args = parser.parse_args()

    if not TRANSCRIPTS.is_dir():
        raise SystemExit(f"No transcripts found at {TRANSCRIPTS}")
    table = to_markdown(summarize())
    print(table)
    if args.write:
        text = USAGE_DOC.read_text(encoding="utf-8")
        pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.DOTALL)
        USAGE_DOC.write_text(pattern.sub(f"{BEGIN}\n{table}\n{END}", text), encoding="utf-8")
        print(f"\nUpdated {USAGE_DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
