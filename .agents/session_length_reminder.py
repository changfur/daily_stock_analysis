#!/usr/bin/env python3
"""Antigravity PreInvocation hook for automatic session length reminders."""

import json
import os
import sys
import tempfile
from typing import Tuple

# Closing reminder hint injected once per threshold tier (customized for this repo)
CUSTOM_CLOSING_HINT = (
    "告知目前對話已累積較多輪次，若當前階段任務告一段落"
    "（若有未提交變更或暫存待辦請先確認交接摘要），建議開啟新 Session 以節省 Token 消耗並維持最佳推理品質。"
)


def _get_level(
    user_turns: int,
    steps: int,
    compactions: int,
    steps_since_cp: int,
    live_tokens: int,
) -> int:
    # Level 3: >= 14 turns AND (compactions >= 3 OR live context >= 800k tokens OR steps >= 1400)
    if user_turns >= 14 and (compactions >= 3 or live_tokens >= 800000 or steps >= 1400):
        return 3
    # Level 2: >= 10 turns AND (compactions >= 2 OR live context >= 600k tokens OR steps >= 1000)
    if user_turns >= 10 and (compactions >= 2 or live_tokens >= 600000 or steps >= 1000):
        return 2
    # Level 1: >= 6 turns AND (steps after compaction >= 180 OR live context >= 420k tokens OR steps >= 600)
    if user_turns >= 6 and (
        (compactions >= 1 and steps_since_cp >= 180)
        or live_tokens >= 420000
        or steps >= 600
    ):
        return 1
    return 0


def _resolve_compact_transcript(transcript_path: str) -> str:
    if not isinstance(transcript_path, str) or not transcript_path.strip():
        return ""
    tp = transcript_path.strip()
    if os.path.basename(tp).lower() == "transcript_full.jsonl":
        compact = os.path.join(os.path.dirname(tp), "transcript.jsonl")
        if os.path.isfile(compact):
            return compact
    return tp if os.path.isfile(tp) else ""


def _parse_transcript_metrics(
    transcript_file: str,
    steps: int,
) -> Tuple[int, int, int, int, int, bool]:
    user_turns = 0
    compactions = 0
    last_cp_step = 0
    live_tokens = 0
    last_user_step = -1
    last_planner_step = -1
    max_step_seen = 0

    if not transcript_file or not os.path.isfile(transcript_file):
        return (0, 0, 0, 0, steps, False)

    try:
        with open(transcript_file, "r", encoding="utf-8", errors="replace") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if not isinstance(rec, dict):
                    continue
                rec_type = rec.get("type")
                rec_source = rec.get("source")
                step_idx = int(rec.get("step_index", 0) or 0)
                if step_idx > max_step_seen:
                    max_step_seen = step_idx

                if rec_type == "USER_INPUT" and rec_source == "USER_EXPLICIT":
                    user_turns += 1
                    if step_idx >= last_user_step:
                        last_user_step = step_idx
                elif rec_type == "CHECKPOINT":
                    compactions += 1
                    if step_idx >= last_cp_step:
                        last_cp_step = step_idx
                elif rec_type == "PLANNER_RESPONSE":
                    if step_idx >= last_planner_step:
                        last_planner_step = step_idx
                    in_tok = int(rec.get("input_tokens") or 0)
                    cache_tok = int(rec.get("cache_read_tokens") or 0)
                    live_tokens = in_tok + cache_tok
    except Exception:
        return (0, 0, 0, 0, steps, False)

    eff_steps = steps if steps > 0 else max_step_seen
    steps_since_cp = max(0, eff_steps - last_cp_step) if compactions > 0 else eff_steps
    is_user_turn_wakeup = (last_user_step >= 0) and (last_user_step >= last_planner_step)
    return (user_turns, compactions, steps_since_cp, live_tokens, eff_steps, is_user_turn_wakeup)


def _get_state_path(payload: dict) -> str:
    artifact_dir = payload.get("artifactDirectoryPath") or ""
    if isinstance(artifact_dir, str) and artifact_dir.strip():
        scratch_dir = os.path.join(artifact_dir, "scratch")
        os.makedirs(scratch_dir, exist_ok=True)
        return os.path.join(scratch_dir, ".session_reminder_state.json")
    return os.path.join(tempfile.gettempdir(), "agy_session_reminder_state.json")


def _load_state(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(path: str, state: dict) -> None:
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=True)
    except Exception:
        pass


def main() -> None:
    try:
        raw = sys.stdin.read()
        if not raw or not raw.strip():
            print("{}")
            return
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            print("{}")
            return

        # Only check on invocation 0 of a wakeup to avoid mid-tool-loop triggers
        if int(payload.get("invocationNum", 0) or 0) != 0:
            print("{}")
            return

        steps = int(payload.get("initialNumSteps", 0) or 0)
        transcript_file = _resolve_compact_transcript(payload.get("transcriptPath") or "")
        user_turns, compactions, steps_since_cp, live_tokens, eff_steps, is_user_turn_wakeup = (
            _parse_transcript_metrics(transcript_file, steps)
        )

        # Trigger only when user explicitly sends a new message (ignore background/subagent wakeups)
        if not is_user_turn_wakeup or user_turns < 6:
            print("{}")
            return

        level = _get_level(user_turns, eff_steps, compactions, steps_since_cp, live_tokens)
        if level <= 0:
            print("{}")
            return

        conv_id = str(payload.get("conversationId") or "default")
        state_path = _get_state_path(payload)
        state = _load_state(state_path)
        prev_entry = state.get(conv_id)
        if isinstance(prev_entry, dict):
            prev_level = int(prev_entry.get("level", 0) or 0)
            prev_last_turn = int(prev_entry.get("lastUserTurn", 0) or 0)
        else:
            prev_level = int(prev_entry or 0)
            prev_last_turn = 0

        # Tiered deduplication + minimum 3 user-turn cooldown between reminders
        if level <= prev_level:
            print("{}")
            return
        if prev_last_turn > 0 and (user_turns - prev_last_turn) < 3:
            print("{}")
            return

        state[conv_id] = {"level": level, "lastUserTurn": user_turns}
        _save_state(state_path, state)

        tokens_wan = round(live_tokens / 10000.0, 1)
        msg = (
            f"[Session 長度自動提醒] 目前使用者對話第 {user_turns} 輪、"
            f"即時 Context 約 {tokens_wan:.1f} 萬 Tokens、累計 {eff_steps} 步（提醒等級 {level}/3）。"
            "請在完成本輪使用者的問題或任務後，僅於本輪回覆最末尾附上一行簡短提醒"
            "（後續回合未再收到本訊息時請勿重複提醒）："
            + CUSTOM_CLOSING_HINT
        )
        # Stdout must match the Antigravity PreInvocation protojson contract
        out = {"injectSteps": [{"systemMessage": {"systemMessage": msg}}]}
        print(json.dumps(out, ensure_ascii=True))
    except Exception:
        print("{}")


if __name__ == "__main__":
    main()
    sys.exit(0)
