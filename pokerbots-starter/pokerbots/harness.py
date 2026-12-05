"""Runs inside a bot's sandbox. Loads the team's file and speaks the protocol.

Usage: python -I harness.py /bot/bot.py

Protocol (newline-delimited JSON):
  engine -> bot: {"type": "round_start", "info": {...}}
                 {"type": "hand_start", "state": {...}}
                 {"type": "act", "id": N, "state": {...}}
                 {"type": "discard", "id": N, "state": {...}}
                 {"type": "hand_end", "result": {...}}
  bot -> engine: {"type": "ready"}                       (once, after loading)
                 {"id": N, "action": "...", "amount": X}  (reply to act)
                 {"id": N, "discard": "As"}              (reply to discard)
                 {"id": N, "error": "..."}               (bot raised)

The real stdout is kept for the protocol; the bot's own print() output is
redirected to stderr, which the engine collects as the team's log.
"""

import importlib.util
import inspect
import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pokerbots.bot import Action, Bot, GameState, HandResult, RoundInfo  # noqa: E402


def _load_bot_class(path: str):
    spec = importlib.util.spec_from_file_location("team_bot", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["team_bot"] = module
    spec.loader.exec_module(module)
    found = [
        obj for obj in vars(module).values()
        if inspect.isclass(obj) and issubclass(obj, Bot) and obj is not Bot
        and obj.__module__ == "team_bot"
    ]
    if not found:
        raise RuntimeError("no class subclassing pokerbots.Bot found in your file")
    if len(found) > 1:
        named = [c for c in found if c.__name__ in ("MyBot", "PlayerBot")]
        if len(named) == 1:
            return named[0]
        raise RuntimeError(
            "more than one Bot subclass found (" + ", ".join(c.__name__ for c in found)
            + "); name the one to run MyBot"
        )
    return found[0]


def main() -> None:
    proto_fd = os.dup(1)
    os.dup2(2, 1)  # anything the bot writes to stdout lands in its log
    proto = os.fdopen(proto_fd, "w", buffering=1)
    sys.stdout = sys.stderr

    def send(obj):
        proto.write(json.dumps(obj, separators=(",", ":")) + "\n")
        proto.flush()

    try:
        bot = _load_bot_class(sys.argv[1])()
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        send({"type": "load_error"})
        return
    send({"type": "ready"})

    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        t = msg.get("type")
        try:
            if t == "act":
                action = bot.get_action(GameState(msg["state"]))
                if not isinstance(action, Action):
                    raise TypeError(f"get_action returned {action!r}, not an Action")
                send({"id": msg["id"], **action.to_wire()})
            elif t == "discard":
                action = bot.get_discard(GameState(msg["state"]))
                send({"id": msg["id"], **action.to_wire()})
            elif t == "hand_start":
                bot.on_hand_start(GameState(msg["state"]))
            elif t == "hand_end":
                bot.on_hand_end(HandResult(msg["result"]))
            elif t == "round_start":
                bot.on_round_start(RoundInfo(msg["info"]))
            elif t == "ping":
                send({"id": msg["id"], "pong": True})
        except Exception as e:  # noqa: BLE001 - bot code may raise anything
            traceback.print_exc()
            sys.stderr.flush()
            if "id" in msg:
                send({"id": msg["id"], "error": type(e).__name__})


if __name__ == "__main__":
    main()
