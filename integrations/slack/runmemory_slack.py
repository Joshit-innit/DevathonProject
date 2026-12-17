"""RunMemory in Slack: check before training, ask questions, find experts, without leaving the chat.

  /runmemory check fine-tune distilbert on sst-2 with lr 5e-5
  /runmemory ask what is our best cifar-100 model?
  /runmemory who knows about ViT on T4?
  @RunMemory has anyone trained a churn model?

Uses Socket Mode, so no public URL is needed. Setup in README.md (about 5 minutes).
Needs SLACK_BOT_TOKEN (xoxb-...) and SLACK_APP_TOKEN (xapp-...), plus a running RunMemory (RUNMEMORY_URL).
"""
from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integrations.mcp.runmemory_mcp import ask_memory, check_before_training, find_experts  # noqa: E402

logging.getLogger("httpx").setLevel(logging.WARNING)

HELP = ("*RunMemory*: your organization's memory of every model it has trained.\n"
        "• `/runmemory check <model, dataset, settings>`: has anyone trained this already?\n"
        "• `/runmemory ask <question>`: anything about our models and documents\n"
        "• `/runmemory who knows <topic>`: find the right person\n"
        "Or just @mention me with a question.")


def to_slack(text: str) -> str:
    """Markdown from the tools -> Slack mrkdwn."""
    text = re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)
    return text.replace("```python", "```")


def handle(text: str) -> str:
    """Route a command or a mention to the right RunMemory tool. Pure function, easy to test."""
    text = re.sub(r"<@[A-Z0-9]+>", "", text or "").strip()
    low = text.lower()
    if not text or low in ("help", "?"):
        return HELP
    try:
        if low.startswith("check "):
            return to_slack(check_before_training(text[6:]))
        if low.startswith(("who ", "who knows", "expert")):
            topic = re.sub(r"^(who knows( about)?|who|experts?( on| in)?)\s*", "", text, flags=re.I)
            return "*People who know about this:*\n" + find_experts(topic or text)
        if low.startswith("ask "):
            text = text[4:]
        if re.search(r"\b(train|fine-?tune)\b", low) and re.search(r"\b(on|with)\b", low) and "?" not in text:
            return to_slack(check_before_training(text))
        return to_slack(ask_memory(text))
    except Exception as exc:
        return f"RunMemory could not answer: {exc}. Is the RunMemory server running at {os.environ.get('RUNMEMORY_URL', 'http://localhost:8000')}?"


def main() -> None:
    from slack_bolt import App
    from slack_bolt.adapter.socket_mode import SocketModeHandler

    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    app = App(token=os.environ["SLACK_BOT_TOKEN"])

    @app.command("/runmemory")
    def slash(ack, respond, command):
        ack()
        respond(text=handle(command.get("text", "")), response_type="in_channel")

    @app.event("app_mention")
    def mention(event, say):
        say(text=handle(event.get("text", "")), thread_ts=event.get("thread_ts") or event.get("ts"))

    print("RunMemory is listening in Slack. Try /runmemory help")
    SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"]).start()


if __name__ == "__main__":
    main()
