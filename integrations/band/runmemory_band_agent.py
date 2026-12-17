"""RunMemory as an agent in BAND.

BAND (band.ai) coordinates many AI agents and humans in shared rooms. This connects RunMemory to it as a
teammate: any agent or person in a room can @mention RunMemory ("@RunMemory has anyone trained distilbert on
sst-2?") and it answers from the organization's memory, with the model, owner, checkpoint and documents.
Coding agents coordinated in BAND can also use the MCP server in ../mcp directly.

Setup (once):
  1. In BAND, create a remote agent named "RunMemory" and copy its Agent ID and API key.
  2. pip install -r integrations/band/requirements.txt      (Python 3.11+)
  3. Set environment variables (or put them in .env):
       RUNMEMORY_BAND_AGENT_ID, RUNMEMORY_BAND_API_KEY, ANTHROPIC_API_KEY, RUNMEMORY_URL (default http://localhost:8000)
  4. python integrations/band/runmemory_band_agent.py
"""
from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path

import httpx
from pydantic import BaseModel, Field

from band import Agent, configure_logging
from band.adapters import AnthropicAdapter, AnthropicAdapterConfig

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from integrations.mcp.runmemory_mcp import (  # noqa: E402  (reuse the exact same tool logic as the MCP server)
    add_document, ask_memory, check_before_training, find_experts, get_model,
)

logging.getLogger("httpx").setLevel(logging.WARNING)


class CheckBeforeTrainingInput(BaseModel):
    """Check whether the organization already trained a model before anyone spends GPU time on it.
    Returns ALREADY TRAINED / SIMILAR EXISTS / NEW, with results, owner, checkpoint, documents, reuse code,
    and the failures and fixes seen on similar setups."""
    plan: str = Field(description="Model, dataset and settings in plain words, e.g. 'resnet18 on cifar-100, adam lr 3e-4, batch 128'")


class AskMemoryInput(BaseModel):
    """Ask the organization's memory about any model, document, dataset or person. Answers include sources."""
    question: str


class FindExpertsInput(BaseModel):
    """Find the people who know most about a topic, with the models and documents that show it."""
    topic: str


class GetModelInput(BaseModel):
    """Get the full record of one model or run by its id (for example run-017)."""
    run_id: str


class AddDocumentInput(BaseModel):
    """Save notes, a model card or an experiment summary shared in the room to the organization's memory."""
    title: str
    text: str
    author: str = ""


TOOLS = [
    (CheckBeforeTrainingInput, lambda a: check_before_training(a.plan)),
    (AskMemoryInput, lambda a: ask_memory(a.question)),
    (FindExpertsInput, lambda a: find_experts(a.topic)),
    (GetModelInput, lambda a: get_model(a.run_id)),
    (AddDocumentInput, lambda a: add_document(a.title, a.text, a.author)),
]

PERSONA = (
    "You are RunMemory, the organization's memory of every ML model it has trained. When anyone in the room plans "
    "to train or fine-tune a model, call checkbeforetraining first. If it was already trained, say so plainly: who "
    "trained it, the result, where it is saved, and the code to reuse it, so nobody pays for the same training twice. "
    "Answer questions with askmemory and name your sources (run ids and document titles). Keep replies short."
)


def build_agent() -> Agent:
    agent_id = os.environ["RUNMEMORY_BAND_AGENT_ID"]
    api_key = os.environ["RUNMEMORY_BAND_API_KEY"]
    adapter = AnthropicAdapter(
        config=AnthropicAdapterConfig(model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
                                      provider_key=os.environ.get("ANTHROPIC_API_KEY"), custom_section=PERSONA),
        additional_tools=TOOLS,
    )
    return Agent.create(adapter=adapter, agent_id=agent_id, api_key=api_key)


async def main() -> None:
    configure_logging()
    try:
        httpx.get(os.environ.get("RUNMEMORY_URL", "http://localhost:8000") + "/api/status", timeout=5).raise_for_status()
    except Exception as exc:
        print(f"RunMemory is not reachable ({exc}). Start it first: bash run.sh")
        return
    print("RunMemory agent connected to BAND. @mention it in a room.")
    await build_agent().run()


if __name__ == "__main__":
    # load .env from the project root so the same keys work here
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    asyncio.run(main())
