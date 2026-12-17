# RunMemory in BAND

BAND coordinates AI coding agents and people in shared rooms. RunMemory joins as a teammate there:
`@RunMemory has anyone trained distilbert on sst-2?` → "Already trained by Arjun (run-017, 90.5%), saved at
s3://…, here's the code to load it".

There are two ways in, and you can use both:
1. **RunMemory as a BAND agent** (`runmemory_band_agent.py`). It lives in rooms and answers anyone.
   - In the BAND app, create a remote agent named **RunMemory** and copy its Agent ID and API key.
   - `pip install -r integrations/band/requirements.txt` (Python 3.11+).
   - Add to `.env`: `RUNMEMORY_BAND_AGENT_ID=...`, `RUNMEMORY_BAND_API_KEY=...` (plus `ANTHROPIC_API_KEY`).
   - Run `python integrations/band/runmemory_band_agent.py` while RunMemory is running.
2. **RunMemory as a tool for the coding agents BAND coordinates** (Claude Code, Cursor, Codex). Add the MCP
   server from `integrations/mcp/`, so every agent checks before it trains.

Demo idea: in a BAND room, a coding agent is asked to "fine-tune distilbert on sst-2". It checks RunMemory,
finds Arjun's model, and reuses it instead. BAND shows the hand-off.
