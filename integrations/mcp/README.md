# RunMemory for AI coding agents (MCP)

Give Claude Code, Cursor, Claude Desktop, Codex, or the agents you coordinate in **BAND** six tools:
`check_before_training`, `ask_memory`, `find_experts`, `get_model`, `log_training_run`, `add_document`.
The server's instructions tell the agent to check RunMemory **before writing or launching training code**,
so an agent about to retrain DistilBERT on SST-2 is told "already trained by Arjun, here's the checkpoint
and the code to load it".

Start RunMemory first (`bash run.sh`), then install the MCP library once:
```bash
pip install "mcp>=1.2" httpx
```

## Claude Code
```bash
claude mcp add runmemory -e RUNMEMORY_URL=http://localhost:8000 -e RUNMEMORY_AUTHOR=YourName \
  -- python /ABSOLUTE/PATH/devathonproject/integrations/mcp/runmemory_mcp.py
```
Or copy `integrations/mcp/mcp.json` to the project root as `.mcp.json` (`cp integrations/mcp/mcp.json .mcp.json`) so everyone on the team gets it.

## Cursor (`.cursor/mcp.json`) / Claude Desktop (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "runmemory": {
      "command": "python",
      "args": ["/ABSOLUTE/PATH/devathonproject/integrations/mcp/runmemory_mcp.py"],
      "env": {"RUNMEMORY_URL": "http://localhost:8000", "RUNMEMORY_AUTHOR": "YourName"}
    }
  }
}
```

## Try it
Ask your agent: *"Write a script to fine-tune distilbert on sst-2 with lr 5e-5."* It calls
`check_before_training` first and tells you the model already exists.
