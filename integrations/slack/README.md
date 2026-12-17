# RunMemory in Slack

1. On api.slack.com/apps: **Create New App > From a manifest**, then paste `manifest.yml`. Install it to your workspace.
2. Copy the **Bot token** (`xoxb-…`, under OAuth & Permissions). Then go to **Basic Information > App-Level Tokens**,
   create one with the `connections:write` scope, and copy it (`xapp-…`).
3. Add them to `.env`: `SLACK_BOT_TOKEN=xoxb-…` and `SLACK_APP_TOKEN=xapp-…`
   (plus `RUNMEMORY_TOKEN=…` if logins are on).
4. `pip install slack_bolt "mcp>=1.2"`, then `python integrations/slack/runmemory_slack.py` while RunMemory runs.
5. In Slack: `/runmemory check fine-tune distilbert on sst-2`, or `@RunMemory who knows about ViT on T4?`

Socket Mode means no public URL is needed. Microsoft Teams would follow the same pattern with the Bot Framework,
and isn't built yet.
