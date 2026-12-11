# OpenCode Integration

Connect AGIA to OpenCode via `opencode.json` for MCP inspection tools and a shell hook calling `agia hook --harness opencode`.

## 1. MCP Server Entry (`opencode.json`)

Install `agia[mcp]` and add the local `stdio` MCP server entry to `opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "agia": {
      "type": "local",
      "command": ["agia", "mcp", "--transport", "stdio"],
      "enabled": true
    }
  }
}
```

For a remote Streamable HTTP deployment behind perimeter IAM, configure `"type": "remote"` pointing to your gateway URL (for example `https://agia.internal.example.com/mcp`) and configure allowed hosts/origins via `TransportSecuritySettings` on the AGIA server.

## 2. Tool Hook Snippet

Invoke `agia hook --harness opencode` from any pre-tool or post-tool command wrapper by piping JSON to stdin:

```bash
printf '%s' '{"event":"PreToolUse","tool_name":"bash","tool_input":{"command":"ls -la"}}' \
  | agia hook --harness opencode --profile agent_tool_guard
```

AGIA returns JSON with `{"allow": true|false, "verdict": "...", "reason": "..."}` and exits with code `0` on allow/flag or `2` on block.

## 3. Verify Setup

```bash
agia checks validate
agia doctor
```
