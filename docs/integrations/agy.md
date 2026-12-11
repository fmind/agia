# Antigravity (`agy`) Integration

Wire AGIA into Antigravity (`agy`) via `.agents/hooks.json` for `PreToolUse` and `PostToolUse` enforcement, and optionally register AGIA as an MCP server.

## 1. Hooks Configuration (`.agents/hooks.json`)

Add `agia hook --harness agy` to `.agents/hooks.json`. On a `block` verdict, AGIA prints the `hookSpecificOutput` JSON payload (`permissionDecision: "deny"`) and exits with code `2`.

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "agia hook --harness agy --profile agent_tool_guard"
          }
        ]
      }
    ],
    "PostToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "agia hook --harness agy --profile egress"
          }
        ]
      }
    ]
  }
}
```

Pass `--mode shadow` while calibrating thresholds so detections are recorded without blocking tool calls.

## 2. MCP Server Registration

Install the optional MCP extra (`pip install "agia[mcp]"` or `uv tool install "agia[mcp]"`), then register the `stdio` server:

```bash
agy mcp add agia -- agia mcp --transport stdio
```

Set `GEMINI_API_KEY` (AI Studio) or `AGIA_PROVIDER=vertex` with `GOOGLE_CLOUD_PROJECT` and ADC in the environment that launches `agy`.

## 3. Verify Connectivity

```bash
agia doctor
agia doctor --live
```
