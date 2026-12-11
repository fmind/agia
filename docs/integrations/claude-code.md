# Claude Code Integration

Guard Claude Code tool calls and tool outputs using `.claude/settings.json` hooks and optional `claude mcp add` registration.

## 1. Hooks Configuration (`.claude/settings.json`)

Configure `PreToolUse` and `PostToolUse` hooks calling `agia hook --harness claude`. Blocked actions return `permissionDecision: "deny"` in `hookSpecificOutput` and exit with code `2`.

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "*",
        "hooks": [
          {
            "type": "command",
            "command": "agia hook --harness claude --profile agent_tool_guard"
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
            "command": "agia hook --harness claude --profile egress"
          }
        ]
      }
    ]
  }
}
```

To audit without blocking during rollout, append `--mode shadow` to each hook command.

## 2. MCP Server Registration

Install `agia[mcp]` and add the `stdio` server to Claude Code:

```bash
claude mcp add agia -- agia mcp --transport stdio
```

Ensure `GEMINI_API_KEY` (AI Studio) or Vertex AI ADC credentials are available in your shell environment.

## 3. Verify Offline & Live

```bash
agia checks validate
agia doctor --live
```
