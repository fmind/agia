# Pi (`pi.dev`) Integration

Protect Pi (`pi.dev`) agent tool executions with a lightweight TypeScript guard extension that pipes tool-call JSON into `agia hook --harness pi`.

## TypeScript Guard Extension

Save this extension under your Pi extensions directory (for example `.pi/extensions/agia-guard.ts`):

```ts
import { spawnSync } from "node:child_process";

export interface PiToolEvent {
  event: "PreToolUse" | "PostToolUse";
  toolName: string;
  args?: Record<string, unknown>;
  output?: unknown;
}

export interface AgiaHookDecision {
  allow: boolean;
  verdict: "allow" | "flag" | "block";
  detected_verdict: "allow" | "flag" | "block";
  shadow: boolean;
  reason: string;
}

export function evaluateWithAgia(
  event: PiToolEvent,
  profile: string = "agent_tool_guard",
): AgiaHookDecision {
  const proc = spawnSync(
    "agia",
    ["hook", "--harness", "pi", "--profile", profile],
    {
      input: JSON.stringify(event),
      encoding: "utf-8",
      timeout: 30_000,
    },
  );

  if (proc.error) {
    return {
      allow: false,
      verdict: "block",
      detected_verdict: "block",
      shadow: false,
      reason: `AGIA hook failed closed: ${proc.error.message}`,
    };
  }

  try {
    return JSON.parse(proc.stdout) as AgiaHookDecision;
  } catch {
    return {
      allow: false,
      verdict: "block",
      detected_verdict: "block",
      shadow: false,
      reason: `AGIA hook returned invalid JSON (exit ${proc.status ?? -1})`,
    };
  }
}

export default function registerAgiaGuard(pi: {
  on: (
    hook: string,
    handler: (ctx: { toolName: string; args: Record<string, unknown> }) => unknown,
  ) => void;
}) {
  pi.on("tool_call", (ctx) => {
    const decision = evaluateWithAgia({
      event: "PreToolUse",
      toolName: ctx.toolName,
      args: ctx.args,
    });
    if (!decision.allow) {
      return { block: true, reason: decision.reason };
    }
    return undefined;
  });
}
```

## Notes

- Exit code `0` means `allow` or `flag`; exit code `2` means `block`.
- The extension fails closed if `agia` cannot be spawned or returns malformed output.
- Pass `--mode shadow` in the argument list for non-blocking observation.
