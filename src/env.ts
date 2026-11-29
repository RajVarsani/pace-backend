export type Env = { port: number; anthropicApiKey: string; coachTimeoutMs: number };

export function readEnv(src: Record<string, string | undefined> = process.env): Env {
  return {
    port: Number(src.PORT) > 0 ? Number(src.PORT) : 8787,
    anthropicApiKey: src.ANTHROPIC_API_KEY ?? "",
    coachTimeoutMs: Number(src.COACH_TIMEOUT_MS) > 0 ? Number(src.COACH_TIMEOUT_MS) : 2200,
  };
}
