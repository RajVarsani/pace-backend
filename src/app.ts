import { Hono } from "hono";
import { cors } from "hono/cors";
import { anthropicCoach, coachRoutes, type CoachDeps } from "./coach";
import type { Env } from "./env";

export type AppDeps = { env: Env; coach?: Partial<CoachDeps> };

export function createApp(deps: AppDeps) {
  const app = new Hono();
  app.get("/healthz", (c) => c.json({ ok: true }));
  app.use("/api/*", cors({ origin: "*", allowMethods: ["GET", "POST", "OPTIONS"], allowHeaders: ["Content-Type"], maxAge: 86400 }));
  const llm = deps.coach && "llm" in deps.coach ? (deps.coach.llm ?? null) : deps.env.anthropicApiKey ? anthropicCoach(deps.env.anthropicApiKey) : null;
  app.route("/api/coach", coachRoutes({ llm, limiter: deps.coach?.limiter, zones: deps.coach?.zones, timeoutMs: deps.coach?.timeoutMs ?? deps.env.coachTimeoutMs }));
  return app;
}
