import { createApp } from "./app";
import { readEnv } from "./env";

const env = readEnv();
if (!env.anthropicApiKey) console.warn("[pace] ANTHROPIC_API_KEY unset: serving canned coach lines only");
Bun.serve({ port: env.port, fetch: createApp({ env }).fetch, idleTimeout: 30 });
console.log(`[pace] listening on :${env.port}`);
