# pace-backend

Bun + Hono API for the Pace talk-test running coach. Public, no auth, rate limited per client IP (60 requests / 10 min, last `X-Forwarded-For` hop). CORS open on `/api/*`.

Env: `ANTHROPIC_API_KEY` (unset = canned lines only), `COACH_TIMEOUT_MS` (default 2200), `PORT` (default 8787).

Run: `bun install && bun run start`. Test: `bun test`. Deploy: see `deploy/` (`cp deploy/.env.example deploy/.env`, then `docker compose up -d --build` in `deploy/`).

`GET /healthz` returns `{"ok":true}`.

## POST /api/coach/turn

Request:

| field | type | notes |
|---|---|---|
| runId | string | 1-100 chars |
| elapsedSec | number | 0-86400 |
| bpm | number | music beat, 20-300 |
| history | `{role: "coach"\|"runner", text}[]` | optional, max 50, last 12 used |
| answer | object or null | null on the opening turn |
| heartRate | `{bpm 25-250, source: "healthkit"\|"ble"\|"demo", trend3min?: -100..100}` | optional |

`answer`: `transcript` (string, max 2000), `durationMs`, `wordCount`, `phrases`, `longestPhraseWords`, `avgPauseMs`, `breathiness` (0-1), optional `speechMs`, `longestPhraseMs`.

Response: `{ verdict: "in_zone"|"too_fast"|"too_easy"|"unclear"|"start", say: string, bpmDelta: number, askAgainInSec: number, zoneCeilingBpm?: number }`. Header `x-coach-source` says whether the line came from the model or the canned fallback.

## POST /api/coach/summary

Request: `{ runId: string, durationSec: number, turns: { elapsedSec: number, verdict: Verdict, bpm: number, hr?: number }[] }` (max 600 turns).

Response: `{ headline: string, body: string, inZonePct: number, zoneCeilingBpm?: number }`.

## Errors

`{ "error": string }` with 400 (invalid input), 413 (body over 32 KB or text too long), 429 (rate limit).
