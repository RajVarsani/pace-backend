// Pace coach: talk-test scoring, verdict blending, model fallback/timeout, public access, limits. Fake model, no network.

import { describe, expect, test } from "bun:test";
import type Anthropic from "@anthropic-ai/sdk";
import { createApp } from "../src/app";
import { CANNED, COACH_MODEL, RateLimiter, ZoneTracker, applyHeartRate, blendVerdict, talkScore, talkTest, timingTest, zoneCeiling, type Answer, type CoachLLM } from "../src/coach";
import { readEnv } from "../src/env";

const fluent: Answer = {
  transcript: "Honestly I'm going to my mate's barbecue on Saturday and then probably a long lazy brunch on Sunday",
  durationMs: 6000,
  wordCount: 19,
  phrases: 2,
  longestPhraseWords: 11,
  avgPauseMs: 400,
  breathiness: 0.1,
};
const breathless: Answer = { transcript: "yeah... good... fine", durationMs: 3000, wordCount: 3, phrases: 3, longestPhraseWords: 1, avgPauseMs: 900, breathiness: 0.8 };

const reply = (obj: unknown, stop: Anthropic.Message["stop_reason"] = "end_turn"): Anthropic.Message =>
  ({
    id: "msg_1",
    type: "message",
    role: "assistant",
    model: COACH_MODEL,
    content: [{ type: "text", text: typeof obj === "string" ? obj : JSON.stringify(obj), citations: null }],
    stop_reason: stop,
    stop_details: null,
    stop_sequence: null,
    usage: { input_tokens: 1, output_tokens: 1 },
  }) as unknown as Anthropic.Message;

function fake(out: unknown | ((p: Anthropic.MessageCreateParamsNonStreaming) => Promise<Anthropic.Message>)) {
  const calls: Anthropic.MessageCreateParamsNonStreaming[] = [];
  const llm: CoachLLM = async (params) => {
    calls.push(params);
    return typeof out === "function" ? (out as (p: typeof params) => Promise<Anthropic.Message>)(params) : reply(out);
  };
  return { llm, calls };
}

const build = (llm: CoachLLM | null, opts: { limiter?: RateLimiter; timeoutMs?: number; zones?: ZoneTracker } = {}) =>
  createApp({ env: readEnv({ ANTHROPIC_API_KEY: "" }), coach: { llm, ...opts } });

const post = (app: ReturnType<typeof build>, path: string, body: unknown, headers: Record<string, string> = {}) =>
  app.request(`/api/coach/${path}`, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: typeof body === "string" ? body : JSON.stringify(body) });

const turnBody = (answer: Answer | null, extra: Record<string, unknown> = {}) => ({ runId: "r1", elapsedSec: 120, bpm: 160, history: [{ role: "coach", text: "What are you up to this weekend?" }], answer, ...extra });

describe("talk test", () => {
  test("scores per the contract", () => {
    expect(talkScore(fluent)).toBeCloseTo(0.87);
    expect(talkTest(fluent).verdict).toBe("in_zone");
    expect(talkTest(breathless)).toEqual({ verdict: "too_fast", score: 0, hard: false });
    expect(talkTest({ ...breathless, wordCount: 2 }).hard).toBe(true);
    // 8+ word phrase but slow pauses and some breath: 0.45 + 0.25 - 0.15 = 0.55 -> unclear
    expect(talkTest({ ...fluent, avgPauseMs: 900, breathiness: 0.5 }).verdict).toBe("unclear");
  });

  test("too_easy needs long fast answers over several turns", () => {
    const long: Answer = { ...fluent, wordCount: 60, durationMs: 15_000, phrases: 4, longestPhraseWords: 20, breathiness: 0 };
    const chatty = Array.from({ length: 2 }, () => ({ role: "runner" as const, text: "word ".repeat(35) }));
    expect(talkTest(long).verdict).toBe("in_zone");
    expect(talkTest(long, chatty).verdict).toBe("too_easy");
  });

  test("blend: model breaks ties, can't overrule a hard read, rarely flips a clear one", () => {
    const at = (score: number) => ({ verdict: score >= 0.6 ? ("in_zone" as const) : score >= 0.35 ? ("unclear" as const) : ("too_fast" as const), score, hard: false });
    expect(blendVerdict(at(0.55), "in_zone")).toBe("in_zone"); // 0.385 + 0.24
    expect(blendVerdict(at(0.4), "too_fast")).toBe("too_fast"); // 0.28 + 0.045
    expect(blendVerdict(at(0.5), null)).toBe("unclear");
    expect(blendVerdict(at(0.87), "too_fast")).toBe("in_zone"); // 0.609 + 0.045
    expect(blendVerdict({ verdict: "too_fast", score: 0, hard: true }, "in_zone")).toBe("too_fast");
  });
});

const relaxedTiming: Answer = { transcript: "", durationMs: 7000, wordCount: 0, phrases: 2, longestPhraseWords: 0, avgPauseMs: 450, breathiness: 0.2, speechMs: 6200, longestPhraseMs: 4100 };
const puffedTiming: Answer = { transcript: "", durationMs: 3500, wordCount: 0, phrases: 4, longestPhraseWords: 0, avgPauseMs: 800, breathiness: 0.5, speechMs: 2400, longestPhraseMs: 900 };

describe("timing-only talk test (no transcript)", () => {
  test("long phrases with short pauses -> in_zone; short choppy or breathy -> too_fast; silence -> unclear", () => {
    expect(talkTest(relaxedTiming).verdict).toBe("in_zone");
    expect(talkTest(puffedTiming).verdict).toBe("too_fast");
    expect(talkTest({ ...relaxedTiming, breathiness: 0.7 }).verdict).toBe("too_fast");
    expect(talkTest({ ...relaxedTiming, speechMs: 0, longestPhraseMs: 0 }).verdict).toBe("unclear");
    // 2s longest phrase, slow pauses: middling
    expect(timingTest({ ...relaxedTiming, longestPhraseMs: 2000, speechMs: 3000, avgPauseMs: 900 }).verdict).toBe("too_fast");
    expect(timingTest({ ...relaxedTiming, longestPhraseMs: 3500, speechMs: 7000, phrases: 4, avgPauseMs: 900, breathiness: 0.3 }).verdict).toBe("unclear");
    expect(talkTest(relaxedTiming).hard).toBe(true);
  });
});

describe("POST /api/coach/turn", () => {
  test("is public, uses haiku with structured output, and returns the contract shape on the first turn", async () => {
    const f = fake({ verdict: "in_zone", say: "Morning! Easy does it. What's the best thing you've eaten this week?", bpmDelta: 0, askAgainInSec: 30 });
    const res = await post(build(f.llm), "turn", turnBody(null, { history: [] }));
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ verdict: "start", say: "Morning! Easy does it. What's the best thing you've eaten this week?", bpmDelta: 0, askAgainInSec: 30 });
    const p = f.calls[0]!;
    expect(p.model).toBe("claude-haiku-5-5");
    expect(p.max_tokens).toBeLessThanOrEqual(300);
    expect(p.output_config?.format?.type).toBe("json_schema");
    expect(JSON.stringify(p.messages)).toContain("first turn");
  });

  test("fluent answer -> in_zone with the model's line", async () => {
    const f = fake({ verdict: "in_zone", say: "Barbecue and brunch, living the dream. What's on the grill?", bpmDelta: 1, askAgainInSec: 50 });
    const res = await post(build(f.llm), "turn", turnBody(fluent));
    expect(res.headers.get("x-coach-source")).toBe("model");
    expect(await res.json()).toEqual({ verdict: "in_zone", say: "Barbecue and brunch, living the dream. What's on the grill?", bpmDelta: 1, askAgainInSec: 50 });
    expect(JSON.stringify(f.calls[0]!.messages)).toContain("Talk-test reading: in_zone");
  });

  test("breathless answer -> too_fast with a negative bpmDelta even if the model says in_zone", async () => {
    const f = fake({ verdict: "in_zone", say: "Great chat!", bpmDelta: 4, askAgainInSec: 60 });
    const res = await post(build(f.llm), "turn", turnBody(breathless));
    const body: any = await res.json();
    expect(body.verdict).toBe("too_fast");
    expect(body.bpmDelta).toBeLessThan(0);
    expect(CANNED.too_fast).toContain(body.say);
    expect(body.askAgainInSec).toBeGreaterThanOrEqual(25);
    expect(body.askAgainInSec).toBeLessThanOrEqual(60);
  });

  test("model values out of range are clamped to the verdict's band", async () => {
    const f = fake({ verdict: "too_fast", say: "Ease off a touch. Tell me the whole story of your best holiday.", bpmDelta: -40, askAgainInSec: 5 });
    const body: any = await (await post(build(f.llm), "turn", turnBody(breathless))).json();
    expect(body).toMatchObject({ verdict: "too_fast", say: "Ease off a touch. Tell me the whole story of your best holiday." });
    expect(body.bpmDelta).toBeGreaterThanOrEqual(-10);
    expect(body.bpmDelta).toBeLessThanOrEqual(-3);
    expect(body.askAgainInSec).toBeGreaterThanOrEqual(25);
  });

  test("model error, bad JSON, refusal or no key -> canned line for the deterministic verdict", async () => {
    const cases: (CoachLLM | null)[] = [
      fake(async () => {
        throw new Error("boom");
      }).llm,
      fake("not json").llm,
      fake(async () => reply({ verdict: "in_zone", say: "x", bpmDelta: 0, askAgainInSec: 40 }, "refusal")).llm,
      null,
    ];
    for (const llm of cases) {
      const res = await post(build(llm), "turn", turnBody(fluent));
      expect(res.status).toBe(200);
      expect(res.headers.get("x-coach-source")).toBe("canned");
      const body: any = await res.json();
      expect(body.verdict).toBe("in_zone");
      expect(CANNED.in_zone).toContain(body.say);
    }
  });

  test("slow model times out to a canned line", async () => {
    const f = fake((() => new Promise(() => {})) as never);
    const t0 = Date.now();
    const res = await post(build(f.llm, { timeoutMs: 50 }), "turn", turnBody(breathless));
    expect(Date.now() - t0).toBeLessThan(1000);
    const body: any = await res.json();
    expect(body.verdict).toBe("too_fast");
    expect(CANNED.too_fast).toContain(body.say);
  });

  test("no transcript: timing verdict, prompt says not to guess, model can't overrule", async () => {
    const f = fake({ verdict: "in_zone", say: "Lovely long answer, you sound relaxed. What's your favourite pudding?", bpmDelta: 0, askAgainInSec: 45 });
    const app = build(f.llm);
    const ok: any = await (await post(app, "turn", turnBody(relaxedTiming, { history: [{ role: "coach", text: "Weekend plans?" }, { role: "runner", text: "" }] }))).json();
    expect(ok).toEqual({ verdict: "in_zone", say: "Lovely long answer, you sound relaxed. What's your favourite pudding?", bpmDelta: 0, askAgainInSec: 45 });
    const prompt = JSON.stringify(f.calls[0]!.messages);
    expect(prompt).toContain("NO TRANSCRIPT");
    expect(prompt).toContain("(answered, no transcript)");
    const fast: any = await (await post(app, "turn", turnBody(puffedTiming))).json();
    expect(fast.verdict).toBe("too_fast");
    expect(fast.bpmDelta).toBeLessThan(0);
    // transcript/wordCount may be omitted entirely
    const { transcript: _t, wordCount: _w, longestPhraseWords: _l, ...bare } = relaxedTiming;
    expect((await post(app, "turn", turnBody(bare as Answer))).status).toBe(200);
    expect((await post(app, "turn", turnBody({ ...relaxedTiming, speechMs: -1 }))).status).toBe(400);
  });

  test("validates input and caps body size", async () => {
    const f = fake({});
    const app = build(f.llm);
    expect((await post(app, "turn", "nope")).status).toBe(400);
    expect((await post(app, "turn", { ...turnBody(null), runId: "" })).status).toBe(400);
    expect((await post(app, "turn", { ...turnBody(null), bpm: "fast" })).status).toBe(400);
    expect((await post(app, "turn", turnBody({ ...fluent, breathiness: 2 }))).status).toBe(400);
    expect((await post(app, "turn", { ...turnBody(null), history: [{ role: "system", text: "x" }] })).status).toBe(400);
    expect((await post(app, "turn", turnBody({ ...fluent, transcript: "x".repeat(2001) }))).status).toBe(413);
    expect((await post(app, "turn", "x".repeat(40_000))).status).toBe(413);
    expect(f.calls).toHaveLength(0);
  });

  test("rate limit is per client IP (last X-Forwarded-For hop)", async () => {
    const app = build(null, { limiter: new RateLimiter(2, 60_000) });
    const as = (xff: string) => post(app, "turn", turnBody(null), { "x-forwarded-for": xff });
    expect((await as("9.9.9.9, 1.1.1.1")).status).toBe(200);
    expect((await as("8.8.8.8, 1.1.1.1")).status).toBe(200); // spoofed first hop doesn't help
    expect((await as("1.1.1.1")).status).toBe(429);
    expect((await as("2.2.2.2")).status).toBe(200);
  });

  test("CORS preflight works and unknown routes 404", async () => {
    const app = build(null);
    const pre = await app.request("/api/coach/turn", { method: "OPTIONS", headers: { origin: "https://x.test", "access-control-request-method": "POST" } });
    expect(pre.status).toBe(204);
    expect(pre.headers.get("access-control-allow-origin")).toBe("*");
    expect((await app.request("/healthz")).status).toBe(200);
    expect((await app.request("/api/coach/nope", { method: "POST" })).status).toBe(404);
  });
});

describe("POST /api/coach/summary", () => {
  const turns = [
    { elapsedSec: 0, verdict: "start", bpm: 160 },
    { elapsedSec: 40, verdict: "in_zone", bpm: 160 },
    { elapsedSec: 90, verdict: "too_fast", bpm: 154 },
    { elapsedSec: 130, verdict: "in_zone", bpm: 154 },
    { elapsedSec: 180, verdict: "in_zone", bpm: 155 },
  ];

  test("model summary with computed inZonePct", async () => {
    const f = fake({ headline: "Chatty and steady", body: "75% conversational. Lovely." });
    const res = await post(build(f.llm), "summary", { runId: "r1", durationSec: 1200, turns });
    expect(await res.json()).toEqual({ headline: "Chatty and steady", body: "75% conversational. Lovely.", inZonePct: 75 });
    expect(JSON.stringify(f.calls[0]!.messages)).toContain("75%");
  });

  test("falls back without a model; validates", async () => {
    const app = build(null);
    const body: any = await (await post(app, "summary", { runId: "r1", durationSec: 1200, turns })).json();
    expect(body.inZonePct).toBe(75);
    expect(body.headline.length).toBeGreaterThan(0);
    expect(body.body).toContain("20 minutes");
    expect((await post(app, "summary", { runId: "r1", durationSec: 60, turns: [] })).status).toBe(200);
    expect((await post(app, "summary", { runId: "r1", durationSec: 60, turns: [{ elapsedSec: 1, verdict: "sprint", bpm: 1 }] })).status).toBe(400);
  });
});

describe("heart rate", () => {
  test("zone ceiling: HR at the first clipped answer after warm-up, then fixed", () => {
    expect(zoneCeiling([{ elapsedSec: 30, verdict: "too_fast", hr: 120 }])).toBeUndefined(); // warm-up ignored
    expect(zoneCeiling([{ elapsedSec: 100, verdict: "in_zone", hr: 140 }])).toBeUndefined(); // no clip yet
    expect(zoneCeiling([{ elapsedSec: 100, verdict: "unclear", hr: 150, silent: true }])).toBeUndefined(); // heard nothing isn't clipping
    expect(
      zoneCeiling([
        { elapsedSec: 100, verdict: "in_zone", hr: 140 },
        { elapsedSec: 200, verdict: "too_fast", hr: 152.4 },
        { elapsedSec: 300, verdict: "too_fast", hr: 158 },
        { elapsedSec: 400, verdict: "in_zone", hr: 155 },
        { elapsedSec: 500, verdict: "in_zone", hr: 150 },
      ]),
    ).toBe(152);
  });

  test("HR only nudges borderline answers; clear talk-test verdicts stand", () => {
    const unclear = { verdict: "unclear" as const, score: 0.5, hard: false };
    const inZone = { verdict: "in_zone" as const, score: 0.9, hard: false };
    const fast = { verdict: "too_fast" as const, score: 0.1, hard: false };
    const hr = (bpm: number, trend3min?: number) => ({ bpm, source: "ble" as const, trend3min });
    expect(applyHeartRate(unclear, hr(160), 150).t.verdict).toBe("too_fast");
    expect(applyHeartRate(unclear, hr(140), 150).t.verdict).toBe("in_zone");
    expect(applyHeartRate(unclear, hr(149), 150).t.verdict).toBe("unclear");
    expect(applyHeartRate(unclear, hr(160), undefined).t.verdict).toBe("unclear"); // no ceiling yet
    expect(applyHeartRate(inZone, hr(165), 150)).toEqual({ t: inZone, read: { drift: true, ceiling: 150 } });
    expect(applyHeartRate(inZone, hr(149, 6), 150).read.drift).toBe(true); // rising fast near the ceiling
    expect(applyHeartRate(fast, hr(120), 150).t.verdict).toBe("too_fast");
    expect(applyHeartRate({ ...unclear, silent: true }, hr(170), 150).t.verdict).toBe("unclear");
  });

  test("turns build a per-run ceiling, drift eases the beat, demo HR is never called measured", async () => {
    const f = fake((async (p: Anthropic.MessageCreateParamsNonStreaming) => {
      const text = JSON.stringify(p.messages);
      const verdict = text.includes("reading: too_fast") || text.includes("timing: too_fast") ? "too_fast" : "in_zone";
      return reply({ verdict, say: verdict === "too_fast" ? "Ease off. Tell me the whole story of your best holiday." : "Lovely. What's for dinner?", bpmDelta: verdict === "too_fast" ? -6 : 1, askAgainInSec: 40 });
    }) as never);
    const app = build(f.llm);
    const hr = (bpm: number, source = "demo") => ({ bpm, source, trend3min: 4 });

    const first: any = await (await post(app, "turn", turnBody(fluent, { runId: "hr1", elapsedSec: 120, heartRate: hr(140) }))).json();
    expect(first.verdict).toBe("in_zone");
    expect(first.zoneCeilingBpm).toBeUndefined();
    expect(JSON.stringify(f.calls[0]!.messages)).toContain("DEMO readout");

    const clip: any = await (await post(app, "turn", turnBody(breathless, { runId: "hr1", elapsedSec: 240, heartRate: hr(152) }))).json();
    expect(clip.verdict).toBe("too_fast");
    expect(clip.zoneCeilingBpm).toBe(152);

    const drift: any = await (await post(app, "turn", turnBody(fluent, { runId: "hr1", elapsedSec: 360, heartRate: hr(158) }))).json();
    expect(drift.verdict).toBe("in_zone"); // talk test still leads
    expect(drift.bpmDelta).toBe(-2);
    expect(drift.zoneCeilingBpm).toBe(152); // ceiling stays at the first clip
    expect(JSON.stringify(f.calls[2]!.messages)).toContain("crept above");

    // other runs are independent; without heartRate the response has no zoneCeilingBpm
    const other: any = await (await post(app, "turn", turnBody(fluent, { runId: "hr2" }))).json();
    expect("zoneCeilingBpm" in other).toBe(false);
    expect(JSON.stringify(f.calls[3]!.messages)).not.toContain("Heart rate");
  });

  test("canned drift line for demo HR says 'readout'", async () => {
    const zones = new ZoneTracker();
    zones.observe("d1", { elapsedSec: 200, verdict: "too_fast", hr: 150 }, "demo");
    const app = build(null, { zones });
    const body: any = await (await post(app, "turn", turnBody(fluent, { runId: "d1", elapsedSec: 400, heartRate: { bpm: 160, source: "demo" } }))).json();
    expect(body.verdict).toBe("in_zone");
    expect(body.say).toMatch(/readout|number on screen/);
    expect(body.bpmDelta).toBe(-2);
    const measured: any = await (await post(app, "turn", turnBody(fluent, { runId: "d1", elapsedSec: 460, heartRate: { bpm: 162, source: "ble" } }))).json();
    expect(measured.say).not.toMatch(/readout|on screen/);
  });

  test("validates heartRate", async () => {
    const app = build(null);
    expect((await post(app, "turn", turnBody(fluent, { heartRate: { bpm: 140, source: "garmin" } }))).status).toBe(400);
    expect((await post(app, "turn", turnBody(fluent, { heartRate: { bpm: 400, source: "ble" } }))).status).toBe(400);
    expect((await post(app, "turn", turnBody(fluent, { heartRate: "fast" }))).status).toBe(400);
    expect((await post(app, "turn", turnBody(fluent, { heartRate: null }))).status).toBe(200);
  });

  test("summary: ceiling from turns' hr, falls back to the run's tracked ceiling", async () => {
    const turns = [
      { elapsedSec: 0, verdict: "start", bpm: 160, hr: 110 },
      { elapsedSec: 120, verdict: "in_zone", bpm: 160, hr: 138 },
      { elapsedSec: 240, verdict: "too_fast", bpm: 154, hr: 151 },
      { elapsedSec: 360, verdict: "in_zone", bpm: 154, hr: 147 },
    ];
    const f = fake({ headline: "Nice one", body: "Easy does it." });
    const res: any = await (await post(build(f.llm), "summary", { runId: "s1", durationSec: 600, turns })).json();
    expect(res).toEqual({ headline: "Nice one", body: "Easy does it.", inZonePct: 67, zoneCeilingBpm: 151 });
    expect(JSON.stringify(f.calls[0]!.messages)).toContain("151 bpm");

    const canned: any = await (await post(build(null), "summary", { runId: "s1", durationSec: 600, turns })).json();
    expect(canned.zoneCeilingBpm).toBe(151);
    expect(canned.body).toContain("readout"); // unknown source: not presented as measured

    const zones = new ZoneTracker();
    zones.observe("s2", { elapsedSec: 300, verdict: "unclear", hr: 149 }, "healthkit");
    const tracked: any = await (await post(build(null, { zones }), "summary", { runId: "s2", durationSec: 600, turns: [{ elapsedSec: 300, verdict: "unclear", bpm: 158 }] })).json();
    expect(tracked.zoneCeilingBpm).toBe(149);
    expect(tracked.body).toContain("149 bpm");
    expect(tracked.body).not.toContain("readout");

    const none: any = await (await post(build(null), "summary", { runId: "s3", durationSec: 600, turns: [{ elapsedSec: 300, verdict: "in_zone", bpm: 158 }] })).json();
    expect("zoneCeilingBpm" in none).toBe(false);
    expect((await post(build(null), "summary", { runId: "s3", durationSec: 600, turns: [{ elapsedSec: 1, verdict: "in_zone", bpm: 150, hr: 999 }] })).status).toBe(400);
  });
});
