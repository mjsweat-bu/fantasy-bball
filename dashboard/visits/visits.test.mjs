// node --test dashboard/visits/visits.test.mjs   (offline: SQLite in memory stands in for Cloudflare D1)
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { beforeEach, test } from "node:test";
import { localDb } from "./local.mjs";
import { easternDay, handle, MAX_ROWS_PER_DAY } from "./worker.mjs";
import { applyCountLink, coin, createCounter, TEST } from "../web/src/visits.ts";

const SITE = "https://site.example";
const ID = "3f0c2b1a-9d4e-4c7a-8b21-5e6f7a8b9c0d";
const ID2 = "aaaaaaaa-9d4e-4c7a-8b21-5e6f7a8b9c0d";
const NOON = new Date("2026-12-28T17:00:00Z");
let db;
beforeEach(() => { db = localDb(); });
const rows = () => db.sqlite.prepare("SELECT * FROM visits ORDER BY day, visitor, tab").all().map((r) => ({ ...r }));
const post = (body, { origin = SITE, now = NOON, method = "POST", path = "/visit" } = {}) =>
  handle(new Request(`https://w.example${path}`, {
    method, headers: origin ? { Origin: origin } : {},
    body: method === "POST" ? (typeof body === "string" ? body : JSON.stringify(body)) : undefined,
  }), { DB: db.DB, ALLOWED_ORIGIN: SITE }, now);
const visit = (over = {}) => ({ id: ID, tab: "start", version: "none", ...over });

test("worker: one row per browser, tab and day, holding nothing else", async () => {
  const r = await post(visit());
  assert.equal(r.status, 204);
  assert.equal(r.headers.get("Access-Control-Allow-Origin"), SITE);
  await post(visit());
  await post(visit({ tab: "breakouts" }));
  assert.deepEqual(rows(), [
    { day: "2026-12-28", visitor: ID, tab: "breakouts", version: "none" },
    { day: "2026-12-28", visitor: ID, tab: "start", version: "none" },
  ]);
});

test("worker: days are Eastern time, winter and summer", () => {
  assert.equal(easternDay(new Date("2026-12-29T04:59:00Z")), "2026-12-28");
  assert.equal(easternDay(new Date("2026-12-29T05:00:00Z")), "2026-12-29");
  assert.equal(easternDay(new Date("2027-07-02T03:59:00Z")), "2027-07-01");
});

test("worker: turns away other sites, other paths, other methods and malformed bodies", async () => {
  assert.equal((await post(visit(), { origin: "https://evil.example" })).status, 403);
  assert.equal((await post(visit(), { origin: null })).status, 403);
  assert.equal((await post(visit(), { path: "/" })).status, 404);
  assert.equal((await post(null, { method: "GET" })).status, 405);
  for (const bad of ["", "null", "[]", "{", visit({ id: "Jared" }), visit({ tab: "x'); DROP TABLE visits;--" }), visit({ tab: 5 }),
    visit({ version: undefined }), visit({ pad: "x".repeat(400) })]) {
    assert.equal((await post(bad)).status, 400, JSON.stringify(bad));
  }
  assert.deepEqual(rows(), []);
});

test("worker: a full day takes no more rows; the next day does", async () => {
  const add = db.sqlite.prepare("INSERT INTO visits (day, visitor, tab) VALUES ('2026-12-28', ?, 'start')");
  for (let i = 0; i < MAX_ROWS_PER_DAY; i++) add.run(`junk${i}`);
  await post(visit());
  assert.equal(rows().length, MAX_ROWS_PER_DAY);
  await post(visit(), { now: new Date("2026-12-29T17:00:00Z") });
  assert.equal(rows().length, MAX_ROWS_PER_DAY + 1);
});

test("report: visit days and the Roster share, by Monday-to-Sunday week", async () => {
  await post(visit());                                                       // Mon: opens two tabs, still one visit day
  await post(visit({ tab: "roster" }));
  await post(visit({ id: ID2 }));
  await post(visit(), { now: new Date("2027-01-03T17:00:00Z") });            // Sunday: same week
  await post(visit(), { now: new Date("2027-01-04T17:00:00Z") });            // Monday: the next one
  const report = db.sqlite.prepare(readFileSync(new URL("./report.sql", import.meta.url), "utf8")).all().map((r) => ({ ...r }));
  assert.deepEqual(report, [
    { week_of: "2026-12-28", browsers: 2, visit_days: 3, roster_days: 1, roster_pct: 33.3 },
    { week_of: "2027-01-04", browsers: 1, visit_days: 1, roster_days: 0, roster_pct: 0 },
  ]);
});

// ---------- the page's side (web/src/visits.ts) ----------

function page({ url = "https://w.example", blocked = false, ok = true } = {}) {      // p.full: reads work, saving fails
  const saved = new Map();
  const guard = () => { if (blocked) throw new Error("storage blocked"); };
  const p = { sent: [], saved, ok, now: NOON };
  p.counter = createCounter({
    url,
    storage: () => ({
      getItem: (k) => { guard(); return saved.get(k) ?? null; },
      setItem: (k, v) => { guard(); if (p.full) throw new Error("storage full"); saved.set(k, v); },
      removeItem: (k) => { guard(); saved.delete(k); },
    }),
    send: async (to, body) => { p.sent.push({ to, ...JSON.parse(body) }); return p.ok; },
    now: () => p.now,
  });
  return p;
}

test("page: sends each tab once a day under one saved id, in a form the worker accepts", async () => {
  const p = page();
  for (const t of ["start", "breakouts", "start"]) await p.counter.log(t);
  assert.deepEqual(p.sent.map((s) => s.tab), ["start", "breakouts"]);
  assert.equal(p.sent[0].to, "https://w.example/visit");
  assert.equal(new Set(p.sent.map((s) => s.id)).size, 1);
  assert.equal(p.saved.get("fbb.visitor"), p.sent[0].id);
  const { to, ...body } = p.sent[0];
  assert.equal((await post(body)).status, 204);
  p.now = new Date("2026-12-29T17:00:00Z");          // a phone tab left open overnight is a new visit day
  await p.counter.log("start");
  assert.equal(p.sent.length, 3);
});

test("page: a failed send is tried again the next time the tab opens", async () => {
  const p = page({ ok: false });
  await p.counter.log("start");
  p.ok = true;
  await p.counter.log("start");
  await p.counter.log("start");
  assert.equal(p.sent.length, 2);
});

test("page: opting out sends nothing and forgets the id; opting back in starts a new one", async () => {
  const p = page();
  await p.counter.log("start");
  p.counter.setOff(true);
  assert.equal(p.counter.isOff(), true);
  assert.equal(p.saved.has("fbb.visitor"), false);
  await p.counter.log("league");
  assert.equal(p.sent.length, 1);
  p.counter.setOff(false);
  await p.counter.log("league");
  assert.equal(p.sent.length, 2);
  assert.notEqual(p.sent[0].id, p.sent[1].id);
});

test("page: an opt-out that can't be saved still forgets the old id and sends nothing", async () => {
  const p = page();
  await p.counter.log("start");
  p.full = true;
  p.counter.setOff(true);
  assert.equal(p.counter.isOff(), false);
  assert.equal(p.saved.has("fbb.visitor"), false);
  await p.counter.log("league");           // no new id can be saved either, so nothing is sent
  assert.equal(p.sent.length, 1);
});

test("page: ?count=off and ?count=on switch counting, and leave the address so it can't be shared by accident", () => {
  const p = page();
  assert.equal(applyCountLink("https://s.example/f/?team=4&count=off&view=trade", p.counter), "https://s.example/f/?team=4&view=trade");
  assert.equal(p.counter.isOff(), true);
  assert.equal(applyCountLink("https://s.example/f/?team=4&count=x", p.counter), "https://s.example/f/?team=4&count=x");
  assert.equal(p.counter.isOff(), true);
  assert.equal(applyCountLink("https://s.example/f/?count=on", p.counter), "https://s.example/f/");
  assert.equal(p.counter.isOff(), false);
});

const at = (day) => new Date(`${day}T17:00:00Z`);

test("versions: the usual page outside the test dates, one steady version a day inside them", async () => {
  const p = page();
  for (const [day, during] of [["2027-01-04", false], [TEST.start, true], [TEST.end, true], ["2027-02-15", false]]) {
    p.now = at(day);
    assert.equal(p.counter.version() !== "none", during, day);
    assert.equal(p.counter.version(), p.counter.version());
  }
  p.now = at("2027-01-10");
  await p.counter.log("start");
  const { to, ...body } = p.sent[0];
  assert.equal(body.version, p.counter.version());         // what is logged is what is shown
  assert.equal((await post(body)).status, 204);
  p.counter.setOff(true);
  assert.equal(p.counter.version(), "none");               // a browser that isn't counted sees the usual page
  assert.equal(p.saved.has("fbb.visitor"), false);
  const blocked = page({ blocked: true });
  blocked.now = p.now;
  assert.equal(blocked.counter.version(), "none");
});

test("versions: a fair coin, independent between browsers and between days", () => {
  const uuid = (i) => createHash("sha256").update(String(i)).digest("hex").replace(/^(.{8})(.{4}).(.{3}).(.{3})(.{12}).*/, "$1-$2-4$3-8$4-$5");
  const days = Array.from({ length: 42 }, (_, i) => new Date(Date.UTC(2027, 0, 4 + i)).toISOString().slice(0, 10));
  const grid = Array.from({ length: 500 }, (_, i) => days.map((d) => (coin(uuid(i), d) === "B" ? 1 : 0)));
  const share = (f) => { let n = 0, k = 0; grid.forEach((row, i) => row.forEach((v, j) => { const x = f(v, i, j); if (x != null) { n++; k += x; } })); return k / n; };
  const near = (x, what) => assert.ok(Math.abs(x - 0.5) < 0.02, `${what}: ${x}`);        // 21,000 flips: 0.02 is almost 6 standard errors
  near(share((v) => v), "share of B");
  near(share((v, i, j) => (j ? Number(v === grid[i][j - 1]) : null)), "same version as the day before");
  near(share((v, i, j) => (i ? Number(v === grid[i - 1][j]) : null)), "same version as another browser that day");
  days.forEach((d, j) => assert.ok(Math.abs(grid.reduce((s, r) => s + r[j], 0) / 500 - 0.5) < 0.12, d));      // no day tilts one way
});

test("page: counts nothing when storage is blocked (every visit would look like a new person) or no address is set", async () => {
  for (const p of [page({ blocked: true }), page({ url: "" })]) {
    await p.counter.log("start");
    assert.equal(p.sent.length, 0);
  }
  assert.equal(page({ url: "" }).counter.enabled, false);
});
