// npm test (Node 22.18+ runs the TypeScript import as it is)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { nextRefresh, nextRefreshText, REFRESHES } from "../src/refreshSchedule.ts";

const next = (built, cron) => nextRefresh(built, cron).map((t) => new Date(t).toISOString().slice(5, 16));
const MORNING = ["12-23T17:30", "12-23T20:30"];      // the 12-23 13:30 UTC slot, 4 to 7 h later
const AFTERNOON = ["12-22T22:30", "12-23T01:00"];    // 12-22 20:00, 2.5 to 5 h later
const EVENING = ["12-23T01:45", "12-23T04:15"];      // 12-22 23:15, 2.5 to 5 h later

test("the page's schedule matches the workflow's", () => {
  const yml = readFileSync(new URL("../../../.github/workflows/dashboard-site.yml", import.meta.url), "utf8");
  assert.deepEqual(REFRESHES.map((r) => r.cron), [...yml.matchAll(/^\s*- cron: "([^"]+)"/gm)].map((m) => m[1]));
});

test("after a scheduled run, the slot after its own, even one it ran past", () => {
  assert.deepEqual(next("2026-12-22T20:10:00Z", "30 13 * * *"), AFTERNOON);
  assert.deepEqual(next("2026-12-23T00:15:00Z", "0 20 * * *"), EVENING);
  assert.deepEqual(next("2026-12-23T03:26:00Z", "15 23 * * *"), MORNING);
});

test("after a merge or manual run, a slot whose run can't have landed yet is still to come", () => {
  assert.deepEqual(next("2026-12-22T22:24:00Z"), AFTERNOON);
  assert.deepEqual(next("2026-12-22T22:31:00Z", null), EVENING);
  assert.deepEqual(next("2026-12-23T03:00:00Z", null), MORNING);
  assert.deepEqual(next("2026-12-22T22:24:00Z", "0 5 * * *"), AFTERNOON);   // a schedule the page doesn't know
});

test("the text says overdue once the window has passed", () => {
  const text = (now) => nextRefreshText("2026-12-23T00:15:00Z", "0 20 * * *", Date.parse(now));
  assert.match(text("2026-12-23T04:00:00Z"), /^Next refresh expected .*:45.*:15/);
  assert.match(text("2026-12-23T04:16:00Z"), /^Next refresh overdue \(expected .*:45.*:15.*\)$/);
});
