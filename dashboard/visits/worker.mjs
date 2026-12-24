// Visit counter for the static dashboard: a Cloudflare Worker (free plan) that adds rows to a D1 (SQLite) table.
// In:  POST /visit from the site, body {"id": <random browser id>, "tab": "breakouts", "version": "none"}.
// Out: one row in `visits` per browser, tab and Eastern-time day (schema.sql); a repeat changes nothing.
// It only writes: nothing here can read the counts back (see README.md for the report). No IP address,
// name or fantasy team is stored.

const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
const TAB = /^[a-z]{2,12}$/;            // any tab name, so a new tab is counted without redeploying this
const VERSION = /^[A-Za-z]{1,8}$/;      // which version of the page an A/B test showed; "none" outside a test
const MAX_BODY = 300;
// The address is public, so anyone could post junk. This caps a day's rows; a 12-team league can't get near it.
export const MAX_ROWS_PER_DAY = 1000;

/** The date in Eastern time, YYYY-MM-DD: a 10 PM visit belongs to that evening, not to the next UTC day. */
export const easternDay = (now) =>
  new Intl.DateTimeFormat("en-CA", { timeZone: "America/New_York", year: "numeric", month: "2-digit", day: "2-digit" }).format(now);

function parse(text) {
  if (text.length > MAX_BODY) return null;
  let v;
  try {
    v = JSON.parse(text);
  } catch {
    return null;
  }
  const ok = (x, re) => typeof x === "string" && re.test(x);
  return v && ok(v.id, ID) && ok(v.tab, TAB) && ok(v.version, VERSION) ? v : null;
}

export async function handle(request, env, now = new Date()) {
  if (new URL(request.url).pathname !== "/visit") return new Response(null, { status: 404 });
  const origin = request.headers.get("Origin");
  if (origin !== env.ALLOWED_ORIGIN) return new Response(null, { status: 403 });
  const reply = (status) => new Response(null, { status, headers: { "Access-Control-Allow-Origin": origin, Vary: "Origin" } });
  if (request.method !== "POST") return reply(405);
  const v = parse(await request.text());
  if (!v) return reply(400);
  await env.DB.prepare(
    `INSERT INTO visits (day, visitor, tab, version)
     SELECT ?1, ?2, ?3, ?4 WHERE (SELECT count(*) FROM visits WHERE day = ?1) < ?5
     ON CONFLICT DO NOTHING`,
  ).bind(easternDay(now), v.id, v.tab, v.version, MAX_ROWS_PER_DAY).run();
  return reply(204);
}

export default { fetch: (request, env) => handle(request, env) };
