import { STATIC, StaticError, staticGet, staticLogin } from "./staticData";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/** The static site's shared password: derives the key that opens its data. Throws ApiError(401) when wrong. */
export async function login(password: string) {
  if (!STATIC) return;                       // the local API has no password
  if (!(await staticLogin(password))) throw new ApiError(401, "Wrong password.");
}

export const postApi = (url: string) =>
  STATIC ? Promise.resolve(new Response(null)) : fetch(url, { method: "POST" });

/** POST a JSON body to the live API (never in static mode: there is no server). */
export async function postJSON<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  if (STATIC) throw new ApiError(400, "Needs the live app.");
  let r: Response;
  try {
    r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Can't reach the API. Is it running? (see dashboard/README.md)");
  }
  return readResponse<T>(r);
}

export async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  if (STATIC) {
    try {
      return await staticGet<T>(url);
    } catch (e) {
      if (e instanceof StaticError) throw new ApiError(e.status, e.message);
      throw new ApiError(0, e instanceof Error ? e.message : String(e));
    }
  }
  let r: Response;
  try {
    r = await fetch(url, { signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Can't reach the API. Is it running? (see dashboard/README.md)");
  }
  return readResponse<T>(r);
}

async function readResponse<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = r.statusText;
    try {
      const body = await r.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new ApiError(r.status, msg || `HTTP ${r.status}`);
  }
  return r.json() as Promise<T>;
}

function withAvail(q: URLSearchParams, avail: Record<string, number>) {
  for (const [name, p] of Object.entries(avail)) q.append("avail", `${name}=${p}`);
  return q;
}

export const lineupUrl = (team: number, date: string, sims: number, avail: Record<string, number>) =>
  `/api/lineup?${withAvail(new URLSearchParams({ team: String(team), date, sims: String(sims) }), avail)}`;

export const waiversUrl = (team: number, week: number, avail: Record<string, number>) =>
  `/api/waivers?${withAvail(new URLSearchParams({ team: String(team), week: String(week) }), avail)}`;

export const scheduleUrl = (team: number) => `/api/schedule?team=${team}`;
export const rosterUrl = (team: number) => `/api/roster?team=${team}`;
export const formUrl = (team: number) => `/api/form?team=${team}`;
export const playerMapUrl = (team: number) => `/api/player-map?team=${team}`;
export const tradeValuesUrl = (team: number) => `/api/trade-values?team=${team}`;
export const leagueUrl = (team: number) => `/api/league?team=${team}`;
export const breakoutsUrl = (team: number) => `/api/breakouts?team=${team}`;
export const modelHealthUrl = (team: number) => `/api/model-health?team=${team}`;

/** The page shown (?view=welcome / roster / map / trade / league / breakouts / model), kept in the URL next to ?team= so it can be bookmarked. */
export type View = "welcome" | "start" | "roster" | "map" | "trade" | "league" | "breakouts" | "model";
export const viewFromUrl = (): View => {
  const v = new URLSearchParams(window.location.search).get("view");
  return v === "welcome" || v === "roster" || v === "map" || v === "trade" || v === "league" || v === "breakouts" || v === "model" ? v : "start";
};

export function setViewInUrl(view: View) {
  const url = new URL(window.location.href);
  if (view !== "start") url.searchParams.set("view", view);
  else url.searchParams.delete("view");
  window.history.replaceState(null, "", url);
}

/** The trade on the Trade page: partner team and ESPN player ids, in the URL so it can be shared. */
export interface TradeState { partner: number | null; give: number[]; get: number[]; drop: number[] }
const ids = (v: string | null) => (v ?? "").split(",").map(Number).filter((x) => Number.isInteger(x) && x > 0);

export function tradeFromUrl(): TradeState {
  const q = new URLSearchParams(window.location.search);
  const p = Number(q.get("partner"));
  return { partner: Number.isInteger(p) && p > 0 ? p : null, give: ids(q.get("give")), get: ids(q.get("get")), drop: ids(q.get("drop")) };
}

export function setTradeInUrl(t: TradeState | null) {
  const url = new URL(window.location.href);
  for (const k of ["partner", "give", "get", "drop"]) url.searchParams.delete(k);
  if (t) {
    if (t.partner != null) url.searchParams.set("partner", String(t.partner));
    for (const k of ["give", "get", "drop"] as const) if (t[k].length) url.searchParams.set(k, t[k].join(","));
  }
  window.history.replaceState(null, "", url);
}

/** The team in the page URL (?team=7), so each manager can bookmark their own view. */
export function teamFromUrl(): number | null {
  const v = Number(new URLSearchParams(window.location.search).get("team"));
  return Number.isInteger(v) && v > 0 ? v : null;
}

export function setTeamInUrl(team: number) {
  const url = new URL(window.location.href);
  url.searchParams.set("team", String(team));
  window.history.replaceState(null, "", url);
}
