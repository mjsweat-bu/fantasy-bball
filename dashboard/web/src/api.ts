import { STATIC, StaticError, staticGet, staticLogin } from "./staticData";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

// ---- shared password (hosted only): the token from /api/login rides on every request
const TOKEN_KEY = "fbb.token";
let memToken: string | null = null;

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY) ?? memToken;
  } catch {
    return memToken;
  }
}

function setToken(t: string) {
  memToken = t;
  try {
    localStorage.setItem(TOKEN_KEY, t);
  } catch {
    /* private window: kept for this tab only */
  }
}

const authHeaders = (): Record<string, string> => {
  const t = getToken();
  return t ? { Authorization: `Bearer ${t}` } : {};
};

/** Exchange the shared password for a token. Throws ApiError(401) when it's wrong. */
export async function login(password: string) {
  if (STATIC) {
    if (!(await staticLogin(password))) throw new ApiError(401, "Wrong password.");
    return;
  }
  const r = await fetch("/api/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ password }),
  });
  if (!r.ok) throw new ApiError(r.status, r.status === 401 ? "Wrong password." : `HTTP ${r.status}`);
  setToken((await r.json()).token);
}

export const postAuthed = (url: string) =>
  STATIC ? Promise.resolve(new Response(null)) : fetch(url, { method: "POST", headers: authHeaders() });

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
    r = await fetch(url, { signal, headers: authHeaders() });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "Can't reach the API. Is it running? (see dashboard/README.md)");
  }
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
export const formUrl = (team: number) => `/api/form?team=${team}`;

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
