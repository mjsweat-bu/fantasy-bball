// Static mode (GitHub Pages): the page reads pre-computed, encrypted JSON from ./data/ instead of
// calling the API. dashboard/export_static.py writes the files; scripts/encrypt-data.mjs encrypts
// them with the shared password. This file turns API URLs into those file names and decrypts.

export const STATIC = import.meta.env.VITE_STATIC === "1";

const KEY_STORE = "fbb.static.key";
const b64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const toB64 = (buf: ArrayBuffer) => btoa(String.fromCharCode(...new Uint8Array(buf)));

interface Sealed { iv: string; ct: string }
export interface Manifest {
  v: number;
  kdf: { name: "PBKDF2"; hash: "SHA-256"; iterations: number; salt: string };
  check: Sealed;
  generated_at: string;
}

const dataUrl = (file: string) => `${import.meta.env.BASE_URL}data/${file}`;
let manifest: Promise<Manifest> | null = null;
let key: CryptoKey | null = null;

export function getManifest(): Promise<Manifest> {
  manifest ??= fetch(dataUrl("manifest.json"), { cache: "no-cache" }).then((r) => {
    if (!r.ok) throw new Error("No data published yet: the site's first update hasn't run.");
    return r.json();
  });
  return manifest;
}

async function open(sealed: Sealed, k: CryptoKey): Promise<unknown> {
  const gz = await crypto.subtle.decrypt({ name: "AES-GCM", iv: b64(sealed.iv) }, k, b64(sealed.ct));
  const text = await new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream("gzip"))).text();
  return JSON.parse(text);
}

/** The saved key, if it still opens this deployment's data (a changed password invalidates it). */
async function savedKey(): Promise<CryptoKey | null> {
  if (key) return key;
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(KEY_STORE);
  } catch {
    /* storage blocked */
  }
  if (!raw) return null;
  try {
    const k = await crypto.subtle.importKey("raw", b64(raw), "AES-GCM", false, ["decrypt"]);
    if ((await open((await getManifest()).check, k)) === "fbb-ok") return (key = k);
  } catch {
    /* wrong or stale key */
  }
  try {
    localStorage.removeItem(KEY_STORE);
  } catch {
    /* ignore */
  }
  return null;
}

/** Derive the key from the password; true if it opens the data. */
export async function staticLogin(password: string): Promise<boolean> {
  const m = await getManifest();
  const base = await crypto.subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
  const k = await crypto.subtle.deriveKey(
    { name: "PBKDF2", salt: b64(m.kdf.salt), iterations: m.kdf.iterations, hash: "SHA-256" },
    base, { name: "AES-GCM", length: 256 }, true, ["decrypt"],
  );
  try {
    if ((await open(m.check, k)) !== "fbb-ok") return false;
  } catch {
    return false;
  }
  key = k;
  try {
    localStorage.setItem(KEY_STORE, toB64(await crypto.subtle.exportKey("raw", k)));
  } catch {
    /* private window: kept for this tab */
  }
  return true;
}

export class StaticError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

/** API URL -> pre-computed file name. */
function fileFor(url: string): string {
  const u = new URL(url, "http://x");
  const q = u.searchParams;
  const team = q.get("team");
  switch (u.pathname) {
    case "/api/meta": return "meta.json";
    case "/api/teams": return "teams.json";
    case "/api/zscores": return "zscores.json";
    case "/api/player-map": return "player_map.json";       // league-wide: one file for every team
    case "/api/trade-values": return "trade_values.json";   // likewise
    case "/api/league": return "league.json";               // likewise
    case "/api/model-health": return "model_health.json";   // likewise
    case "/api/breakouts": return "breakouts.json";         // likewise
    case "/api/schedule": return `schedule_${team}.json`;
    case "/api/form": return `form_${team}.json`;
    case "/api/roster": return `roster_${team}.json`;
    case "/api/lineup":
      if (q.getAll("avail").length) throw new StaticError(400, "What-if re-runs need the live app; this site shows the latest pre-computed run.");
      return `lineup_${team}_${q.get("date")}.json`;
    case "/api/waivers": return `waivers_${team}_${q.get("week")}.json`;
    default: throw new StaticError(404, `not available on the static site: ${u.pathname}`);
  }
}

export async function staticGet<T>(url: string): Promise<T> {
  const k = await savedKey();
  if (!k) throw new StaticError(401, "password required");
  const file = fileFor(url);
  const r = await fetch(dataUrl(file), { cache: "no-cache" });
  if (r.status === 404) {
    throw new StaticError(404, file.startsWith("lineup_")
      ? "Start/sit is pre-computed for the next 8 game days only; pick an earlier day."
      : "Not pre-computed in the latest update.");
  }
  if (!r.ok) throw new StaticError(r.status, `HTTP ${r.status}`);
  let data: unknown;
  try {
    data = await open(await r.json(), k);
  } catch {
    throw new StaticError(401, "password required");     // data re-encrypted with a new password
  }
  if (data && typeof data === "object" && "__error" in data) {      // __failed: it crashed; without it, there was nothing to decide
    throw new StaticError("__failed" in data ? 500 : 409, String((data as { __error: string }).__error));
  }
  return data as T;
}
