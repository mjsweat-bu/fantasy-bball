export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

export async function getJSON<T>(url: string, signal?: AbortSignal): Promise<T> {
  let r: Response;
  try {
    r = await fetch(url, { signal });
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

export function lineupUrl(date: string, sims: number, avail: Record<string, number>) {
  const q = new URLSearchParams({ date, sims: String(sims) });
  for (const [name, p] of Object.entries(avail)) q.append("avail", `${name}=${p}`);
  return `/api/lineup?${q}`;
}

export function waiversUrl(week: number, avail: Record<string, number>) {
  const q = new URLSearchParams({ week: String(week) });
  for (const [name, p] of Object.entries(avail)) q.append("avail", `${name}=${p}`);
  return `/api/waivers?${q}`;
}
