// Counts visits to the static site: which tabs a browser opened on a day. Sends to the Worker in dashboard/visits/.
// Only the static build has an address to send to (VITE_VISITS_URL in .env.static), so the live app counts nothing.
// The Welcome tab says what is recorded. Opening the site once with ?count=off leaves that browser out (?count=on undoes it):
// for the owner, whose own visits would swamp a 12-person league.

const ID_KEY = "fbb.visitor";
const OFF_KEY = "fbb.nocount";

/** Eastern-time days, first and last, on which Start/sit is shown in two versions: A as usual, B with the Roster banner. */
export const TEST = { start: "2027-01-05", end: "2027-02-14" };
export type Version = "none" | "A" | "B";

/** A fair coin for one browser on one day. Worked out from the id and the date, so it holds all day without being stored.
 *  The final mixing matters: without it, a new date could flip every browser the same way. */
export function coin(id: string, day: string): "A" | "B" {
  let h = 0x811c9dc5;
  for (const c of `${day}:${id}`) h = Math.imul(h ^ c.charCodeAt(0), 0x01000193);
  h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 31 ? "B" : "A";
}

interface Deps {
  url: string;
  storage: () => Pick<Storage, "getItem" | "setItem" | "removeItem">;
  send: (to: string, body: string) => Promise<boolean>;      // true if it was recorded
  now: () => Date;
  force?: string;            // previews only: always show this version
}

export function createCounter({ url, storage, send, now, force }: Deps) {
  const sent = new Set<string>();
  const enabled = url !== "";
  const isOff = () => {
    try {
      return storage().getItem(OFF_KEY) === "1";
    } catch {
      return true;           // storage blocked: every visit would look like a new person, so don't count
    }
  };
  const visitorId = () => {
    const saved = storage().getItem(ID_KEY);
    if (saved) return saved;
    const id = crypto.randomUUID();
    storage().setItem(ID_KEY, id);
    return id;
  };
  const today = () => now().toLocaleDateString("en-CA", { timeZone: "America/New_York" });
  /** The version this browser gets today. A browser that isn't counted sees the usual page. */
  const version = (): Version => {
    if (!enabled || isOff()) return "none";
    if (force === "A" || force === "B") return force;
    const day = today();
    if (day < TEST.start || day > TEST.end) return "none";
    try {
      return coin(visitorId(), day);
    } catch {
      return "none";
    }
  };
  return {
    version,
    enabled,
    isOff,
    /** Leaving a browser out also forgets its id. */
    setOff(off: boolean): void {
      try {
        if (off) {
          storage().removeItem(ID_KEY);        // first: it works even when storage is too full to save the choice
          storage().setItem(OFF_KEY, "1");
        } else storage().removeItem(OFF_KEY);
        sent.clear();
      } catch {
        /* not saved: Welcome won't say "isn't being counted" */
      }
    },
    /** Record that a tab was opened: once per tab and Eastern-time day. Never throws, so the page can't break on it. */
    async log(tab: string): Promise<void> {
      if (!enabled || isOff()) return;
      const key = `${today()}:${tab}`;
      if (sent.has(key)) return;
      sent.add(key);
      try {
        if (await send(`${url}/visit`, JSON.stringify({ id: visitorId(), tab, version: version() }))) return;
      } catch {
        /* offline or blocked */
      }
      sent.delete(key);      // try again the next time the tab opens
    },
  };
}

export const visits = createCounter({
  url: import.meta.env?.VITE_VISITS_URL ?? "",
  storage: () => localStorage,
  // A string body is sent as text/plain, which needs no CORS preflight; keepalive lets it finish if the page closes.
  send: async (to, body) => (await fetch(to, { method: "POST", body, keepalive: true, credentials: "omit" })).ok,
  now: () => new Date(),
  force: import.meta.env?.VITE_FORCE_VERSION,
});

/** Apply ?count=off / ?count=on and return the address without it, so a link shared from here can't switch someone else off. */
export function applyCountLink(href: string, counter: Pick<typeof visits, "setOff">): string {
  const url = new URL(href);
  const v = url.searchParams.get("count");
  if (v !== "off" && v !== "on") return href;
  counter.setOff(v === "off");
  url.searchParams.delete("count");
  return url.href;
}

if (typeof window !== "undefined") {         // on load, before the first tab is recorded (not in the Node tests)
  const clean = applyCountLink(window.location.href, visits);
  if (clean !== window.location.href) window.history.replaceState(null, "", clean);
}
