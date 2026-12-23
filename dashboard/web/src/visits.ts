// Counts visits to the static site: which tabs a browser opened on a day. Sends to the Worker in dashboard/visits/.
// Only the static build has an address to send to (VITE_VISITS_URL in .env.static), so the live app counts nothing.
// The Welcome tab says what is recorded. Opening the site once with ?count=off leaves that browser out (?count=on undoes it):
// for the owner, whose own visits would swamp a 12-person league.

const ID_KEY = "fbb.visitor";
const OFF_KEY = "fbb.nocount";

interface Deps {
  url: string;
  storage: () => Pick<Storage, "getItem" | "setItem" | "removeItem">;
  send: (to: string, body: string) => Promise<boolean>;      // true if it was recorded
  now: () => Date;
}

export function createCounter({ url, storage, send, now }: Deps) {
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
  return {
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
      const key = `${now().toLocaleDateString("en-CA", { timeZone: "America/New_York" })}:${tab}`;
      if (sent.has(key)) return;
      sent.add(key);
      try {
        if (await send(`${url}/visit`, JSON.stringify({ id: visitorId(), tab, version: "none" }))) return;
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
