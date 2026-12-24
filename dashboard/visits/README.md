# Visit counter

Counts which tabs of the [static dashboard](../README.md#hosting-free-static-site-on-github-pages) are opened each day, to
learn whether the site gets enough visits to run an A/B test on it.

**How it works:** when a tab is opened, `web/src/visits.ts` sends a random browser id and the tab's name to a small Cloudflare
Worker (`worker.mjs`), which adds a row to a D1 (SQLite) table (`schema.sql`). Both run on Cloudflare's free plan.

**What is stored:** one row per browser, tab and Eastern-time day, plus the page version shown: `A` or `B` during a test, otherwise
`none`. A `rosterstay` row means Roster was in sight for 10 seconds. No name,
IP address or fantasy team. The Welcome tab says so. The live app on localhost counts nothing.

**Leaving a browser out:** open the site once with `?count=off` at the end of the address (`?count=on` undoes it). The owner does
this on each device, to keep their own visits out of the numbers. Welcome then says "This browser isn't being counted."

**Two versions of a page:** between the dates in `TEST` (`web/src/visits.ts`), each browser is given version A or B of Start/sit at
random each day. B adds a banner at the top that links to Roster. Outside those dates everyone gets the usual page.

**How far to trust the counts:**
- They count browsers, not people: a phone and a laptop are two.
- Safari can clear a site's saved data after 7 days without a visit. That person then comes back as a new browser, and one that was
  left out is counted again. Visit days are safer to use than the number of browsers.
- Ad blockers may stop some visits from being sent.
- The address is public, so someone could post fake rows. `MAX_ROWS_PER_DAY` limits the damage; it doesn't prevent it.
  A flood of requests could also use up D1's free daily reads, and visits would go uncounted until the next day. The site itself keeps working.

## Setup (once, before the page goes live)

From `dashboard/visits/`:

```bash
npx wrangler login
npx wrangler d1 create fbb-visits                                  # put the printed database_id in wrangler.toml
npx wrangler d1 execute fbb-visits --remote --file=schema.sql
npx wrangler deploy                                                # prints the Worker's address
```

The address must match `VITE_VISITS_URL` in `web/.env.static`. An empty value there turns counting off and hides the note.

## Read the counts

```bash
npx wrangler d1 execute fbb-visits --remote --command="$(cat report.sql)"
```

## Test and preview locally

Needs Node 22.18 or newer (the page itself builds on older ones).

```bash
node --test visits.test.mjs
node local.mjs                                                     # a stand-in for the Worker that prints each new row
cd ../web && VITE_VISITS_URL=http://127.0.0.1:8787 npm run dev     # with the API running, see ../README.md
                                                                   # VITE_FORCE_VERSION=B shows version B on any date
```
