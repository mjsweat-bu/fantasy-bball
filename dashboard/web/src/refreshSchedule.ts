// When the static site's data refreshes next, from the workflow's schedule.

const HOUR = 3_600_000;
const DAY = 24 * HOUR;

/**
 * The schedules in .github/workflows/dashboard-site.yml, daily and in UTC (npm test checks they match), and how
 * many hours after each one the update usually lands. GitHub starts scheduled runs late: 17 of the 19 from
 * 2026-12-17 to 12-23 landed inside these windows (runs matched to schedules in order); the latest took 8.4 h.
 */
export const REFRESHES: { cron: string; lands: [number, number] }[] = [
  { cron: "30 13 * * *", lands: [4, 7] },
  { cron: "0 20 * * *", lands: [2.5, 5] },
  { cron: "15 23 * * *", lands: [2.5, 5] },
];

/** The first time a daily UTC cron comes up after t (ms). */
function nextOf(cron: string, t: number): number {
  const [min, hour] = cron.split(" ").map(Number);
  const at = new Date(t).setUTCHours(hour, min, 0, 0);
  return at > t ? at : at + DAY;
}

/**
 * When the first refresh after the one this site was built from usually lands: [earliest, latest] in ms.
 * servedCron is the schedule that started the build. It matters because a late run can finish after the next
 * slot's time, and that slot's own run is still to come. Without it (a manual run or a merge), a slot counts as
 * done once its run would usually have started landing; for a few hours after that it's a guess.
 */
export function nextRefresh(generatedAt: string, servedCron?: string | null): [number, number] {
  const built = new Date(generatedAt).getTime();
  const served = REFRESHES.some((r) => r.cron === servedCron) ? nextOf(servedCron!, built) - DAY : null;
  const [due, lands] = REFRESHES
    .map((r) => [nextOf(r.cron, served ?? built - r.lands[0] * HOUR), r.lands] as const)
    .sort((a, b) => a[0] - b[0])[0];
  return [due + lands[0] * HOUR, due + lands[1] * HOUR];
}

/** "Next refresh expected Tue, 12/22, 7:45 – 10:15 PM" in the viewer's time zone, or that it's overdue. */
export function nextRefreshText(generatedAt: string, servedCron?: string | null, now = Date.now()): string {
  const [from, to] = nextRefresh(generatedAt, servedCron);
  const when = new Intl.DateTimeFormat(undefined, { weekday: "short", month: "numeric", day: "numeric", hour: "numeric", minute: "2-digit" })
    .formatRange(from, to);
  return now > to ? `Next refresh overdue (expected ${when})` : `Next refresh expected ${when}`;
}
