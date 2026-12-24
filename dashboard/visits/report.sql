SELECT date(day, 'weekday 0', '-6 days')                          AS week_of,        -- its Monday
       count(DISTINCT visitor)                                    AS browsers,
       count(DISTINCT day || visitor)                             AS visit_days,
       count(*) FILTER (WHERE tab = 'roster')                     AS roster_days,    -- one row per browser-day
       round(100.0 * count(*) FILTER (WHERE tab = 'roster')
             / count(DISTINCT day || visitor), 1)                 AS roster_pct
FROM visits
GROUP BY week_of
ORDER BY week_of;
