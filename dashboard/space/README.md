---
title: Start Sit Dashboard
emoji: 🏀
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: Fantasy basketball start/sit planner for one ESPN league
---

# Start/sit dashboard

Deployed automatically from the `fantasy-bball` GitHub repo (`.github/workflows/dashboard.yml`);
don't edit files here, they're overwritten on every deploy. Source and docs: `dashboard/README.md`
in that repo.

Password-protected. Settings → Variables and secrets holds `DASHBOARD_PASSWORD`, `DATABASE_URL`
(read-only role), `ESPN_LEAGUE_ID`, `ESPN_S2` and `ESPN_SWID`.
