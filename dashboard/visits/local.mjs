// The Worker on this computer, for tests and previews (Cloudflare's own local runtime needs a newer macOS).
//   node local.mjs [port]   serves http://127.0.0.1:8787/visit, keeps rows in memory and prints each new one.
import { createServer } from "node:http";
import { readFileSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import { handle } from "./worker.mjs";

/** An in-memory SQLite database with schema.sql loaded, and the part of D1's interface the Worker uses. */
export function localDb() {
  const sqlite = new DatabaseSync(":memory:");
  sqlite.exec(readFileSync(new URL("./schema.sql", import.meta.url), "utf8"));
  const prepare = (sql) => ({ bind: (...args) => ({ run: async () => sqlite.prepare(sql).run(...args) }) });
  return { sqlite, DB: { prepare } };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { sqlite, DB } = localDb();
  let shown = 0;
  createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const body = chunks.length ? Buffer.concat(chunks) : undefined;
    const request = new Request(`http://${req.headers.host}${req.url}`, { method: req.method, headers: req.headers, body });
    const r = await handle(request, { DB, ALLOWED_ORIGIN: req.headers.origin });     // any page on this computer
    res.writeHead(r.status, Object.fromEntries(r.headers)).end();
    const rows = sqlite.prepare("SELECT * FROM visits ORDER BY rowid").all();
    for (const row of rows.slice(shown)) console.log(JSON.stringify(row));
    shown = rows.length;
  }).listen(Number(process.argv[2] ?? 8787), "127.0.0.1", () => console.log("counting visits (in memory)"));
}
