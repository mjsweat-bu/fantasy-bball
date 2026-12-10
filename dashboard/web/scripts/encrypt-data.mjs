// Encrypt the exporter's plain JSON (dashboard/export_static.py) for the static site.
//
//   DASHBOARD_PASSWORD=... node scripts/encrypt-data.mjs <plain dir> <site data dir>
//
// Each file is gzipped, then encrypted with AES-256-GCM under a key derived from the password
// (PBKDF2-SHA-256, 600,000 iterations), and written as {"iv": b64, "ct": b64}. manifest.json (plain)
// holds the KDF settings, a check value the page uses to verify the password, and the update time.
// Uses Web Crypto, the same API the browser decrypts with (src/staticData.ts).
import { createHash, webcrypto } from "node:crypto";
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { gzipSync } from "node:zlib";

const ITERATIONS = 600_000;
const [plainDir, outDir] = process.argv.slice(2);
const password = process.env.DASHBOARD_PASSWORD;
if (!plainDir || !outDir) throw new Error("usage: node scripts/encrypt-data.mjs <plain dir> <site data dir>");
if (!password || password.length < 10) throw new Error("set DASHBOARD_PASSWORD (10+ characters; the data is public, only encrypted)");

const { subtle } = webcrypto;
const b64 = (buf) => Buffer.from(buf).toString("base64");
// A fixed salt per deployment, so a browser's saved key keeps working across updates.
const salt = createHash("sha256").update(`fbb-dashboard-static-v1|${process.env.GITHUB_REPOSITORY ?? "local"}`).digest().subarray(0, 16);

const base = await subtle.importKey("raw", new TextEncoder().encode(password), "PBKDF2", false, ["deriveKey"]);
const key = await subtle.deriveKey({ name: "PBKDF2", salt, iterations: ITERATIONS, hash: "SHA-256" }, base,
  { name: "AES-GCM", length: 256 }, false, ["encrypt"]);

async function seal(bytes) {
  const iv = webcrypto.getRandomValues(new Uint8Array(12));
  const ct = await subtle.encrypt({ name: "AES-GCM", iv }, key, gzipSync(bytes));
  return { iv: b64(iv), ct: b64(ct) };
}

mkdirSync(outDir, { recursive: true });
const files = readdirSync(plainDir).filter((f) => f.endsWith(".json")).sort();
let bytesIn = 0, bytesOut = 0;
for (const f of files) {
  const plain = readFileSync(join(plainDir, f));
  const sealed = JSON.stringify(await seal(plain));
  writeFileSync(join(outDir, f), sealed);
  bytesIn += plain.length; bytesOut += sealed.length;
}

const meta = JSON.parse(readFileSync(join(plainDir, "meta.json"), "utf8"));
writeFileSync(join(outDir, "manifest.json"), JSON.stringify({
  v: 1,
  kdf: { name: "PBKDF2", hash: "SHA-256", iterations: ITERATIONS, salt: b64(salt) },
  check: await seal(new TextEncoder().encode('"fbb-ok"')),
  generated_at: meta.generated_at,
}));
console.log(`encrypted ${files.length} files: ${(bytesIn / 1e6).toFixed(1)} MB -> ${(bytesOut / 1e6).toFixed(1)} MB`);
