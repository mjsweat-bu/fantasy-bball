import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the app on :5173 and forwards /api to the FastAPI server on :8000.
// `npm run build:static` builds the GitHub Pages version (mode "static" loads .env.static: VITE_STATIC=1): relative asset paths, since
// the site lives under /<repo>/, and data read from ./data/ instead of the API.
export default defineConfig(({ mode }) => ({
  base: mode === "static" ? "./" : "/",
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: { "/api": { target: "http://127.0.0.1:8000", timeout: 300_000, proxyTimeout: 300_000 } },
  },
}));
