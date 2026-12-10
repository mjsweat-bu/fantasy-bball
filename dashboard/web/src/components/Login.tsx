import { useState } from "react";
import { login } from "../api";

/** The static site's password screen: shown until the shared password opens the encrypted data. */
export function Login({ onDone }: { onDone: () => void }) {
  const [pw, setPw] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!pw) return;
    setBusy(true);
    setErr(null);
    try {
      await login(pw);
      onDone();
    } catch (x) {
      setErr(x instanceof Error ? x.message : String(x));
      setBusy(false);
    }
  };

  return (
    <main className="login-wrap">
      <form className="card login" onSubmit={submit}>
        <h1>Start / Sit</h1>
        <p className="muted">This dashboard is for our league. Enter the password you were given.</p>
        <label className="login-field">
          <span className="small">Password</span>
          <input type="password" value={pw} onChange={(e) => setPw(e.target.value)} autoFocus autoComplete="current-password" />
        </label>
        {err && <p className="error small" role="alert">{err}</p>}
        <button className="btn primary" type="submit" disabled={busy || !pw}>
          {busy ? "Checking…" : "Open dashboard"}
        </button>
      </form>
    </main>
  );
}
