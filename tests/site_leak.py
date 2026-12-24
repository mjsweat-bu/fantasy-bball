"""Run the static site's leak check (the inline Python in dashboard-site.yml's "Make sure nothing readable leaks"
step) on a folder laid out like the repo: <site>/dashboard/web/dist/data/*.json. Shared by the tests."""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = {"v": 1, "kdf": {"name": "PBKDF2"}, "check": {"iv": "a", "ct": "b"}, "generated_at": "2026-12-22T12:00"}


def run(site):
    """(exit code, output) of the workflow's check run in `site`."""
    wf = (ROOT / ".github" / "workflows" / "dashboard-site.yml").read_text(encoding="utf-8")
    block = re.search(r"python - <<'EOF'\n(.*?)\n\s*EOF", wf, re.S).group(1)
    indent = len(block) - len(block.lstrip(" "))
    code = "\n".join(line[indent:] for line in block.splitlines())     # YAML strips the block's indent
    r = subprocess.run([sys.executable, "-c", code], cwd=site, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def data_dir(site):
    """An empty published-data folder holding only a well-formed manifest."""
    d = Path(site) / "dashboard" / "web" / "dist" / "data"
    d.mkdir(parents=True, exist_ok=True)
    (d / "manifest.json").write_text(json.dumps(MANIFEST), encoding="utf-8")
    return d
