"""The project has to run on Windows and Mac, where it is worked on, and on Linux, where the site is built. CI runs
every test on Windows and Linux; these catch the usual mistakes on any computer, before a push."""
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [p for d in ("src", "analysis", "dashboard", "tests") for p in sorted((ROOT / d).rglob("*.py"))
         if "node_modules" not in p.parts]


def text_calls_without_encoding(source):
    """Line numbers of read_text(), write_text() and open() calls that leave the encoding to the computer."""
    out = []
    for call in ast.walk(ast.parse(source)):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "attr", None) or getattr(call.func, "id", None)
        builtin_open = isinstance(call.func, ast.Name) and name == "open"
        if name not in ("read_text", "write_text") and not builtin_open:
            continue
        mode = next((k.value for k in call.keywords if k.arg == "mode"), call.args[1] if builtin_open and len(call.args) > 1 else None)
        if builtin_open and isinstance(mode, ast.Constant) and "b" in str(mode.value):
            continue
        if not any(k.arg == "encoding" for k in call.keywords):
            out.append(call.lineno)
    return out


def test_text_files_always_name_their_encoding():
    # Windows' default isn't UTF-8: names like Vučević come out wrong, or the script stops
    bad = [f"{p.relative_to(ROOT)}:{n}" for p in FILES for n in text_calls_without_encoding(p.read_text(encoding="utf-8"))]
    assert not bad, f'add encoding="utf-8": {bad}'


def test_the_encoding_check_sees_what_it_should():
    code = 'p.read_text()\nopen("a")\nopen("a", "rb")\nopen("a", encoding="utf-8")\np.write_text(\n    f(x))\nweb.open("a")\n'
    assert text_calls_without_encoding(code) == [1, 2, 5]


def test_dates_use_no_format_code_that_windows_lacks():
    # %-d and %-I (a number without its zero) raise "Invalid format string" there
    bad = [f"{p.relative_to(ROOT)}:{n}" for p in FILES if p != Path(__file__).resolve()
           for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if re.search(r"%-[dHIjmMSyY]", line)]
    assert not bad, f"use t.day, or lstrip('0'): {bad}"


def test_piped_output_can_print_any_name_on_windows():
    # cp1252 is what Python picks there for output that is piped or saved
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    code = "import sys; sys.platform = 'win32'\n{}print('Vu\\u010devi\\u0107 \\u2192 \\u25cf')"
    run = lambda first: subprocess.run([sys.executable, "-c", code.format(first)], capture_output=True, env=env)
    assert run("").returncode != 0                                          # the problem
    r = run("import fbb\n")
    assert r.returncode == 0 and r.stdout.decode("utf-8").strip() == "Vučević → ●", r.stderr.decode()
