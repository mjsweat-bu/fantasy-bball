"""ESPN fantasy league + NBA box scores -> Postgres -> SQL -> analysis."""
import sys

# On Windows, output that is piped or saved to a file defaults to an old character set that can't print names like
# Vučević or symbols like an arrow, and the script stops with UnicodeEncodeError. UTF-8 everywhere instead.
if sys.platform == "win32":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):         # notebooks replace these with objects that don't need it
            _stream.reconfigure(encoding="utf-8")
