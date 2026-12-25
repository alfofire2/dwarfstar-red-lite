import sys

__version__ = "0.11.0"

if sys.version_info < (3, 10):
    raise SystemExit("redlite: Python 3.10 or later is required, this is Python %d.%d (%s); run it with a newer one "
                     "(for example: brew install python@3.13)" % (sys.version_info[0], sys.version_info[1], sys.executable))
