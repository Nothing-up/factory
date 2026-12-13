"""`python -m nothingup_tui` entrypoint."""

from __future__ import annotations

import sys

from nothingup_tui.app import cli_main

if __name__ == "__main__":
    raise SystemExit(cli_main(sys.argv[1:]))
