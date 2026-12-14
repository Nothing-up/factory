"""Shared Nothing Up Factory TUI design tokens, brand mark, and Textual CSS."""

from __future__ import annotations

BRASS = "#c9a24a"
GOLD = "#f0c441"
NAVY = "#18466e"
CREAM = "#e8dcc4"
GREEN = "#8fb573"
AMBER = "#e2b857"
RED = "#e28d79"

# Compact ringed-star flag mark matching nothingup.org / Desktop brand-mark.png
BRAND_EMBLEM_LINES = (
    f"[{GOLD} on {NAVY}]  ╭───╮  [/]",
    f"[{GOLD} on {NAVY}] ─┤ ★ ├─ [/]",
    f"[{GOLD} on {NAVY}]  ╰───╯  [/]",
)

TEXTUAL_CSS = """
Screen { background: #0b0a09; color: #e8dcc4; }
.brand-bar { background: #080706; border-bottom: solid #c9a24a; padding: 0 2; color: #e8dcc4; height: auto; }
.card { border: solid #c9a24a; padding: 1 2; margin: 1 0; background: #12100d; height: auto; }
.hint { color: #a8977a; margin: 0 0 1 0; height: auto; }
.controls-row { height: auto; align: left middle; margin: 0 0 1 0; }
.controls-row Select { width: 28; margin-right: 1; }
.controls-row Input { width: 24; margin-right: 1; }
.controls-row Button { margin-right: 1; }
.wide-input { width: 1fr; margin-right: 1; }
TextArea { height: 11; border: solid #6b5628; background: #080706; margin: 0 0 1 0; }
TextArea:focus { border: solid #c9a24a; }
DataTable { height: 11; border: solid #6b5628; background: #080706; margin: 0 0 1 0; }
DataTable:focus { border: solid #c9a24a; }
Button { min-width: 18; }
"""
