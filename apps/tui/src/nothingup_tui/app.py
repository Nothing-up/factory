"""Contract-driven Nothing Up Factory Terminal UI (Textual + Rich).

Zero duplicated domain logic: every surface (`try`, `experiments`, `scratch`, `finetune`, `pipelines`,
`runs`) reads catalogues, schemas, hardware sizing, and runs directly from `nothingup.factory.FactoryClient`
(in-process locally, or over HTTP to a remote `nothingup serve` / GPU box).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from nothingup.factory.client import FactoryApiError, FactoryClient
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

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

DEFAULT_PIPELINE_YAML = """name: terminal-custom-pack
region: GLOBAL
vertical: robotics
wing: skills
licence_posture: commercial_clean
visibility: private
destination: managed

sources:
  - uses: nothingup/uploads@v1
    name: local-notes
    with:
      rights: own-private

steps:
  - uses: nothingup/decontaminate-8gram@v1
  - uses: nothingup/shard@v1
    with:
      tokenisers: [auto]
"""


def render_dashboard(console: Console, client: FactoryClient) -> dict[str, Any]:
    """Render the top-level hardware, capabilities, and local store summary."""
    caps = client.capabilities()
    hw = client.hardware()
    runs = client.list_runs()
    pipes = client.list_pipelines()

    target = client.base_url or "in-process (local SQLite)"
    console.print(
        Panel(
            f"{BRAND_EMBLEM_LINES[0]}  [bold {CREAM}]Nothing Up · Factory Terminal UI[/bold {CREAM}]  "
            f"[{BRASS}]Engine v{caps['engine_version']} · {target}[/{BRASS}]\n"
            f"{BRAND_EMBLEM_LINES[1]}  [dim]{hw['chip']} · {hw['os']} {hw['os_version']} ({hw['arch']}) · "
            f"{hw['memory_gb']} GB RAM · {hw['cpus']} CPUs · {hw['accelerator']}[/dim]\n"
            f"{BRAND_EMBLEM_LINES[2]}  [dim]Store: {hw['db_path']} ({len(runs)} runs · {len(pipes)} pipelines)[/dim]",
            border_style=BRASS,
        )
    )

    tbl = Table(title="Local Hardware & Honest Training Ceiling", border_style=BRASS, show_lines=False)
    tbl.add_column("Ship Class", style="bold")
    tbl.add_column("Params")
    tbl.add_column("From Scratch")
    tbl.add_column("LoRA Fine-Tune")
    for row in hw["class_fits"]:
        s_col = GREEN if row["scratch_status"] == "comfortable" else AMBER if row["scratch_status"] == "tight" else RED
        l_col = GREEN if row["lora_status"] == "comfortable" else AMBER if row["lora_status"] == "tight" else RED
        tbl.add_row(
            row["label"],
            row["params"],
            f"[{s_col}]{row['scratch_status'].upper()} ({row['scratch_gb']} GB · {row['scratch_eta']})[/{s_col}]",
            f"[{l_col}]{row['lora_status'].upper()} ({row['lora_gb']} GB · {row['lora_eta']})[/{l_col}]",
        )
    console.print(tbl)
    return {"capabilities": caps, "hardware": hw, "runs": runs, "pipelines": pipes}


def handle_try(console: Console, client: FactoryClient) -> None:
    """Surface `try`: local Ned Kelly 7M smoke training on Apple Silicon MLX or PC PyTorch."""
    steps_raw = Prompt.ask("Ned Kelly 7M smoke steps (5-100)", default="20").strip()
    steps = max(5, min(100, int(steps_raw) if steps_raw.isdigit() else 20))
    console.print(f"[{BRASS}]Running {steps}-step Ned Kelly 7M smoke test…[/{BRASS}]")
    res = client.run_smoke(steps=steps)
    if not res.get("ok"):
        console.print(f"[{RED}]Smoke failed: {res.get('error', 'unknown error')}[/{RED}]")
        return
    console.print(
        Panel(
            f"{res.get('log', '')}\n\n"
            f"[{GREEN}]Backend:[/{GREEN}] {res['backend']} ({res['device']})\n"
            f"[{GREEN}]Throughput:[/{GREEN}] {res['ms_per_step']} ms/step · {res['tokens_per_sec']:,.0f} tok/s\n"
            f"[{GREEN}]Loss:[/{GREEN}] {res['initial_loss']} → {res['final_loss']} · Job {res['job_id']}",
            title="Ned Kelly 7M Local Smoke Passport",
            border_style=GREEN,
        )
    )


def handle_experiments(console: Console, client: FactoryClient) -> None:
    """Surface `experiments`: multi-arm controlled experiments backed by engine capability axes."""
    caps = client.capabilities()
    axes = list(caps.get("experiment_axes", {}).keys()) or ["hull", "tokeniser", "data-mix", "lr-sweep"]
    axis = Prompt.ask("Experiment axis", choices=axes, default=axes[0])
    ship = Prompt.ask("Ship class", choices=["ned-7m", "edith-70m", "emery-300m"], default="edith-70m")
    tokens = Prompt.ask("Tokens per arm", choices=["500M", "1B", "2B", "10B"], default="2B")
    cap = float(Prompt.ask("Hard spend cap (USD)", default="0" if ship == "ned-7m" else "5"))
    save = Prompt.ask("Save plan to local runs store?", choices=["y", "n"], default="y") == "y"

    res = client.plan_experiment(axis=axis, ship=ship, tokens=tokens, cap_usd=cap, save=save)
    plan = res["plan"]
    job_note = f"\nSaved local job: {res['job']['job_id']}" if res.get("job") else ""
    console.print(
        Panel(
            f"Axis: [bold]{plan['axis_label']}[/bold]\n"
            f"Arms: [bold]{', '.join(plan['arms'])}[/bold]\n"
            f"Hard Cap: ${plan['cap_usd']:.2f} · Seed: {plan['seed']}\n\n"
            f"[{BRASS}]{plan['command']}[/{BRASS}]{job_note}",
            title=f"Controlled Experiment · {axis.upper()}",
            border_style=BRASS,
        )
    )


def handle_scratch(console: Console, client: FactoryClient) -> None:
    """Surface `scratch`: inspect pretraining templates & RunSpecs directly from `/api/factory/templates` & `/inspect`."""
    tpl_resp = client.templates()
    templates = tpl_resp.get("templates", [])
    if not templates:
        console.print(f"[{AMBER}]No pretraining templates returned by the engine.[/{AMBER}]")
        return

    tbl = Table(title="Pretraining Templates (Train From Scratch)", border_style=BRASS)
    tbl.add_column("#", style="bold")
    tbl.add_column("ID")
    tbl.add_column("Title")
    tbl.add_column("Size")
    for idx, t in enumerate(templates, start=1):
        tbl.add_row(str(idx), str(t.get("id", "")), str(t.get("title", "")), str(t.get("size", "")))
    console.print(tbl)

    choices = [str(i) for i in range(1, len(templates) + 1)] + ["b"]
    pick = Prompt.ask("Inspect template # (or 'b' to go back)", choices=choices, default="1")
    if pick == "b":
        return
    chosen = templates[int(pick) - 1]
    spec = chosen["spec"]
    try:
        inspected = client.inspect_spec(spec)
        console.print(
            Panel(
                json.dumps(inspected, indent=2)[:2400],
                title=f"RunSpec Inspection · {chosen['title']}",
                border_style=GREEN,
            )
        )
    except FactoryApiError as exc:
        console.print(f"[{RED}]{exc}[/{RED}]")


def handle_finetune(console: Console, client: FactoryClient) -> None:
    """Surface `finetune`: public Hugging Face preflight & local LoRA/Full-SFT preparation/execution."""
    repo = Prompt.ask("Public Hugging Face repo (org/model)", default="Qwen/Qwen2.5-0.5B").strip()
    console.print(f"[{BRASS}]Inspecting {repo} via /api/factory/hf/preflight…[/{BRASS}]")
    res = client.preflight_hf(repo)
    tier = res.get("commercial_tier", "red")
    color = GREEN if tier == "green" else AMBER if tier == "amber" else RED
    console.print(
        Panel(
            f"[bold {color}]{res.get('commercial_badge', res.get('error', 'Preflight'))}[/bold {color}]\n"
            f"{res.get('summary', res.get('error', ''))}\n"
            f"[dim]{res.get('commercial_guidance', '')}[/dim]",
            title=f"HF Preflight · {repo}",
            border_style=color,
        )
    )
    if res.get("status") != "supported":
        return

    posture = Prompt.ask("Run posture", choices=["commercial", "research"], default="commercial")
    method = Prompt.ask("Fine-tune method", choices=["lora", "full_sft"], default="lora")
    action = Prompt.ask("Action", choices=["prepare", "run", "back"], default="prepare")
    if action == "back":
        return
    out = client.local_hf_finetune(
        repo_id=repo,
        license_tag=str(res.get("license_tag") or "unknown"),
        posture=posture,
        method=method,
        execute=(action == "run"),
    )
    if not out.get("ok"):
        console.print(f"[{RED}]Blocked: {out.get('error', 'fine-tune failed')}[/{RED}]")
        return
    console.print(f"[{GREEN}]Saved job {out['job']['job_id']}[/{GREEN}]")
    console.print(f"[dim]Command:[/dim] {' '.join(out['command'])}")


def handle_pipelines(console: Console, client: FactoryClient) -> None:
    """Surface `pipelines`: lint and persist declarative `pipeline.yaml` packs."""
    path_str = Prompt.ask("Path to pipeline.yaml (Enter for starter pack)", default="").strip()
    if path_str:
        p = Path(path_str)
        if not p.is_file():
            console.print(f"[{RED}]File not found: {p}[/{RED}]")
            return
        yaml_text = p.read_text(encoding="utf-8")
    else:
        yaml_text = DEFAULT_PIPELINE_YAML

    out = client.save_pipeline_yaml(yaml_text)
    if not out.get("ok"):
        console.print(f"[{RED}]Validation error ({out.get('field', 'yaml')}): {out.get('error')}[/{RED}]")
        return
    console.print(
        Panel(
            f"[{GREEN}]Zero-RCE & SPDX checks passed.[/{GREEN}]\n"
            f"Pipeline ID: {out['pipeline']['pipeline_id']}\n"
            f"Canonical JSONL: {out['canonical']['path']}\n"
            f"SHA-256: {out['canonical']['sha256'][:16]}…",
            title="Saved Local Pipeline",
            border_style=GREEN,
        )
    )


def handle_runs(console: Console, client: FactoryClient) -> None:
    """Surface `runs`: inspect local runs and Passports."""
    runs = client.list_runs()
    if not runs:
        console.print(f"[{AMBER}]No local runs recorded yet.[/{AMBER}]")
        return
    tbl = Table(title="Local Runs & Passports (factory.sqlite)", border_style=BRASS)
    tbl.add_column("Job ID")
    tbl.add_column("Run Name", style="bold")
    tbl.add_column("Kind")
    tbl.add_column("Status")
    tbl.add_column("Updated")
    for r in runs[:20]:
        tbl.add_row(r["job_id"], r["run_name"], r["kind"], r["status"], str(r["updated_at"])[:19])
    console.print(tbl)
    console.print(
        Panel(
            json.dumps(runs[0].get("passport") or runs[0], indent=2)[:2000],
            title=f"Latest Passport · {runs[0]['run_name']}",
            border_style=BRASS,
        )
    )


def handle_inference(console: Console, client: FactoryClient) -> None:
    """Surface `inference`: inspect OpenShell / HPC deployment targets."""
    targets = client.get("/api/factory/hpc/targets")
    console.print(
        Panel(
            json.dumps(targets, indent=2)[:2000],
            title="Inference & Sandboxed Deployment Targets",
            border_style=BRASS,
        )
    )


# Authoritative parity maps: CI verifies every surface declared by `/api/factory/capabilities`
# exists in BOTH `--plain` mode (`SURFACE_HANDLERS`) and full-screen Textual (`TEXTUAL_SURFACE_IDS`).
SURFACE_HANDLERS: dict[str, Callable[[Console, FactoryClient], None]] = {
    "local": handle_try,
    "experiments": handle_experiments,
    "scratch": handle_scratch,
    "finetune": handle_finetune,
    "inference": handle_inference,
    "pipelines": handle_pipelines,
    "runs": handle_runs,
}

TEXTUAL_SURFACE_IDS: tuple[str, ...] = (
    "local",
    "experiments",
    "scratch",
    "finetune",
    "inference",
    "pipelines",
    "runs",
)


def build_textual_app(client: FactoryClient) -> Any:
    """Build the full-screen tabbed Textual TUI dynamically populated from `/api/factory/capabilities`."""
    from textual.app import App, ComposeResult
    from textual.containers import VerticalScroll
    from textual.widgets import Button, Footer, Header, Input, Static, TabbedContent, TabPane

    caps = client.capabilities()
    hw = client.hardware()
    templates = client.templates().get("templates", [])

    def _load_inference_text() -> str:
        try:
            targets = client.get("/api/factory/hpc/targets")
            return json.dumps(targets, indent=2)[:2000]
        except Exception as exc:  # noqa: BLE001
            return f"Unable to load inference targets: {exc}"

    class NothingUpFactoryTUI(App):
        TITLE = "★ Nothing Up · Factory TUI"
        SUB_TITLE = f"Engine v{caps['engine_version']} · {hw['chip']} ({hw['backend'].upper()})"
        BINDINGS: ClassVar[list[tuple[str, str, str]]] = [("q", "quit", "Quit"), ("r", "refresh_state", "Refresh")]
        CSS = """
        Screen { background: #0b0a09; color: #e8dcc4; }
        .brand-bar { background: #080706; border-bottom: solid #c9a24a; padding: 0 2; color: #e8dcc4; }
        .card { border: solid #c9a24a; padding: 1 2; margin: 1 0; background: #12100d; }
        """

        def _compose_surface(self, surface_id: str, surface: dict[str, Any]) -> ComposeResult:
            summary = str(surface.get("summary") or "")
            if surface_id == "local":
                fits_text = "\n".join(
                    f"• {f['label']} ({f['params']}): Scratch={f['scratch_status']} ({f['scratch_eta']}) | "
                    f"LoRA={f['lora_status']} ({f['lora_eta']})"
                    for f in hw["class_fits"]
                )
                yield Static(
                    f"Processor: {hw['chip']} · {hw['memory_gb']} GB RAM · {hw['accelerator']}\n"
                    f"Store: {hw['db_path']}\n\n{fits_text}",
                    classes="card",
                )
                yield Button("Run 20-step Ned Kelly 7M Smoke Test", id="btn-smoke", variant="primary")
                yield Static("Ready.", id="smoke-out", classes="card")
            elif surface_id == "experiments":
                axes_text = "\n".join(
                    f"• {k}: {v['label']} — arms: {', '.join(v['arms'])}"
                    for k, v in caps.get("experiment_axes", {}).items()
                )
                yield Static(f"{summary}\n\nAvailable Experiment Axes (from Engine):\n\n{axes_text}", classes="card")
                yield Button("Plan & Save Hull Experiment (Edith 70M, $5 cap)", id="btn-exp", variant="primary")
                yield Static("", id="exp-out", classes="card")
            elif surface_id == "scratch":
                tpl_text = "\n".join(
                    f"• [{t.get('size', '')}] {t.get('title', t.get('id'))}" for t in templates
                )
                yield Static(
                    f"{summary}\n\nPretraining Templates (from /api/factory/templates):\n\n{tpl_text or 'None'}",
                    classes="card",
                )
                yield Button("Inspect First Template RunSpec", id="btn-scratch-inspect", variant="primary")
                yield Static("", id="scratch-out", classes="card")
            elif surface_id == "finetune":
                meth_text = "\n".join(
                    f"• {m['label']} (local={'yes' if m['local_supported'] else 'cloud'})"
                    for m in caps.get("finetune_methods", [])
                )
                yield Static(f"{summary}\n\nFine-Tune Methods:\n\n{meth_text}", classes="card")
                yield Input(value="Qwen/Qwen2.5-0.5B", placeholder="org/model", id="hf-repo-input")
                yield Button("Preflight Hugging Face Model", id="btn-hf-preflight", variant="primary")
                yield Static("", id="finetune-out", classes="card")
            elif surface_id == "inference":
                yield Static(
                    f"{summary}\n\nSandboxed Inference & OpenShell Targets (/api/factory/hpc/targets):",
                    classes="card",
                )
                yield Button("Refresh Inference Targets", id="btn-inf-refresh", variant="primary")
                yield Static(_load_inference_text(), id="inference-out", classes="card")
            elif surface_id == "pipelines":
                yield Static(f"{summary}\n\nStarter pipeline.yaml:\n\n{DEFAULT_PIPELINE_YAML}", classes="card")
                yield Button("Lint & Save Starter pipeline.yaml", id="btn-pipe", variant="primary")
                yield Static("", id="pipe-out", classes="card")
            elif surface_id == "runs":
                yield Static(self._format_runs(), id="runs-out", classes="card")
            else:
                yield Static(f"{surface.get('label', surface_id)}\n\n{summary}", classes="card")

        def compose(self) -> ComposeResult:
            yield Header()
            yield Static(
                f"{BRAND_EMBLEM_LINES[0]}  [bold {CREAM}]Nothing Up · Factory[/bold {CREAM}]  "
                f"[{BRASS}]Engine v{caps['engine_version']} · {hw['chip']} ({hw['accelerator']})[/{BRASS}]\n"
                f"{BRAND_EMBLEM_LINES[1]}  [dim]Shared Engine Contract · {len(caps['surfaces'])} synced surfaces "
                f"(Web · Mac · PC · TUI)[/dim]\n"
                f"{BRAND_EMBLEM_LINES[2]}  [dim]Store: {hw['db_path']}[/dim]",
                classes="brand-bar",
            )
            with TabbedContent():
                for surface in caps["surfaces"]:
                    sid = str(surface["id"])
                    label = str(surface["label"])
                    with TabPane(label, id=f"tab-{sid}"), VerticalScroll():
                        yield from self._compose_surface(sid, surface)
            yield Footer()

        def _format_runs(self) -> str:
            runs = client.list_runs()
            if not runs:
                return "No local runs recorded yet."
            return "\n".join(
                f"• {r['job_id']} | {r['run_name']} | {r['kind']} | {r['status']} | {str(r['updated_at'])[:19]}"
                for r in runs[:25]
            )

        def action_refresh_state(self) -> None:
            self.query_one("#runs-out", Static).update(self._format_runs())

        def on_button_pressed(self, event: Button.Pressed) -> None:
            if event.button.id == "btn-smoke":
                res = client.run_smoke(20)
                self.query_one("#smoke-out", Static).update(
                    res.get("log", res.get("error", "done"))
                )
                self.action_refresh_state()
            elif event.button.id == "btn-exp":
                res = client.plan_experiment(axis="hull", ship="edith-70m", tokens="2B", cap_usd=5.0, save=True)
                self.query_one("#exp-out", Static).update(json.dumps(res["plan"], indent=2))
                self.action_refresh_state()
            elif event.button.id == "btn-scratch-inspect":
                if not templates:
                    self.query_one("#scratch-out", Static).update("No pretraining templates available.")
                    return
                try:
                    inspected = client.inspect_spec(templates[0]["spec"])
                    self.query_one("#scratch-out", Static).update(json.dumps(inspected, indent=2)[:2000])
                except FactoryApiError as exc:
                    self.query_one("#scratch-out", Static).update(str(exc))
            elif event.button.id == "btn-hf-preflight":
                repo = self.query_one("#hf-repo-input", Input).value.strip() or "Qwen/Qwen2.5-0.5B"
                try:
                    res = client.preflight_hf(repo)
                    self.query_one("#finetune-out", Static).update(json.dumps(res, indent=2)[:2000])
                except Exception as exc:  # noqa: BLE001
                    self.query_one("#finetune-out", Static).update(f"Preflight error: {exc}")
            elif event.button.id == "btn-inf-refresh":
                self.query_one("#inference-out", Static).update(_load_inference_text())
            elif event.button.id == "btn-pipe":
                res = client.save_pipeline_yaml(DEFAULT_PIPELINE_YAML)
                self.query_one("#pipe-out", Static).update(json.dumps(res, indent=2)[:1500])

    return NothingUpFactoryTUI()


def _launch_textual_tui(client: FactoryClient) -> int:
    """Launch the full-screen tabbed Textual TUI."""
    build_textual_app(client).run()
    return 0


def launch_tui(
    *,
    base_url: str | None = None,
    token: str | None = None,
    snapshot: bool = False,
    plain: bool = False,
) -> int:
    """Launch the Nothing Up Factory TUI (Textual full-screen when interactive & installed, else Rich)."""
    with FactoryClient(base_url=base_url, token=token, local_mode=(base_url is None)) as client:
        if not snapshot and not plain and sys.stdin.isatty():
            try:
                import textual  # noqa: F401

                return _launch_textual_tui(client)
            except ImportError:
                pass

        console = Console()
        state = render_dashboard(console, client)
        if snapshot or not sys.stdin.isatty():
            return 0

        surfaces = state["capabilities"]["surfaces"]
        while True:
            items = [f"[{BRASS}][{i}][/{BRASS}] {s['label']}" for i, s in enumerate(surfaces, start=1)]
            items.append(f"[{BRASS}][r][/{BRASS}] Refresh")
            items.append(f"[{BRASS}][q][/{BRASS}] Quit")
            console.print("\n" + "  ".join(items))
            valid = [str(i) for i in range(1, len(surfaces) + 1)] + ["r", "q"]
            choice = Prompt.ask("Select", choices=valid, default="q")
            if choice == "q":
                return 0
            if choice == "r":
                render_dashboard(console, client)
                continue
            surface_id = surfaces[int(choice) - 1]["id"]
            handler = SURFACE_HANDLERS.get(surface_id)
            if handler:
                handler(console, client)


def cli_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nothingup-tui",
        description="Nothing Up Factory Terminal UI — zero browser, SSH-ready.",
    )
    parser.add_argument("--remote", default=None, help="Remote Factory API URL (e.g. http://127.0.0.1:8787)")
    parser.add_argument("--token", default=None, help="Optional API bearer token")
    parser.add_argument("--snapshot", action="store_true", help="Print a single non-interactive dashboard frame")
    parser.add_argument("--plain", action="store_true", help="Use Rich menu mode instead of full-screen Textual")
    args = parser.parse_args(argv)
    return launch_tui(base_url=args.remote, token=args.token, snapshot=args.snapshot, plain=args.plain)
