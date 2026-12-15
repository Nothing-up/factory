"""Contract-driven Nothing Up Factory Terminal UI (Textual + Rich).

Zero duplicated domain logic: every surface (`local`, `experiments`, `scratch`, `finetune`,
`inference`, `pipelines`, `runs`) reads catalogues, schemas, hardware sizing, and runs directly
from `nothingup.factory.FactoryClient` (in-process locally, or over HTTP to a remote
`nothingup serve` / GPU box).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from nothingup.factory.client import FactoryClient
from rich.console import Console
from rich.prompt import Prompt

from nothingup_tui.plain import (
    SURFACE_HANDLERS,
    handle_experiments,
    handle_finetune,
    handle_inference,
    handle_pipelines,
    handle_runs,
    handle_scratch,
    handle_try,
    render_dashboard,
)
from nothingup_tui.policies import (
    DEFAULT_FINETUNE_CORPUS,
    DEFAULT_PIPELINE_YAML,
)
from nothingup_tui.policies import (
    openshell_policy_yaml as _openshell_policy_yaml,
)
from nothingup_tui.theme import (
    AMBER,
    BRAND_EMBLEM_LINES,
    BRASS,
    CREAM,
    GOLD,
    GREEN,
    NAVY,
    RED,
    TEXTUAL_CSS,
)

__all__ = [
    "AMBER",
    "BRAND_EMBLEM_LINES",
    "BRASS",
    "CREAM",
    "DEFAULT_FINETUNE_CORPUS",
    "DEFAULT_PIPELINE_YAML",
    "GOLD",
    "GREEN",
    "NAVY",
    "RED",
    "SURFACE_HANDLERS",
    "TEXTUAL_SURFACE_IDS",
    "build_textual_app",
    "cli_main",
    "handle_experiments",
    "handle_finetune",
    "handle_inference",
    "handle_pipelines",
    "handle_runs",
    "handle_scratch",
    "handle_try",
    "render_dashboard",
]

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
    """Build the interactive full-screen tabbed Textual TUI dynamically populated from `/api/factory/capabilities`."""
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal, VerticalScroll
    from textual.widgets import (
        Button,
        DataTable,
        Footer,
        Header,
        Input,
        Select,
        Static,
        TabbedContent,
        TabPane,
        TextArea,
    )

    caps = client.capabilities()
    hw = client.hardware()
    templates = client.templates().get("templates", [])
    surfaces = list(caps["surfaces"])
    surface_tab_ids = [f"tab-{s['id']}" for s in surfaces]

    axis_options = [
        (f"{v.get('label', k)} ({k})", str(k)) for k, v in caps.get("experiment_axes", {}).items()
    ] or [
        ("Hull Screen (hull)", "hull"),
        ("Tokeniser (tokeniser)", "tokeniser"),
        ("Data Mix (data-mix)", "data-mix"),
        ("LR Sweep (lr-sweep)", "lr-sweep"),
    ]
    template_options = [
        (f"[{t.get('size', '?')}] {t.get('title', t.get('id', f'Template {i + 1}'))}", str(i))
        for i, t in enumerate(templates)
    ]

    def _load_inference_text() -> str:
        try:
            targets = client.get("/api/factory/hpc/targets")
            return json.dumps(targets, indent=2)[:2000]
        except Exception as exc:  # noqa: BLE001
            return f"Unable to load inference targets: {exc}"

    class NothingUpFactoryTUI(App):
        TITLE = "★ Nothing Up · Factory TUI"
        SUB_TITLE = f"Engine v{caps['engine_version']} · {hw['chip']} ({hw['backend'].upper()})"
        BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
            ("1", "switch_tab(0)", "Local"),
            ("2", "switch_tab(1)", "Experiments"),
            ("3", "switch_tab(2)", "Scratch"),
            ("4", "switch_tab(3)", "Fine-tune"),
            ("5", "switch_tab(4)", "Inference"),
            ("6", "switch_tab(5)", "Pipelines"),
            ("7", "switch_tab(6)", "Runs"),
            ("r", "refresh_state", "Refresh"),
            ("q", "quit", "Quit"),
        ]
        CSS = TEXTUAL_CSS

        def __init__(self) -> None:
            super().__init__()
            self._runs_cache: list[dict[str, Any]] = []
            self._last_hf_license: str = "apache-2.0"
            self._last_hf_modalities: list[str] = ["text"]

        def _compose_surface(self, surface_id: str, surface: dict[str, Any]) -> ComposeResult:
            summary = str(surface.get("summary") or "")
            if surface_id == "local":
                fits_text = "\n".join(
                    f"• {f['label']} ({f['params']}): Scratch={f['scratch_status'].upper()} ({f['scratch_eta']}) | "
                    f"LoRA={f['lora_status'].upper()} ({f['lora_eta']})"
                    for f in hw["class_fits"]
                )
                yield Static(
                    f"Processor: {hw['chip']} · {hw['memory_gb']} GB RAM · {hw['accelerator']}\n"
                    f"Store: {hw['db_path']}\n\n{fits_text}",
                    classes="card",
                )
                with Horizontal(classes="controls-row"):
                    yield Select(
                        [
                            ("10 steps (quick)", 10),
                            ("20 steps (default)", 20),
                            ("50 steps (extended)", 50),
                            ("100 steps (full smoke)", 100),
                        ],
                        value=20,
                        allow_blank=False,
                        id="smoke-steps-select",
                    )
                    yield Button("Run Ned Kelly 7M Smoke Test", id="btn-smoke", variant="primary")
                yield Static(
                    "Select step count and press Enter or click the button to train locally.",
                    id="smoke-out",
                    classes="card",
                    markup=False,
                )

            elif surface_id == "experiments":
                axes_text = "\n".join(
                    f"• {k}: {v['label']} — arms: {', '.join(v['arms'])}"
                    for k, v in caps.get("experiment_axes", {}).items()
                )
                yield Static(f"{summary}\n\nAvailable Experiment Axes:\n{axes_text}", classes="card")
                with Horizontal(classes="controls-row"):
                    yield Select(axis_options, value=axis_options[0][1], allow_blank=False, id="exp-axis-select")
                    yield Select(
                        [("Ned Kelly (7M)", "ned-7m"), ("Edith Cowan (70M)", "edith-70m"), ("Fred Emery (500M)", "emery-500m")],
                        value="edith-70m",
                        allow_blank=False,
                        id="exp-ship-select",
                    )
                    yield Select(
                        [("500M tokens", "500M"), ("1B tokens", "1B"), ("2B tokens", "2B"), ("10B tokens", "10B")],
                        value="2B",
                        allow_blank=False,
                        id="exp-tokens-select",
                    )
                    yield Input(value="5", placeholder="Cap USD", id="exp-cap-input")
                with Horizontal(classes="controls-row"):
                    yield Button("Preview Plan", id="btn-exp-preview")
                    yield Button("Plan & Save Experiment", id="btn-exp", variant="primary")
                yield Static(
                    "Configure axis, ship class, tokens, and spend cap, then preview or save.",
                    id="exp-out",
                    classes="card",
                    markup=False,
                )

            elif surface_id == "scratch":
                tpl_text = "\n".join(
                    f"• [{t.get('size', '')}] {t.get('title', t.get('id'))}" for t in templates
                )
                yield Static(
                    f"{summary}\n\nPretraining Templates (/api/factory/templates):\n{tpl_text or 'None'}",
                    classes="card",
                )
                with Horizontal(classes="controls-row"):
                    if template_options:
                        yield Select(
                            template_options,
                            value=template_options[0][1],
                            allow_blank=False,
                            id="scratch-tpl-select",
                        )
                    yield Button("Inspect Template RunSpec", id="btn-scratch-inspect", variant="primary")
                    yield Button("Show Raw Spec JSON", id="btn-scratch-raw")
                yield Static(
                    "Choose a template above and inspect its validated RunSpec.",
                    id="scratch-out",
                    classes="card",
                    markup=False,
                )

            elif surface_id == "finetune":
                meth_text = ", ".join(
                    f"{m['label']} ({'local' if m['local_supported'] else 'cloud'})"
                    for m in caps.get("finetune_methods", [])
                )
                mod_text = ", ".join(
                    f"{m['label']} ({'/'.join(m.get('backends', []))})"
                    for m in caps.get("modalities", [])
                )
                scope_options = [
                    (str(s["label"]), str(s["id"]))
                    for s in caps.get("multimodal_train_scopes", [])
                ] or [
                    ("Decoder + Projector", "decoder_and_projector"),
                    ("Text Decoder Only", "decoder_only"),
                    ("All Towers", "all_towers"),
                ]
                yield Static(
                    f"{summary}\nMethods: {meth_text}" + (f"\nModalities: {mod_text}" if mod_text else ""),
                    classes="card",
                )
                with Horizontal(classes="controls-row"):
                    yield Input(value="Qwen/Qwen2.5-0.5B", placeholder="Hugging Face org/model", id="hf-repo-input", classes="wide-input")
                    yield Select(
                        [("Commercial clean", "commercial"), ("Research", "research")],
                        value="commercial",
                        allow_blank=False,
                        id="ft-posture-select",
                    )
                    yield Select(
                        [("LoRA adapter", "lora"), ("Full SFT", "full_sft")],
                        value="lora",
                        allow_blank=False,
                        id="ft-method-select",
                    )
                    yield Select(
                        scope_options,
                        value=scope_options[0][1],
                        allow_blank=False,
                        id="ft-scope-select",
                    )
                yield Static("Training corpus text (used for local prepare / run):", classes="hint")
                yield TextArea(DEFAULT_FINETUNE_CORPUS, id="ft-corpus-area")
                with Horizontal(classes="controls-row"):
                    yield Button("1. Preflight HF Repo", id="btn-hf-preflight")
                    yield Button("2. Prepare Local Fine-Tune", id="btn-ft-prepare", variant="primary")
                    yield Button("3. Run Local Fine-Tune", id="btn-ft-run", variant="success")
                yield Static(
                    "Preflight a Hugging Face model, then prepare or execute a local fine-tune.",
                    id="finetune-out",
                    classes="card",
                    markup=False,
                )

            elif surface_id == "inference":
                yield Static(f"{summary}\nGenerate an OpenShell deny-by-default sandbox policy or inspect HPC targets.", classes="card")
                with Horizontal(classes="controls-row"):
                    yield Input(value="ned-kelly-7m", placeholder="Model / checkpoint name", id="inf-model-input")
                    yield Select(
                        [("Deny-by-default (OpenShell)", "deny-by-default"), ("Loopback-only (127.0.0.1)", "loopback-only")],
                        value="deny-by-default",
                        allow_blank=False,
                        id="inf-posture-select",
                    )
                    yield Button("Generate OpenShell Policy", id="btn-inf-policy", variant="primary")
                    yield Button("Refresh HPC Targets", id="btn-inf-refresh")
                yield Static(_load_inference_text(), id="inference-out", classes="card", markup=False)

            elif surface_id == "pipelines":
                yield Static(f"{summary}\nEdit pipeline.yaml below or load an existing file, then lint & save.", classes="card")
                with Horizontal(classes="controls-row"):
                    yield Input(value="", placeholder="Optional path to pipeline.yaml", id="pipe-path-input", classes="wide-input")
                    yield Button("Load File", id="btn-pipe-load")
                    yield Button("Lint & Save Pipeline", id="btn-pipe", variant="primary")
                yield TextArea(DEFAULT_PIPELINE_YAML, id="pipe-yaml-area")
                yield Static(self._format_pipelines(), id="pipe-out", classes="card", markup=False)

            elif surface_id == "runs":
                with Horizontal(classes="controls-row"):
                    yield Button("Refresh Runs & Passports", id="btn-runs-refresh", variant="primary")
                yield DataTable(id="runs-table", cursor_type="row")
                yield Static(self._format_runs(), id="runs-out", classes="card", markup=False)

            else:
                yield Static(f"{surface.get('label', surface_id)}\n\n{summary}", classes="card")

        def compose(self) -> ComposeResult:
            yield Header()
            yield Static(
                f"{BRAND_EMBLEM_LINES[0]}  [bold {CREAM}]Nothing Up · Factory[/bold {CREAM}]  "
                f"[{BRASS}]Engine v{caps['engine_version']} · {hw['chip']} ({hw['accelerator']})[/{BRASS}]\n"
                f"{BRAND_EMBLEM_LINES[1]}  [dim]Keys: 1–7 switch tabs · Tab/Shift+Tab move focus · Enter activate · r refresh · q quit[/dim]\n"
                f"{BRAND_EMBLEM_LINES[2]}  [dim]Store: {hw['db_path']}[/dim]",
                classes="brand-bar",
            )
            with TabbedContent(id="factory-tabs"):
                for surface in surfaces:
                    sid = str(surface["id"])
                    label = str(surface["label"])
                    with TabPane(label, id=f"tab-{sid}"), VerticalScroll():
                        yield from self._compose_surface(sid, surface)
            yield Footer()

        def on_mount(self) -> None:
            self._populate_runs_table()
            with suppress(Exception):
                self.query_one("#btn-smoke", Button).focus()

        def action_switch_tab(self, index: int) -> None:
            if 0 <= index < len(surface_tab_ids):
                tabs = self.query_one("#factory-tabs", TabbedContent)
                target_id = surface_tab_ids[index]
                # Clear focus inside the outgoing TabPane so Textual doesn't bounce focus back to it
                self.set_focus(None)
                tabs.active = target_id
                if target_id == "tab-runs":
                    self.action_refresh_state()

        def _format_pipelines(self) -> str:
            try:
                pipes = client.list_pipelines()
            except Exception as exc:  # noqa: BLE001
                return f"Unable to load pipelines: {exc}"
            if not pipes:
                return "No saved local pipelines yet. Edit YAML above and click 'Lint & Save Pipeline'."
            lines = ["Saved local pipelines:"]
            for p in pipes[:15]:
                lines.append(
                    f"• {p.get('pipeline_id', '')} | {p.get('name', '')} | "
                    f"{p.get('wing', '')} | {str(p.get('updated_at', ''))[:19]}"
                )
            return "\n".join(lines)

        def _format_runs(self) -> str:
            self._runs_cache = client.list_runs()
            if not self._runs_cache:
                return "No local runs recorded yet. Run a smoke test, save an experiment, or prepare a fine-tune."
            latest = self._runs_cache[0]
            return (
                f"Selected Passport · {latest['run_name']} ({latest['job_id']})\n\n"
                + json.dumps(latest.get("passport") or latest, indent=2)[:2200]
            )

        def _populate_runs_table(self) -> None:
            try:
                table = self.query_one("#runs-table", DataTable)
            except Exception:  # noqa: BLE001
                return
            self._runs_cache = client.list_runs()
            table.clear(columns=True)
            table.add_columns("Job ID", "Run Name", "Kind", "Status", "Updated")
            for idx, r in enumerate(self._runs_cache[:50]):
                table.add_row(
                    str(r.get("job_id", "")),
                    str(r.get("run_name", "")),
                    str(r.get("kind", "")),
                    str(r.get("status", "")),
                    str(r.get("updated_at", ""))[:19],
                    key=str(idx),
                )

        def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
            if event.data_table.id != "runs-table":
                return
            idx = event.cursor_row
            if 0 <= idx < len(self._runs_cache):
                run = self._runs_cache[idx]
                self.query_one("#runs-out", Static).update(
                    f"Selected Passport · {run['run_name']} ({run['job_id']})\n\n"
                    + json.dumps(run.get("passport") or run, indent=2)[:2400]
                )

        def action_refresh_state(self) -> None:
            self._populate_runs_table()
            with suppress(Exception):
                self.query_one("#runs-out", Static).update(self._format_runs())
            with suppress(Exception):
                self.query_one("#pipe-out", Static).update(self._format_pipelines())

        async def _run_with_button(
            self,
            button: Button,
            out_selector: str,
            working_msg: str,
            fn: Callable[[], str],
            *,
            refresh_after: bool = False,
        ) -> None:
            out = self.query_one(out_selector, Static)
            was_focused = self.focused is button
            button.disabled = True
            out.update(working_msg)
            try:
                text = await asyncio.to_thread(fn)
                out.update(text)
                if refresh_after:
                    self.action_refresh_state()
            except Exception as exc:  # noqa: BLE001
                out.update(f"Error: {exc}")
            finally:
                button.disabled = False
                if was_focused:
                    with suppress(Exception):
                        button.focus()

        async def on_button_pressed(self, event: Button.Pressed) -> None:
            bid = event.button.id

            if bid == "btn-smoke":
                raw_steps = self.query_one("#smoke-steps-select", Select).value
                steps = int(raw_steps) if isinstance(raw_steps, int) else 20

                def _smoke() -> str:
                    res = client.run_smoke(steps)
                    if not res.get("ok"):
                        return f"Smoke failed: {res.get('error', 'unknown error')}"
                    return (
                        f"{res.get('log', '')}\n\n"
                        f"Backend: {res['backend']} ({res['device']}) · "
                        f"{res['ms_per_step']} ms/step · {res['tokens_per_sec']:,.0f} tok/s\n"
                        f"Loss: {res['initial_loss']} → {res['final_loss']} · Job {res['job_id']}"
                    )

                await self._run_with_button(
                    event.button,
                    "#smoke-out",
                    f"Running {steps}-step Ned Kelly 7M smoke test on {hw['accelerator']}…",
                    _smoke,
                    refresh_after=True,
                )

            elif bid in ("btn-exp", "btn-exp-preview"):
                axis = str(self.query_one("#exp-axis-select", Select).value or "hull")
                ship = str(self.query_one("#exp-ship-select", Select).value or "edith-70m")
                tokens = str(self.query_one("#exp-tokens-select", Select).value or "2B")
                cap_raw = self.query_one("#exp-cap-input", Input).value.strip()
                try:
                    cap_usd = max(0.0, float(cap_raw))
                except ValueError:
                    cap_usd = 5.0
                save = bid == "btn-exp"

                def _plan() -> str:
                    res = client.plan_experiment(
                        axis=axis,
                        ship=ship,
                        tokens=tokens,
                        cap_usd=cap_usd,
                        save=save,
                    )
                    plan = res["plan"]
                    saved_line = f"\nSaved local job: {res['job']['job_id']}" if res.get("job") else "\n(Preview only — click 'Plan & Save Experiment' to persist)"
                    return (
                        f"Axis: {plan['axis_label']} | Ship: {ship} | Tokens: {tokens}\n"
                        f"Arms: {', '.join(plan['arms'])}\n"
                        f"Hard Cap: ${plan['cap_usd']:.2f} · Seed: {plan['seed']}\n\n"
                        f"Command:\n{plan['command']}{saved_line}"
                    )

                await self._run_with_button(
                    event.button,
                    "#exp-out",
                    f"Planning {axis} experiment for {ship}…",
                    _plan,
                    refresh_after=save,
                )

            elif bid in ("btn-scratch-inspect", "btn-scratch-raw"):
                if not templates:
                    self.query_one("#scratch-out", Static).update("No pretraining templates available.")
                    return
                idx_val = self.query_one("#scratch-tpl-select", Select).value if template_options else "0"
                idx = int(idx_val) if str(idx_val).isdigit() else 0
                chosen = templates[max(0, min(idx, len(templates) - 1))]
                if bid == "btn-scratch-raw":
                    self.query_one("#scratch-out", Static).update(
                        f"Raw RunSpec · {chosen.get('title', chosen.get('id'))}\n\n"
                        + json.dumps(chosen["spec"], indent=2)[:2400]
                    )
                    return

                def _inspect() -> str:
                    inspected = client.inspect_spec(chosen["spec"])
                    return (
                        f"Validated RunSpec · {chosen.get('title', chosen.get('id'))}\n\n"
                        + json.dumps(inspected, indent=2)[:2400]
                    )

                await self._run_with_button(
                    event.button,
                    "#scratch-out",
                    f"Inspecting RunSpec for {chosen.get('title', chosen.get('id'))}…",
                    _inspect,
                )

            elif bid == "btn-hf-preflight":
                repo = self.query_one("#hf-repo-input", Input).value.strip() or "Qwen/Qwen2.5-0.5B"

                def _preflight() -> str:
                    res = client.preflight_hf(repo)
                    if res.get("license_tag"):
                        self._last_hf_license = str(res["license_tag"])
                    mods = res.get("modalities")
                    if isinstance(mods, list) and mods:
                        self._last_hf_modalities = [str(m) for m in mods]
                    else:
                        self._last_hf_modalities = ["text"]
                    mod_line = f"Modalities: {' + '.join(self._last_hf_modalities)}"
                    return (
                        f"{res.get('commercial_badge', res.get('status', 'Preflight'))} · {repo}\n"
                        f"License: {res.get('license_tag', 'unknown')} · {mod_line}\n"
                        f"{res.get('summary', res.get('error', ''))}\n"
                        f"{res.get('commercial_guidance', '')}"
                    )

                await self._run_with_button(
                    event.button,
                    "#finetune-out",
                    f"Preflighting {repo} on Hugging Face…",
                    _preflight,
                )

            elif bid in ("btn-ft-prepare", "btn-ft-run"):
                repo = self.query_one("#hf-repo-input", Input).value.strip() or "Qwen/Qwen2.5-0.5B"
                posture = str(self.query_one("#ft-posture-select", Select).value or "commercial")
                method = str(self.query_one("#ft-method-select", Select).value or "lora")
                train_scope = str(self.query_one("#ft-scope-select", Select).value or "decoder_and_projector")
                corpus = self.query_one("#ft-corpus-area", TextArea).text.strip() or DEFAULT_FINETUNE_CORPUS
                execute = bid == "btn-ft-run"

                def _finetune() -> str:
                    out = client.local_hf_finetune(
                        repo_id=repo,
                        license_tag=self._last_hf_license,
                        posture=posture,
                        method=method,
                        modalities=self._last_hf_modalities,
                        train_scope=train_scope,
                        corpus_text=corpus,
                        execute=execute,
                    )
                    if not out.get("ok"):
                        return f"Blocked: {out.get('error', 'fine-tune failed')}"
                    cmd = " ".join(out.get("command") or [])
                    return (
                        f"Job {out['job']['job_id']} · Status: {out['job']['status']}\n"
                        f"Repo: {repo} ({method} · {posture} · {'+'.join(self._last_hf_modalities)} · {train_scope})\n\n"
                        f"Command:\n{cmd}"
                    )

                await self._run_with_button(
                    event.button,
                    "#finetune-out",
                    f"{'Running' if execute else 'Preparing'} local {method} fine-tune for {repo}…",
                    _finetune,
                    refresh_after=True,
                )

            elif bid == "btn-inf-policy":
                model = self.query_one("#inf-model-input", Input).value.strip() or "ned-kelly-7m"
                posture = str(self.query_one("#inf-posture-select", Select).value or "deny-by-default")
                self.query_one("#inference-out", Static).update(_openshell_policy_yaml(model, posture))

            elif bid == "btn-inf-refresh":
                await self._run_with_button(
                    event.button,
                    "#inference-out",
                    "Loading inference & HPC targets…",
                    _load_inference_text,
                )

            elif bid == "btn-pipe-load":
                path_str = self.query_one("#pipe-path-input", Input).value.strip()
                out = self.query_one("#pipe-out", Static)
                if not path_str:
                    out.update("Enter a path to a pipeline.yaml file first.")
                    return
                p = Path(path_str).expanduser()
                if not p.is_file():
                    out.update(f"File not found: {p}")
                    return
                self.query_one("#pipe-yaml-area", TextArea).text = p.read_text(encoding="utf-8")
                out.update(f"Loaded {p}. Click 'Lint & Save Pipeline' to validate and store.")

            elif bid == "btn-pipe":
                yaml_text = self.query_one("#pipe-yaml-area", TextArea).text

                def _save_pipe() -> str:
                    res = client.save_pipeline_yaml(yaml_text)
                    if not res.get("ok"):
                        return f"Validation error ({res.get('field', 'yaml')}): {res.get('error')}"
                    return (
                        f"Zero-RCE & SPDX checks passed.\n"
                        f"Pipeline ID: {res['pipeline']['pipeline_id']}\n"
                        f"Canonical JSONL: {res['canonical']['path']}\n"
                        f"SHA-256: {res['canonical']['sha256'][:16]}…\n\n"
                        f"{self._format_pipelines()}"
                    )

                await self._run_with_button(
                    event.button,
                    "#pipe-out",
                    "Linting & saving pipeline.yaml…",
                    _save_pipe,
                )

            elif bid == "btn-runs-refresh":
                self.action_refresh_state()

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
