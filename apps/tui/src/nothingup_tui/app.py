"""Contract-driven Nothing Up Factory Terminal UI (Textual + Rich).

Zero duplicated domain logic: every surface (`local`, `scratch`, `finetune`, `inference`,
`pipelines`, `runs`) reads catalogues, schemas, hardware sizing, and runs directly
from `nothingup.factory.FactoryClient` (in-process locally, or over HTTP to a remote
`nothingup serve` / GPU box).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from nothingup.factory.client import FactoryApiError, FactoryClient
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.prompt import Prompt

from nothingup_tui.plain import (
    SURFACE_HANDLERS,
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
    "scratch",
    "finetune",
    "inference",
    "pipelines",
    "runs",
)

MAX_PIPELINE_FILE_BYTES = 1_048_576  # 1 MiB safety cap


def _resolve_token_arg(explicit: str | None) -> str | None:
    if explicit:
        return explicit
    env_tok = os.environ.get("NOTHINGUP_API_TOKEN", "").strip()
    return env_tok or None


def _read_pipeline_file(path_str: str) -> tuple[str | None, str | None]:
    p = Path(path_str).expanduser()
    try:
        if not p.is_file():
            return None, f"File not found: {p}"
        size = p.stat().st_size
        if size > MAX_PIPELINE_FILE_BYTES:
            return None, f"File too large ({size:,} bytes; limit is {MAX_PIPELINE_FILE_BYTES:,} bytes): {p}"
        return p.read_text(encoding="utf-8"), None
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"Unable to read {p}: {exc}"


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

    try:
        caps = client.capabilities()
        hw = client.hardware()
        templates = client.templates().get("templates", [])
    except Exception as exc:
        raise RuntimeError(f"Unable to connect to Nothing Up Factory API: {exc}") from exc

    surfaces = list(caps["surfaces"])
    surface_tab_ids = [f"tab-{s['id']}" for s in surfaces]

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
        SUB_TITLE = f"Engine v{caps['engine_version']} · {hw['chip']} ({str(hw['backend']).upper()})"
        BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
            ("1", "switch_tab(0)", "Local"),
            ("2", "switch_tab(1)", "Scratch"),
            ("3", "switch_tab(2)", "Fine-tune"),
            ("4", "switch_tab(3)", "Inference"),
            ("5", "switch_tab(4)", "Pipelines"),
            ("6", "switch_tab(5)", "Runs"),
            ("r", "refresh_state", "Refresh"),
            ("q", "quit", "Quit"),
        ]
        CSS = TEXTUAL_CSS

        def __init__(self) -> None:
            super().__init__()
            self._runs_cache: list[dict[str, Any]] = []
            self._last_hf_repo: str = ""
            self._last_hf_license: str = "unknown"
            self._last_hf_modalities: list[str] = ["text"]

        def _license_for_repo(self, repo: str) -> str:
            if repo.strip() == self._last_hf_repo and self._last_hf_license:
                return self._last_hf_license
            return "unknown"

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
                    markup=False,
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

            elif surface_id == "scratch":
                tpl_text = "\n".join(
                    f"• [{t.get('size', '')}] {t.get('title', t.get('id'))}" for t in templates
                )
                yield Static(
                    f"{summary}\n\nPretraining Templates (/api/factory/templates):\n{tpl_text or 'None'}",
                    classes="card",
                    markup=False,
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
                    markup=False,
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
                yield Static(f"{summary}\nGenerate an OpenShell deny-by-default sandbox policy or inspect HPC targets.", classes="card", markup=False)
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
                yield Static(f"{summary}\nEdit pipeline.yaml below or load an existing file, then lint & save.", classes="card", markup=False)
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
                yield Static(self._format_runs_from_cache(), id="runs-out", classes="card", markup=False)

            else:
                yield Static(f"{surface.get('label', surface_id)}\n\n{summary}", classes="card", markup=False)

        def compose(self) -> ComposeResult:
            yield Header()
            ver = rich_escape(str(caps["engine_version"]))
            chip = rich_escape(str(hw["chip"]))
            accel = rich_escape(str(hw["accelerator"]))
            db_path = rich_escape(str(hw["db_path"]))
            yield Static(
                f"{BRAND_EMBLEM_LINES[0]}  [bold {CREAM}]Nothing Up · Factory[/bold {CREAM}]  "
                f"[{BRASS}]Engine v{ver} · {chip} ({accel})[/{BRASS}]\n"
                f"{BRAND_EMBLEM_LINES[1]}  [dim]Keys: 1–6 switch tabs · Tab/Shift+Tab move focus · Enter activate · r refresh · q quit[/dim]\n"
                f"{BRAND_EMBLEM_LINES[2]}  [dim]Store: {db_path}[/dim]",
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
            self._load_runs_sync()
            self._apply_runs_to_ui()
            with suppress(Exception):
                self.query_one("#btn-smoke", Button).focus()

        def on_input_changed(self, event: Input.Changed) -> None:
            if event.input.id == "hf-repo-input" and event.value.strip() != self._last_hf_repo:
                self._last_hf_license = "unknown"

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
            return self._format_pipelines_list(pipes)

        @staticmethod
        def _format_pipelines_list(pipes: list[dict[str, Any]]) -> str:
            if not pipes:
                return "No saved local pipelines yet. Edit YAML above and click 'Lint & Save Pipeline'."
            lines = ["Saved local pipelines:"]
            for p in pipes[:15]:
                lines.append(
                    f"• {p.get('pipeline_id', '')} | {p.get('name', '')} | "
                    f"{p.get('wing', '')} | {str(p.get('updated_at', ''))[:19]}"
                )
            return "\n".join(lines)

        def _load_runs_sync(self) -> None:
            with suppress(Exception):
                self._runs_cache = client.list_runs()

        def _format_runs_from_cache(self) -> str:
            if not self._runs_cache:
                return "No local runs recorded yet. Run a smoke test, save an experiment, or prepare a fine-tune."
            latest = self._runs_cache[0]
            return (
                f"Selected Passport · {latest['run_name']} ({latest['job_id']})\n\n"
                + json.dumps(latest.get("passport") or latest, indent=2)[:2200]
            )

        def _apply_runs_to_ui(self) -> None:
            with suppress(Exception):
                table = self.query_one("#runs-table", DataTable)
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
            with suppress(Exception):
                self.query_one("#runs-out", Static).update(self._format_runs_from_cache())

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

        async def _refresh_state_async(self) -> None:
            def _fetch() -> tuple[list[dict[str, Any]] | None, str | None, list[dict[str, Any]] | None, str | None]:
                runs: list[dict[str, Any]] | None = None
                runs_err: str | None = None
                pipes: list[dict[str, Any]] | None = None
                pipes_err: str | None = None
                try:
                    runs = client.list_runs()
                except Exception as exc:  # noqa: BLE001
                    runs_err = str(exc)
                try:
                    pipes = client.list_pipelines()
                except Exception as exc:  # noqa: BLE001
                    pipes_err = str(exc)
                return runs, runs_err, pipes, pipes_err

            runs, runs_err, pipes, pipes_err = await asyncio.to_thread(_fetch)
            if runs is not None:
                self._runs_cache = runs
                self._apply_runs_to_ui()
            elif runs_err:
                with suppress(Exception):
                    self.query_one("#runs-out", Static).update(f"Unable to load runs: {runs_err}")
            if pipes is not None:
                with suppress(Exception):
                    self.query_one("#pipe-out", Static).update(self._format_pipelines_list(pipes))
            elif pipes_err:
                with suppress(Exception):
                    self.query_one("#pipe-out", Static).update(f"Unable to load pipelines: {pipes_err}")

        def action_refresh_state(self) -> None:
            self.run_worker(self._refresh_state_async(), exclusive=True)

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
                    await self._refresh_state_async()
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
                    self._last_hf_repo = repo
                    self._last_hf_license = str(res["license_tag"]) if res.get("license_tag") else "unknown"
                    mods = res.get("modalities")
                    if isinstance(mods, list) and mods:
                        self._last_hf_modalities = [str(m) for m in mods]
                    else:
                        self._last_hf_modalities = ["text"]
                    mod_line = f"Modalities: {' + '.join(self._last_hf_modalities)}"
                    return (
                        f"{res.get('commercial_badge', res.get('status', 'Preflight'))} · {repo}\n"
                        f"License: {self._last_hf_license} · {mod_line}\n"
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
                license_tag = self._license_for_repo(repo)
                execute = bid == "btn-ft-run"

                def _finetune() -> str:
                    out = client.local_hf_finetune(
                        repo_id=repo,
                        license_tag=license_tag,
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
                policy_yaml = await asyncio.to_thread(_openshell_policy_yaml, model, posture, client)
                self.query_one("#inference-out", Static).update(policy_yaml)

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
                content, err = _read_pipeline_file(path_str)
                if err is not None or content is None:
                    out.update(err or "Failed to load file.")
                    return
                self.query_one("#pipe-yaml-area", TextArea).text = content
                out.update(f"Loaded {Path(path_str).expanduser()}. Click 'Lint & Save Pipeline' to validate and store.")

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
    resolved_token = _resolve_token_arg(token)
    with FactoryClient(base_url=base_url, token=resolved_token, local_mode=(base_url is None)) as client:
        if not snapshot and not plain and sys.stdin.isatty():
            try:
                import textual  # noqa: F401

                return _launch_textual_tui(client)
            except ImportError:
                pass
            except RuntimeError as exc:
                Console(stderr=True).print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
                return 1

        console = Console()
        try:
            state = render_dashboard(console, client)
        except FactoryApiError as exc:
            console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
            return 1
        if snapshot or not sys.stdin.isatty():
            return 0

        surfaces = state["capabilities"]["surfaces"]
        while True:
            items = [f"[{BRASS}][{i}][/{BRASS}] {rich_escape(str(s['label']))}" for i, s in enumerate(surfaces, start=1)]
            items.append(f"[{BRASS}][r][/{BRASS}] Refresh")
            items.append(f"[{BRASS}][q][/{BRASS}] Quit")
            console.print("\n" + "  ".join(items))
            valid = [str(i) for i in range(1, len(surfaces) + 1)] + ["r", "q"]
            choice = Prompt.ask("Select", choices=valid, default="q")
            if choice == "q":
                return 0
            if choice == "r":
                try:
                    render_dashboard(console, client)
                except FactoryApiError as exc:
                    console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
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
    parser.add_argument("--remote", default=None, help="Remote Factory API URL (e.g. https://<host>)")
    parser.add_argument("--token", default=None, help="Optional API bearer token (or NOTHINGUP_API_TOKEN env var)")
    parser.add_argument("--snapshot", action="store_true", help="Print a single non-interactive dashboard frame")
    parser.add_argument("--plain", action="store_true", help="Use Rich menu mode instead of full-screen Textual")
    args = parser.parse_args(argv)
    return launch_tui(base_url=args.remote, token=args.token, snapshot=args.snapshot, plain=args.plain)
