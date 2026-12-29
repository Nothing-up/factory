"""Rich plain-terminal dashboard and interactive surface handlers (`nothingup-tui --plain`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nothingup.factory.client import FactoryApiError, FactoryClient
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from nothingup_tui.policies import DEFAULT_PIPELINE_YAML
from nothingup_tui.theme import AMBER, BRAND_EMBLEM_LINES, BRASS, CREAM, GREEN, RED

MAX_PIPELINE_FILE_BYTES = 1_048_576  # 1 MiB safety cap


def render_dashboard(console: Console, client: FactoryClient) -> dict[str, Any]:
    """Render the top-level hardware, capabilities, and local store summary."""
    caps = client.capabilities()
    hw = client.hardware()
    runs = client.list_runs()
    pipes = client.list_pipelines()

    target = rich_escape(str(client.base_url or "in-process (local SQLite)"))
    ver = rich_escape(str(caps["engine_version"]))
    chip = rich_escape(str(hw["chip"]))
    os_str = rich_escape(f"{hw['os']} {hw['os_version']} ({hw['arch']})")
    accel = rich_escape(str(hw["accelerator"]))
    db_path = rich_escape(str(hw["db_path"]))
    console.print(
        Panel(
            f"{BRAND_EMBLEM_LINES[0]}  [bold {CREAM}]Nothing Up · Factory Terminal UI[/bold {CREAM}]  "
            f"[{BRASS}]Engine v{ver} · {target}[/{BRASS}]\n"
            f"{BRAND_EMBLEM_LINES[1]}  [dim]{chip} · {os_str} · "
            f"{hw['memory_gb']} GB RAM · {hw['cpus']} CPUs · {accel}[/dim]\n"
            f"{BRAND_EMBLEM_LINES[2]}  [dim]Store: {db_path} ({len(runs)} runs · {len(pipes)} pipelines)[/dim]",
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
        s_status = rich_escape(str(row["scratch_status"]).upper())
        l_status = rich_escape(str(row["lora_status"]).upper())
        tbl.add_row(
            rich_escape(str(row["label"])),
            rich_escape(str(row["params"])),
            f"[{s_col}]{s_status} ({row['scratch_gb']} GB · {rich_escape(str(row['scratch_eta']))})[/{s_col}]",
            f"[{l_col}]{l_status} ({row['lora_gb']} GB · {rich_escape(str(row['lora_eta']))})[/{l_col}]",
        )
    console.print(tbl)
    return {"capabilities": caps, "hardware": hw, "runs": runs, "pipelines": pipes}


def handle_try(console: Console, client: FactoryClient) -> None:
    """Surface `local`: local Ned Kelly 7M smoke training on Apple Silicon MLX or PC PyTorch."""
    steps_raw = Prompt.ask("Ned Kelly 7M smoke steps (5-100)", default="20").strip()
    steps = max(5, min(100, int(steps_raw) if steps_raw.isdigit() else 20))
    console.print(f"[{BRASS}]Running {steps}-step Ned Kelly 7M smoke test…[/{BRASS}]")
    try:
        res = client.run_smoke(steps=steps)
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
    if not res.get("ok"):
        console.print(f"[{RED}]Smoke failed: {rich_escape(str(res.get('error', 'unknown error')))}[/{RED}]")
        return
    console.print(
        Panel(
            f"{rich_escape(str(res.get('log', '')))}\n\n"
            f"[{GREEN}]Backend:[/{GREEN}] {rich_escape(str(res['backend']))} ({rich_escape(str(res['device']))})\n"
            f"[{GREEN}]Throughput:[/{GREEN}] {res['ms_per_step']} ms/step · {res['tokens_per_sec']:,.0f} tok/s\n"
            f"[{GREEN}]Loss:[/{GREEN}] {res['initial_loss']} → {res['final_loss']} · Job {rich_escape(str(res['job_id']))}",
            title="Ned Kelly 7M Local Smoke Passport",
            border_style=GREEN,
        )
    )


def handle_scratch(console: Console, client: FactoryClient) -> None:
    """Surface `scratch`: inspect pretraining templates & RunSpecs directly from `/api/factory/templates` & `/inspect`."""
    try:
        tpl_resp = client.templates()
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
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
        tbl.add_row(
            str(idx),
            rich_escape(str(t.get("id", ""))),
            rich_escape(str(t.get("title", ""))),
            rich_escape(str(t.get("size", ""))),
        )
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
                rich_escape(json.dumps(inspected, indent=2)[:2400]),
                title=f"RunSpec Inspection · {rich_escape(str(chosen['title']))}",
                border_style=GREEN,
            )
        )
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")


def handle_finetune(console: Console, client: FactoryClient) -> None:
    """Surface `finetune`: public Hugging Face preflight & local LoRA/Full-SFT preparation/execution."""
    repo = Prompt.ask("Public Hugging Face repo (org/model)", default="Qwen/Qwen2.5-0.5B").strip()
    console.print(f"[{BRASS}]Inspecting {rich_escape(repo)} via /api/factory/hf/preflight…[/{BRASS}]")
    try:
        res = client.preflight_hf(repo)
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
    tier = res.get("commercial_tier", "red")
    color = GREEN if tier == "green" else AMBER if tier == "amber" else RED
    mods = res.get("modalities") or ["text"]
    console.print(
        Panel(
            f"[bold {color}]{rich_escape(str(res.get('commercial_badge', res.get('error', 'Preflight'))))}[/bold {color}]\n"
            f"Modalities: {rich_escape(' + '.join(str(m) for m in mods))}\n"
            f"{rich_escape(str(res.get('summary', res.get('error', ''))))}\n"
            f"[dim]{rich_escape(str(res.get('commercial_guidance', '')))}[/dim]",
            title=f"HF Preflight · {rich_escape(repo)}",
            border_style=color,
        )
    )
    if res.get("status") != "supported":
        return

    posture = Prompt.ask("Run posture", choices=["commercial", "research"], default="commercial")
    method = Prompt.ask("Fine-tune method", choices=["lora", "full_sft"], default="lora")
    train_scope = (
        Prompt.ask(
            "Multimodal train scope",
            choices=["decoder_and_projector", "decoder_only", "all_towers"],
            default=str(res.get("default_train_scope") or "decoder_and_projector"),
        )
        if res.get("multimodal")
        else "decoder_only"
    )
    action = Prompt.ask("Action", choices=["prepare", "run", "back"], default="prepare")
    if action == "back":
        return
    try:
        out = client.local_hf_finetune(
            repo_id=repo,
            license_tag=str(res.get("license_tag") or "unknown"),
            posture=posture,
            method=method,
            modalities=[str(m) for m in mods],
            train_scope=train_scope,
            execute=(action == "run"),
        )
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
    if not out.get("ok"):
        console.print(f"[{RED}]Blocked: {rich_escape(str(out.get('error', 'fine-tune failed')))}[/{RED}]")
        return
    console.print(f"[{GREEN}]Saved job {rich_escape(str(out['job']['job_id']))}[/{GREEN}]")
    console.print(f"[dim]Command:[/dim] {rich_escape(' '.join(str(c) for c in out['command']))}")


def handle_pipelines(console: Console, client: FactoryClient) -> None:
    """Surface `pipelines`: lint and persist declarative `pipeline.yaml` packs."""
    path_str = Prompt.ask("Path to pipeline.yaml (Enter for starter pack)", default="").strip()
    if path_str:
        p = Path(path_str).expanduser()
        try:
            if not p.is_file():
                console.print(f"[{RED}]File not found: {rich_escape(str(p))}[/{RED}]")
                return
            size = p.stat().st_size
            if size > MAX_PIPELINE_FILE_BYTES:
                console.print(f"[{RED}]File too large ({size:,} bytes): {rich_escape(str(p))}[/{RED}]")
                return
            yaml_text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            console.print(f"[{RED}]Unable to read {rich_escape(str(p))}: {rich_escape(str(exc))}[/{RED}]")
            return
    else:
        yaml_text = DEFAULT_PIPELINE_YAML

    try:
        out = client.save_pipeline_yaml(yaml_text)
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
    if not out.get("ok"):
        field = rich_escape(str(out.get("field", "yaml")))
        err = rich_escape(str(out.get("error")))
        console.print(f"[{RED}]Validation error ({field}): {err}[/{RED}]")
        return
    console.print(
        Panel(
            f"[{GREEN}]Zero-RCE & SPDX checks passed.[/{GREEN}]\n"
            f"Pipeline ID: {rich_escape(str(out['pipeline']['pipeline_id']))}\n"
            f"Canonical JSONL: {rich_escape(str(out['canonical']['path']))}\n"
            f"SHA-256: {rich_escape(str(out['canonical']['sha256'])[:16])}…",
            title="Saved Local Pipeline",
            border_style=GREEN,
        )
    )


def handle_runs(console: Console, client: FactoryClient) -> None:
    """Surface `runs`: inspect local runs and Passports."""
    try:
        runs = client.list_runs()
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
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
        tbl.add_row(
            rich_escape(str(r["job_id"])),
            rich_escape(str(r["run_name"])),
            rich_escape(str(r["kind"])),
            rich_escape(str(r["status"])),
            rich_escape(str(r["updated_at"])[:19]),
        )
    console.print(tbl)
    console.print(
        Panel(
            rich_escape(json.dumps(runs[0].get("passport") or runs[0], indent=2)[:2000]),
            title=f"Latest Passport · {rich_escape(str(runs[0]['run_name']))}",
            border_style=BRASS,
        )
    )


def handle_inference(console: Console, client: FactoryClient) -> None:
    """Surface `inference`: inspect OpenShell / HPC deployment targets."""
    try:
        targets = client.get("/api/factory/hpc/targets")
    except FactoryApiError as exc:
        console.print(f"[{RED}]{rich_escape(str(exc))}[/{RED}]")
        return
    console.print(
        Panel(
            rich_escape(json.dumps(targets, indent=2)[:2000]),
            title="Inference & Sandboxed Deployment Targets",
            border_style=BRASS,
        )
    )


SURFACE_HANDLERS: dict[str, Callable[[Console, FactoryClient], None]] = {
    "local": handle_try,
    "scratch": handle_scratch,
    "finetune": handle_finetune,
    "inference": handle_inference,
    "pipelines": handle_pipelines,
    "runs": handle_runs,
}
