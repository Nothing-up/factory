"""Rich plain-terminal dashboard and interactive surface handlers (`nothingup-tui --plain`)."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nothingup.factory.client import FactoryApiError, FactoryClient
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from nothingup_tui.policies import DEFAULT_PIPELINE_YAML
from nothingup_tui.theme import AMBER, BRAND_EMBLEM_LINES, BRASS, CREAM, GREEN, RED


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
    """Surface `local`: local Ned Kelly 7M smoke training on Apple Silicon MLX or PC PyTorch."""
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
    ship = Prompt.ask("Ship class", choices=["ned-7m", "edith-70m", "emery-500m"], default="edith-70m")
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
    mods = res.get("modalities") or ["text"]
    console.print(
        Panel(
            f"[bold {color}]{res.get('commercial_badge', res.get('error', 'Preflight'))}[/bold {color}]\n"
            f"Modalities: {' + '.join(str(m) for m in mods)}\n"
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
    out = client.local_hf_finetune(
        repo_id=repo,
        license_tag=str(res.get("license_tag") or "unknown"),
        posture=posture,
        method=method,
        modalities=[str(m) for m in mods],
        train_scope=train_scope,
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


SURFACE_HANDLERS: dict[str, Callable[[Console, FactoryClient], None]] = {
    "local": handle_try,
    "experiments": handle_experiments,
    "scratch": handle_scratch,
    "finetune": handle_finetune,
    "inference": handle_inference,
    "pipelines": handle_pipelines,
    "runs": handle_runs,
}
