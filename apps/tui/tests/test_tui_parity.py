"""Contract parity tests guaranteeing the TUI stays in lockstep with Engine + Web/Desktop UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from nothingup.factory.client import FactoryClient
from rich.console import Console

from nothingup_tui.app import DEFAULT_PIPELINE_YAML, SURFACE_HANDLERS, render_dashboard


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FactoryClient:
    monkeypatch.setenv("NOTHINGUP_LOCAL", "1")
    monkeypatch.setenv("NOTHINGUP_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("NOTHINGUP_DESKTOP_DB", str(tmp_path / "factory.sqlite"))
    monkeypatch.delenv("NOTHINGUP_PG", raising=False)
    c = FactoryClient(local_mode=True)
    yield c
    c.close()


def test_tui_covers_every_engine_factory_surface(client: FactoryClient) -> None:
    """CI Parity Gate: fail immediately if the engine declares a Factory surface missing from the TUI."""
    caps = client.capabilities()
    engine_surfaces = set(caps["surface_ids"])
    tui_surfaces = set(SURFACE_HANDLERS.keys())
    missing = engine_surfaces - tui_surfaces
    assert not missing, f"TUI is missing handlers for engine Factory surfaces: {sorted(missing)}"


def test_dashboard_snapshot_renders_cleanly(client: FactoryClient) -> None:
    console = Console(record=True, width=120)
    state = render_dashboard(console, client)
    output = console.export_text()
    assert "Nothing Up" in output
    assert "Ned Kelly" in output
    assert state["capabilities"]["org"] == "Nothing-up"


def test_tui_shared_workflows_via_factory_client(client: FactoryClient) -> None:
    # 1. Pretraining templates & spec inspection
    templates = client.templates()["templates"]
    assert len(templates) >= 1
    inspected = client.inspect_spec(templates[0]["spec"])
    assert isinstance(inspected, dict)

    # 2. Controlled experiment planning + persistence
    exp = client.plan_experiment(axis="hull", ship="edith-70m", tokens="2B", cap_usd=5.0, save=True)
    assert exp["ok"] is True
    assert exp["job"]["kind"] == "experiment-plan"

    # 3. Declarative pipeline.yaml lint & save
    pipe = client.save_pipeline_yaml(DEFAULT_PIPELINE_YAML)
    assert pipe["ok"] is True
    assert len(client.list_pipelines()) == 1

    # 4. Local HF fine-tune prepare
    ft = client.local_hf_finetune(
        repo_id="Qwen/Qwen2.5-0.5B",
        license_tag="apache-2.0",
        posture="commercial",
        method="lora",
        execute=False,
    )
    assert ft["ok"] is True
    assert len(client.list_runs()) == 2
