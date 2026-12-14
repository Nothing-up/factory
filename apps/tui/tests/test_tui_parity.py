"""Contract parity tests guaranteeing Engine, Web/Desktop UI, and TUI stay in lockstep."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import pytest
from nothingup.factory.client import FactoryClient
from rich.console import Console
from textual.widgets import TabPane

from nothingup_tui.app import (
    DEFAULT_PIPELINE_YAML,
    SURFACE_HANDLERS,
    TEXTUAL_SURFACE_IDS,
    build_textual_app,
    render_dashboard,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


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
    """CI Parity Gate: fail if the engine declares a Factory surface missing from plain or Textual TUI."""
    caps = client.capabilities()
    engine_surfaces = list(caps["surface_ids"])
    missing_plain = set(engine_surfaces) - set(SURFACE_HANDLERS.keys())
    assert not missing_plain, f"Plain TUI is missing handlers for engine Factory surfaces: {sorted(missing_plain)}"
    assert list(TEXTUAL_SURFACE_IDS) == engine_surfaces, (
        f"Textual TUI tabs {list(TEXTUAL_SURFACE_IDS)} drifted from engine surfaces {engine_surfaces}"
    )


def test_textual_tui_renders_every_surface_tab_in_order(client: FactoryClient) -> None:
    """Mount the live Textual TUI headlessly and verify every engine surface has a matching TabPane."""
    caps = client.capabilities()
    expected_ids = [f"tab-{s['id']}" for s in caps["surfaces"]]

    async def _run() -> list[str]:
        app = build_textual_app(client)
        async with app.run_test(size=(120, 40)):
            panes = list(app.query(TabPane))
            return [str(p.id) for p in panes]

    actual_ids = asyncio.run(_run())
    assert actual_ids == expected_ids, f"Rendered Textual tabs {actual_ids} != expected {expected_ids}"


def test_web_and_desktop_factory_modes_match_engine_surfaces(client: FactoryClient) -> None:
    """Verify @nothingup/factory-ui factoryModes.ts stays in lockstep with Engine capabilities."""
    caps = client.capabilities()
    expected_web_modes = [sid for sid in caps["surface_ids"] if sid != "runs"]

    modes_ts = (REPO_ROOT / "packages/factory-ui/src/lib/factoryModes.ts").read_text(encoding="utf-8")
    actual_web_modes = re.findall(r"id:\s*'([^']+)'", modes_ts)
    assert actual_web_modes == expected_web_modes, (
        f"factoryModes.ts {actual_web_modes} drifted from engine surfaces {expected_web_modes}"
    )


def test_desktop_and_ui_brand_icons_present() -> None:
    """Verify the official Nothing Up ringed-star brand assets exist for Mac, PC, and FactoryShell."""
    required = [
        REPO_ROOT / "packages/factory-ui/src/assets/brand-mark.png",
        REPO_ROOT / "apps/desktop/public/favicon.png",
        REPO_ROOT / "apps/desktop/src-tauri/icons/32x32.png",
        REPO_ROOT / "apps/desktop/src-tauri/icons/128x128.png",
        REPO_ROOT / "apps/desktop/src-tauri/icons/128x128@2x.png",
        REPO_ROOT / "apps/desktop/src-tauri/icons/icon.png",
        REPO_ROOT / "apps/desktop/src-tauri/icons/icon.ico",
        REPO_ROOT / "apps/desktop/src-tauri/icons/icon.icns",
    ]
    for path in required:
        assert path.is_file() and path.stat().st_size > 500, f"Missing or tiny brand icon: {path}"
    shell_tsx = (REPO_ROOT / "packages/factory-ui/src/components/FactoryShell.tsx").read_text(encoding="utf-8")
    assert "brand-mark.png" in shell_tsx


def test_dashboard_snapshot_renders_cleanly(client: FactoryClient) -> None:
    console = Console(record=True, width=120)
    state = render_dashboard(console, client)
    output = console.export_text()
    assert "Nothing Up" in output
    assert "★" in output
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
