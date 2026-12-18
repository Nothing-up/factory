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


def test_textual_tui_interactive_workflows(client: FactoryClient) -> None:
    """Exercise hotkeys, form controls, non-blocking buttons, and Runs table in live Textual app."""
    from textual.widgets import DataTable, Input, Static, TabbedContent

    async def _run() -> None:
        app = build_textual_app(client)
        async with app.run_test(size=(120, 40)) as pilot:
            tabs = app.query_one("#factory-tabs", TabbedContent)
            assert tabs.active == "tab-local"

            # 1. Switch to Scratch via hotkey `2` and inspect RunSpec
            await pilot.press("2")
            await pilot.pause(0.1)
            assert tabs.active == "tab-scratch"
            await pilot.click("#btn-scratch-inspect")
            await pilot.pause(0.3)
            assert "Validated RunSpec" in str(app.query_one("#scratch-out", Static).render())

            # 2. Switch to Fine-tune via hotkey `3` and prepare local LoRA fine-tune
            await pilot.press("3")
            await pilot.pause(0.1)
            assert tabs.active == "tab-finetune"
            # the tab is active before its pane is laid out: retry the hit-test until the button is clickable, and
            # wait for the worker thread's answer rather than a fixed pause (macOS/Windows CI)
            # after the Scratch tab, the button can sit on the last row of a 40-row screen: bring it into view first
            app.query_one("#btn-ft-prepare").scroll_visible()
            await pilot.pause(0.1)
            assert await pilot.click("#btn-ft-prepare")
            # the prepare runs in a worker thread: wait for its answer rather than a fixed pause (macOS/Windows CI)
            for _ in range(100):
                if "Status: prepared" in str(app.query_one("#finetune-out", Static).render()):
                    break
                await pilot.pause(0.1)
            assert "Status: prepared" in str(app.query_one("#finetune-out", Static).render())

            # 3. Switch to Inference via hotkey `4` and generate OpenShell policy
            await pilot.press("4")
            await pilot.pause(0.1)
            assert tabs.active == "tab-inference"
            await pilot.click("#btn-inf-policy")
            await pilot.pause(0.1)
            assert "openshell sandbox run" in str(app.query_one("#inference-out", Static).render())

            # 4. Switch to Pipelines via hotkey `5` and lint & save starter YAML
            await pilot.press("5")
            await pilot.pause(0.1)
            assert tabs.active == "tab-pipelines"
            await pilot.click("#btn-pipe")
            await pilot.pause(0.3)
            assert "Zero-RCE & SPDX checks passed." in str(app.query_one("#pipe-out", Static).render())

            # 5. Switch to Runs via hotkey `6` and confirm saved jobs populate DataTable
            await pilot.press("6")
            await pilot.pause(0.1)
            assert tabs.active == "tab-runs"
            table = app.query_one("#runs-table", DataTable)
            assert table.row_count >= 1

    asyncio.run(_run())
