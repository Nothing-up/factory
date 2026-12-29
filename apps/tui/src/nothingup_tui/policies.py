"""Starter templates and canonical OpenShell SandboxPolicy YAML renderer for Nothing Up Factory TUI."""

from __future__ import annotations

import json
import re
from contextlib import suppress

from nothingup.factory.client import FactoryClient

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

DEFAULT_FINETUNE_CORPUS = (
    "Nothing Up Factory builds verifiable small language models with audited Library manifests "
    "and signed Model Passports.\n\n"
    "Every local run records hardware telemetry, dataset hashes, and training loss in SQLite."
)

_SAFE_MODEL_RE = re.compile(r"[^A-Za-z0-9._:/@-]+")


def _sanitize_model_name(raw: str) -> str:
    """Strip control characters/newlines and unsafe shell/YAML characters from a model identifier."""
    single_line = " ".join(str(raw).splitlines()).strip()
    cleaned = _SAFE_MODEL_RE.sub("-", single_line).strip("-./:")
    return cleaned[:128] or "ned-kelly-7m"


def openshell_policy_yaml(model_name: str, posture: str, client: FactoryClient | None = None) -> str:
    """Render canonical NVIDIA OpenShell `SandboxPolicy` YAML via the engine API (with offline fallback)."""
    safe_name = _sanitize_model_name(model_name)
    canonical_posture = "airgapped" if posture in ("deny-by-default", "airgapped") else "developer"
    if client is not None and hasattr(client, "openshell_policy"):
        with suppress(Exception):
            res = client.openshell_policy(model=safe_name, posture=canonical_posture)
            if isinstance(res, dict) and res.get("yaml"):
                return str(res["yaml"])
    network_mode = "deny_all" if canonical_posture == "airgapped" else "allowlist"
    egress = "[]" if canonical_posture == "airgapped" else "\n      - localhost:*"
    slug = "".join(c if c.isalnum() or c == "-" else "-" for c in safe_name.lower()).strip("-") or "model"
    # JSON double-quoted strings are valid YAML double-quoted scalars, preventing YAML injection.
    quoted_model = json.dumps(safe_name)
    return (
        "apiVersion: openshell.nvidia.com/v1alpha1\n"
        "kind: SandboxPolicy\n"
        "metadata:\n"
        f"  name: nothingup-{slug}-{canonical_posture}\n"
        "spec:\n"
        f"  model: {quoted_model}\n"
        f"  posture: {canonical_posture}\n"
        "  filesystem:\n"
        "    readOnly:\n"
        "      - /weights\n"
        "      - /passport/model-passport.json\n"
        "    writable:\n"
        "      - /tmp/sandbox\n"
        "  network:\n"
        f"    mode: {network_mode}\n"
        f"    allowEgress: {egress}\n"
        "  credentials:\n"
        "    brokeredOnly: true\n"
        "    mountEnvSecrets: false\n"
        "  audit:\n"
        "    requirePassportHash: true\n"
        "    logFormat: jsonl\n\n"
        "# Launch command:\n"
        f"# openshell sandbox run --policy openshell-policy.yaml -- nothingup infer {safe_name}\n"
    )
