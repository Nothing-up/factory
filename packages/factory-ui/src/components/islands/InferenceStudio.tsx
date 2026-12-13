// OpenShell Inference Studio (/factory/inference):
// Every Nothing Up Factory inference package deploys inside an NVIDIA OpenShell sandbox
// (https://github.com/ai-openshell/openshell · https://docs.nvidia.com/openshell/) — deny-by-default isolation,
// brokered provider credentials, and signed Model Passports.

import { useMemo, useState } from 'react';
import '../../styles/bench.css';
import { Select } from '../ui/select';
import { withErrorBoundary } from '../IslandErrorBoundary';

type PackageTierId = 'edge' | 'sovereign' | 'airgap';
type ModelChoice = 'ned-kelly-7m' | 'edith-cowan-70m' | 'edith-cowan-0.5b' | 'custom-finetune';
type ServingEngine = 'vllm' | 'trt-llm' | 'llama-cpp' | 'mlx';
type PolicyProfile = 'airgap' | 'gateway' | 'tools';
type HostTarget = 'au-dc' | 'self-hosted' | 'local';

interface InferencePackageTier {
  id: PackageTierId;
  name: string;
  badge: string;
  price: string;
  models: string;
  runtime: string;
  isolation: string;
  blurb: string;
  defaultModel: ModelChoice;
  defaultEngine: ServingEngine;
  defaultPolicy: PolicyProfile;
  defaultTarget: HostTarget;
  gpuFlag: boolean;
}

const PACKAGES: readonly InferencePackageTier[] = [
  {
    id: 'edge',
    name: 'Edge & Tool Caller',
    badge: 'OpenShell · Local / Edge',
    price: '$0 local · from A$19/mo AU',
    models: 'Ned Kelly 7M · Edith Cowan 70M',
    runtime: 'llama.cpp / MLX inside OpenShell container',
    isolation: 'Deny-by-default sandbox · read-only weights · zero secret env',
    blurb: 'Deterministic tool routing and small-model serving inside a locked OpenShell sandbox on your own hardware or a light AU node.',
    defaultModel: 'edith-cowan-70m',
    defaultEngine: 'llama-cpp',
    defaultPolicy: 'tools',
    defaultTarget: 'local',
    gpuFlag: false,
  },
  {
    id: 'sovereign',
    name: 'Dedicated Sovereign Endpoint',
    badge: 'OpenShell · GPU Sandbox',
    price: 'from A$149/mo · Cohort 1 eligible',
    models: 'Edith Cowan 0.5B · 1B–7B custom runs',
    runtime: 'vLLM / TensorRT-LLM behind OpenShell Gateway',
    isolation: 'Kernel-isolated GPU sandbox · provider-brokered keys · Passport header',
    blurb: 'Dedicated Australian-hosted GPU inference wrapped in NVIDIA OpenShell so callers never touch raw weights, host disks, or upstream credentials.',
    defaultModel: 'edith-cowan-0.5b',
    defaultEngine: 'vllm',
    defaultPolicy: 'gateway',
    defaultTarget: 'au-dc',
    gpuFlag: true,
  },
  {
    id: 'airgap',
    name: 'Regulated & Air-Gapped Fleet',
    badge: 'OpenShell · Micro-VM',
    price: 'Custom · Sovereign DC / On-Prem',
    models: '7B–32B fine-tunes & multi-model fleets',
    runtime: 'Micro-VM / Kata OpenShell + TensorRT-LLM / vLLM',
    isolation: 'Zero external egress · strict filesystem jail · signed recall audit log',
    blurb: 'For health, legal, government, and enterprise deployments requiring zero outbound internet, hardware-enforced isolation, and Charter Article Three kill-switch controls.',
    defaultModel: 'custom-finetune',
    defaultEngine: 'trt-llm',
    defaultPolicy: 'airgap',
    defaultTarget: 'au-dc',
    gpuFlag: true,
  },
];

const MODEL_META: Record<ModelChoice, { label: string; image: string; weightsPath: string; vram: string }> = {
  'ned-kelly-7m': {
    label: 'Ned Kelly 7M (tool caller)',
    image: 'ghcr.io/nothing-up-my-sleeve/openshell-ned-kelly-7m:latest',
    weightsPath: '/weights/ned-kelly-7m.safetensors',
    vram: 'CPU / 1 GB VRAM',
  },
  'edith-cowan-70m': {
    label: 'Edith Cowan 70M (AU safety & reasoning)',
    image: 'ghcr.io/nothing-up-my-sleeve/openshell-edith-70m:latest',
    weightsPath: '/weights/edith-cowan-70m.safetensors',
    vram: 'CPU / 2 GB VRAM',
  },
  'edith-cowan-0.5b': {
    label: 'Edith Cowan 0.5B (flagship)',
    image: 'ghcr.io/nothing-up-my-sleeve/openshell-edith-0.5b:latest',
    weightsPath: '/weights/edith-cowan-0.5b.safetensors',
    vram: '4 GB VRAM (BF16)',
  },
  'custom-finetune': {
    label: 'Custom Factory Passport (70M–32B)',
    image: 'ghcr.io/nothing-up-my-sleeve/openshell-custom-runner:latest',
    weightsPath: '/weights/model.safetensors',
    vram: '8–80 GB VRAM',
  },
};

const ENGINE_META: Record<ServingEngine, { label: string; cmd: string; port: number }> = {
  vllm: { label: 'vLLM (NVIDIA CUDA)', cmd: 'vllm serve /weights --host 127.0.0.1 --port 8000', port: 8000 },
  'trt-llm': { label: 'TensorRT-LLM / NVIDIA NIM', cmd: 'trtllm-serve /weights --host 127.0.0.1 --port 8000', port: 8000 },
  'llama-cpp': { label: 'llama.cpp (CPU / Metal / CUDA)', cmd: 'llama-server -m /weights/model.gguf --host 127.0.0.1 --port 8000', port: 8000 },
  mlx: { label: 'MLX Server (Apple Silicon)', cmd: 'mlx_lm.server --model /weights --host 127.0.0.1 --port 8000', port: 8000 },
};

const POLICY_META: Record<PolicyProfile, { label: string; egress: string; summary: string }> = {
  airgap: {
    label: 'Strict Air-Gapped (zero egress)',
    egress: 'deny_all',
    summary: 'Zero outbound network sockets; only localhost OpenShell Gateway ingress permitted.',
  },
  gateway: {
    label: 'Gateway Only (brokered providers)',
    egress: 'gateway_providers_only',
    summary: 'Outbound traffic allowed strictly through OpenShell Gateway provider profiles; no raw keys in sandbox.',
  },
  tools: {
    label: 'Tool-Calling Sandbox (allowlisted endpoints)',
    egress: 'allowlist_only',
    summary: 'Sealed tool calls routed through OpenShell Supervisor against an explicit domain allowlist.',
  },
};

const TARGET_META: Record<HostTarget, { label: string; providerName: string }> = {
  'au-dc': { label: 'AU Sovereign Data Centre (Cohort 1 / Partner DC)', providerName: 'nothingup-au-sovereign' },
  'self-hosted': { label: 'Self-Hosted GPU Box (SSH / On-Prem)', providerName: 'local-gpu-box' },
  local: { label: 'Local Workstation (Mac / Linux)', providerName: 'local-workstation' },
};

const OPENSHELL_DOCS = 'https://docs.nvidia.com/openshell/';
const OPENSHELL_REPO = 'https://github.com/ai-openshell/openshell';

function buildPolicyYaml(
  tier: InferencePackageTier,
  model: ModelChoice,
  engine: ServingEngine,
  policy: PolicyProfile,
  target: HostTarget,
): string {
  const m = MODEL_META[model];
  const e = ENGINE_META[engine];
  const p = POLICY_META[policy];
  const t = TARGET_META[target];
  const isolation = tier.id === 'airgap' ? 'microvm' : 'container';

  return [
    '# Nothing Up Factory — NVIDIA OpenShell Inference Package',
    '# Mandatory runtime: NVIDIA OpenShell (https://github.com/ai-openshell/openshell)',
    'apiVersion: openshell.nvidia.com/v1alpha1',
    'kind: SandboxPolicy',
    'metadata:',
    `  name: nothingup-${model}-${tier.id}`,
    '  labels:',
    '    factory.nothingup.org/runtime: nvidia-openshell',
    `    factory.nothingup.org/package: ${tier.id}`,
    `    factory.nothingup.org/target: ${target}`,
    'spec:',
    `  isolation: ${isolation}`,
    `  gpu: ${tier.gpuFlag || engine === 'vllm' || engine === 'trt-llm'}`,
    '  workload:',
    `    image: ${m.image}`,
    `    command: "${e.cmd}"`,
    `    listen: "127.0.0.1:${e.port}"`,
    '  filesystem:',
    '    default: deny',
    '    readOnly:',
    '      - /weights',
    '      - /passport/model-passport.json',
    '    readWrite:',
    '      - /tmp/kv-cache',
    '  network:',
    '    default: deny',
    `    mode: ${p.egress}`,
    `    gatewayProvider: ${t.providerName}`,
    '    injectCredentialsInSandbox: false',
    '  provenance:',
    `    weights: ${m.weightsPath}`,
    '    requireSignedPassport: true',
    '    charterKillSwitch: article-3',
  ].join('\n');
}

function buildCliSnippet(
  tier: InferencePackageTier,
  model: ModelChoice,
  engine: ServingEngine,
  target: HostTarget,
): string {
  const m = MODEL_META[model];
  const t = TARGET_META[target];
  const needsGpu = tier.gpuFlag || engine === 'vllm' || engine === 'trt-llm';
  const sandboxName = `nothingup-${model.replace(/\./g, '-')}`;

  return [
    '# 1. Register the inference provider in OpenShell (secrets stay in Gateway, never in the sandbox)',
    `openshell provider create --name ${t.providerName} --type openai-compatible`,
    '',
    '# 2. Launch the model inside a deny-by-default NVIDIA OpenShell sandbox',
    `openshell sandbox create \\`,
    `  --name ${sandboxName} \\`,
    `  --from ${m.image} \\`,
    ...(needsGpu ? ['  --gpu \\'] : []),
    `  --provider ${t.providerName} \\`,
    '  --policy ./openshell-policy.yaml',
    '',
    '# 3. Verify sandbox isolation and inspect the signed Model Passport',
    `openshell sandbox status ${sandboxName}`,
  ].join('\n');
}

function InferenceStudio() {
  const [tierId, setTierId] = useState<PackageTierId>('sovereign');
  const [model, setModel] = useState<ModelChoice>('edith-cowan-0.5b');
  const [engine, setEngine] = useState<ServingEngine>('vllm');
  const [policy, setPolicy] = useState<PolicyProfile>('gateway');
  const [target, setTarget] = useState<HostTarget>('au-dc');
  const [copied, setCopied] = useState<'yaml' | 'cli' | null>(null);

  const tier = PACKAGES.find((p) => p.id === tierId) ?? PACKAGES[1];

  const selectTier = (next: InferencePackageTier) => {
    setTierId(next.id);
    setModel(next.defaultModel);
    setEngine(next.defaultEngine);
    setPolicy(next.defaultPolicy);
    setTarget(next.defaultTarget);
  };

  const policyYaml = useMemo(
    () => buildPolicyYaml(tier, model, engine, policy, target),
    [tier, model, engine, policy, target],
  );
  const cliSnippet = useMemo(
    () => buildCliSnippet(tier, model, engine, target),
    [tier, model, engine, target],
  );

  const copyText = (kind: 'yaml' | 'cli', text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopied(kind);
    window.setTimeout(() => setCopied((prev) => (prev === kind ? null : prev)), 2500);
  };

  const downloadPolicy = () => {
    const blob = new Blob([policyYaml + '\n'], { type: 'text/yaml;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `openshell-${model}-${tier.id}.yaml`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bench try-shell">
      <header className="bench-head try-head">
        <div className="try-head-top">
          <div className="bench-kicker">The Factory · Sandboxed Inference Packages</div>
          <div className="try-hw-pill">
            <span className="try-hw-dot">●</span>
            <span>NVIDIA OpenShell Required · Deny-by-Default</span>
          </div>
        </div>
        <h1>Deploy verified models inside NVIDIA OpenShell</h1>
        <p>
          Every Factory inference package ships wrapped in{' '}
          <a href={OPENSHELL_REPO} target="_blank" rel="noreferrer" style={{ color: 'var(--accent)' }}>
            NVIDIA OpenShell
          </a>
          —an open-source, policy-enforced sandbox runtime (CNCF Sandbox). No bare unsandboxed endpoints: filesystem,
          syscalls, outbound network, and credentials are enforced deterministically outside the model.
        </p>
      </header>

      {/* Mandatory OpenShell Guardrail Summary */}
      <section className="bench-step" style={{ marginTop: 8 }}>
        <div className="bench-kicker" style={{ marginBottom: 6 }}>
          Why NVIDIA OpenShell is Mandatory on All Factory Inference Packages
        </div>
        <div className="bench-classes try-download-grid">
          <div className="bench-class" style={{ cursor: 'default' }}>
            <div className="bench-class-top">
              <strong>Deny-by-Default Isolation</strong>
              <b className="bench-badge">Kernel / Micro-VM</b>
            </div>
            <span>Zero host filesystem writes, zero arbitrary shell egress</span>
            <em>
              Model weights and the signed Passport mount read-only; outbound network sockets stay closed unless an
              explicit OpenShell policy allows them.
            </em>
          </div>

          <div className="bench-class" style={{ cursor: 'default' }}>
            <div className="bench-class-top">
              <strong>Zero Raw Secrets in Runtime</strong>
              <b className="bench-badge">openshell provider</b>
            </div>
            <span>Gateway &amp; Supervisor broker every credential</span>
            <em>
              API keys and upstream tokens never enter the inference container or calling agent—OpenShell injects auth
              strictly at policy-approved endpoints.
            </em>
          </div>

          <div className="bench-class" style={{ cursor: 'default' }}>
            <div className="bench-class-top">
              <strong>Passport &amp; Charter Kill-Switch</strong>
              <b className="bench-badge">Article Three</b>
            </div>
            <span>SHA-256 provenance sealed with every deployment</span>
            <em>
              Every OpenShell inference bundle verifies its signed Model Passport on boot and supports verifiable
              recall under Nothing Up Charter Article Three.
            </em>
          </div>
        </div>
      </section>

      {/* Step 1: Package Tiers */}
      <section className="bench-step" style={{ marginTop: 22 }}>
        <div className="bench-kicker" style={{ marginBottom: 6 }}>
          Step 1 · Select an OpenShell Inference Package
        </div>
        <h2>Choose a deployment package</h2>
        <div className="bench-classes try-download-grid">
          {PACKAGES.map((pkg) => {
            const selected = pkg.id === tier.id;
            return (
              <button
                key={pkg.id}
                type="button"
                className="bench-class"
                aria-pressed={selected}
                onClick={() => selectTier(pkg)}
                style={{ textAlign: 'left', display: 'flex', flexDirection: 'column', gap: 8 }}
              >
                <div className="bench-class-top">
                  <strong>{pkg.name}</strong>
                  <b className="bench-badge">{pkg.badge}</b>
                </div>
                <span style={{ color: 'var(--accent)', fontWeight: 600 }}>{pkg.price}</span>
                <span>{pkg.models}</span>
                <span>{pkg.runtime}</span>
                <em>{pkg.blurb}</em>
              </button>
            );
          })}
        </div>
      </section>

      {/* Step 2: Configure Runtime & Policy */}
      <section className="bench-step" style={{ marginTop: 22 }}>
        <div className="bench-kicker" style={{ marginBottom: 6 }}>
          Step 2 · Configure Sandbox Policy &amp; Serving Runtime
        </div>
        <h2>{tier.name} — OpenShell Configuration</h2>
        <p className="said">
          {POLICY_META[policy].summary} · Hardware profile: <b>{MODEL_META[model].vram}</b>.
        </p>

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
            gap: 12,
            marginTop: 12,
          }}
        >
          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12, color: 'var(--muted)' }}>
            Model / Signed Passport
            <Select aria-label="Model choice" value={model} onChange={(e) => setModel(e.target.value as ModelChoice)}>
              {Object.entries(MODEL_META).map(([k, v]) => (
                <option key={k} value={k}>{v.label}</option>
              ))}
            </Select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12, color: 'var(--muted)' }}>
            Serving Engine (inside OpenShell)
            <Select aria-label="Serving engine" value={engine} onChange={(e) => setEngine(e.target.value as ServingEngine)}>
              {Object.entries(ENGINE_META).map(([k, v]) => (
                <option key={k} value={k}>{v.label}</option>
              ))}
            </Select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12, color: 'var(--muted)' }}>
            OpenShell Network Policy
            <Select aria-label="OpenShell policy" value={policy} onChange={(e) => setPolicy(e.target.value as PolicyProfile)}>
              {Object.entries(POLICY_META).map(([k, v]) => (
                <option key={k} value={k}>{v.label}</option>
              ))}
            </Select>
          </label>

          <label style={{ display: 'flex', flexDirection: 'column', gap: 6, fontSize: 12, color: 'var(--muted)' }}>
            Deployment Target
            <Select aria-label="Deployment target" value={target} onChange={(e) => setTarget(e.target.value as HostTarget)}>
              {Object.entries(TARGET_META).map(([k, v]) => (
                <option key={k} value={k}>{v.label}</option>
              ))}
            </Select>
          </label>
        </div>

        {/* Step 3: Live OpenShell Manifest + CLI */}
        <div
          style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))',
            gap: 14,
            marginTop: 18,
          }}
        >
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <strong style={{ fontSize: 12.5, color: 'var(--vellum)' }}>openshell-policy.yaml</strong>
              <div style={{ display: 'flex', gap: 6 }}>
                <button type="button" className="bench-tool" onClick={() => copyText('yaml', policyYaml)}>
                  {copied === 'yaml' ? 'Copied YAML ✓' : 'Copy YAML'}
                </button>
                <button type="button" className="bench-tool" onClick={downloadPolicy}>
                  Download .yaml ↓
                </button>
              </div>
            </div>
            <pre
              data-testid="openshell-policy-yaml"
              style={{
                margin: 0,
                padding: 14,
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-carve)',
                background: 'var(--bg)',
                color: 'var(--cream-2)',
                fontFamily: 'var(--mono)',
                fontSize: 11.5,
                lineHeight: 1.5,
                overflowX: 'auto',
              }}
            >
              {policyYaml}
            </pre>
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
              <strong style={{ fontSize: 12.5, color: 'var(--vellum)' }}>NVIDIA OpenShell CLI Launch</strong>
              <button type="button" className="bench-tool" onClick={() => copyText('cli', cliSnippet)}>
                {copied === 'cli' ? 'Copied CLI ✓' : 'Copy CLI'}
              </button>
            </div>
            <pre
              data-testid="openshell-cli"
              style={{
                margin: 0,
                padding: 14,
                border: '1px solid var(--line)',
                borderRadius: 'var(--r-carve)',
                background: 'var(--bg)',
                color: 'var(--cream-2)',
                fontFamily: 'var(--mono)',
                fontSize: 11.5,
                lineHeight: 1.5,
                overflowX: 'auto',
              }}
            >
              {cliSnippet}
            </pre>
          </div>
        </div>
      </section>

      {/* Sovereign Hosting & Docs Bridge */}
      <section className="try-scale-bridge">
        <div>
          <strong style={{ color: '#fff8ec', fontSize: 16, display: 'block', marginBottom: 4 }}>
            Deploy on Australian sovereign GPUs or host your own OpenShell cluster
          </strong>
          <span style={{ color: '#a8977a', fontSize: 13 }}>
            Cohort 1 startups receive A$500/mo in sovereign GPU credits (0% equity); Australian data centres can host
            OpenShell inference nodes via Compute Partners.
          </span>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <a href="/universities" className="bench-sail" style={{ textDecoration: 'none' }}>
            Cohort 1 Startups →
          </a>
          <a href="/partners/compute" className="bench-tool" style={{ textDecoration: 'none' }}>
            Data Centre Partners →
          </a>
          <a href={OPENSHELL_DOCS} target="_blank" rel="noreferrer" className="bench-tool" style={{ textDecoration: 'none' }}>
            NVIDIA OpenShell Docs ↗
          </a>
        </div>
      </section>
    </div>
  );
}

export default withErrorBoundary(InferenceStudio, 'InferenceStudio');
