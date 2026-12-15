// Train From Scratch — Simple Mode (15 December 2026):
//   1. Continuous 100M -> 7B log slider with research-backed default hull & auto tokeniser
//      (read-only in Simple, with 1-click "Override in Advanced" handoff).
//   2. Capability purposes + optional domain tags + Commercial/Research licence posture.
//   3. Pragmatic world-leader-competitive tokens/param selector + dynamic Postgres Library matcher
//      (5 wings -> 5 rooms -> bookcases) that trims/samples surplus wings for small models and
//      surfaces Library population coverage honestly for larger models without blocking training.
//   4. 3-stage context curriculum (2k -> 4k -> 8k), continuous Economy/Balanced/Express quote & Sail.

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';
import type { ContentPipelineRecord, PipelineTemplate } from './PipelinesStudio';
import { Select } from '../ui/select';
import '../../styles/bench.css';
import {
  formatDuration,
  formatTokenCount,
  formatUsd,
  formatWeightCount,
  postureBadge,
  type ComposeReply,
  type ComputeTierKey,
  type CreditsInfo,
  type EligibilityReply,
  type JobRow,
  type JobsReply,
  type LicenceKey,
  type QuotaApiReply,
  type RegisterReply,
} from '../../lib/beginnerBenchModel';
import { readFactoryDraft, writeFactoryDraft } from '../../lib/factoryDraft';
import {
  allocateLibrary,
  buildSimpleScratchSpec,
  CAPABILITY_PURPOSES,
  competitiveTokenBudgets,
  computeContinuousScratchQuotes,
  controlTokensFor,
  DOMAIN_TAGS,
  formatParamSize,
  OFFLINE_LIBRARY_TREE,
  paramsToSlider,
  SIZE_SNAP_STOPS,
  sliderToParams,
  synthesizeHull,
  WING_KEYS,
  type BookcaseAllocation,
  type LibraryTreePayload,
  type TokenRegimeKey,
  type WingAllocation,
  type WingKey,
} from '../../lib/scratchPlannerModel';

export interface SimpleScratchBenchProps {
  onSwitchToAdvanced?: () => void;
}

function bookcaseStateBadge(bc: BookcaseAllocation): { text: string; cls: string } {
  if (bc.isExcluded) return { text: 'Excluded', cls: 'ss-pill-muted' };
  if (bc.state === 'empty') return { text: 'Populating', cls: 'ss-pill-muted' };
  if (bc.state === 'included') return { text: `1.0× · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-ok' };
  if (bc.state === 'sampled') {
    const pct = Math.max(1, Math.round(bc.sampleFrac * 100));
    return {
      text: `Sampled ${formatTokenCount(bc.allocatedTokens)} (${pct}%)`,
      cls: 'ss-pill-trim',
    };
  }
  if (bc.state === 'repeated') {
    return { text: `${bc.passes.toFixed(1)}× pass · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-ok' };
  }
  if (bc.state === 'capped_4x') {
    return { text: `4.0× cap · ${formatTokenCount(bc.allocatedTokens)}`, cls: 'ss-pill-warn' };
  }
  return { text: 'Held in reserve', cls: 'ss-pill-muted' };
}

function wingStatusBadge(w: WingAllocation): { text: string; cls: string } {
  if (!w.selected) return { text: 'Off', cls: 'ss-pill-muted' };
  if (w.status === 'trimmed') return { text: 'Auto-trimmed to fit', cls: 'ss-pill-trim' };
  if (w.status === 'balanced') {
    return {
      text: w.effectivePasses > 1.02 ? `Balanced · ${w.effectivePasses.toFixed(1)}× pass` : 'Balanced · 1.0×',
      cls: 'ss-pill-ok',
    };
  }
  return { text: `4× cap · ${formatTokenCount(w.gapTokens)} gap`, cls: 'ss-pill-warn' };
}

function formatMemory(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${Math.round(mb)} MB`;
}

export default function SimpleScratchBench({ onSwitchToAdvanced }: SimpleScratchBenchProps = {}) {
  const [targetParams, setTargetParams] = useState<number>(500_000_000);
  const [licence, setLicence] = useState<LicenceKey>('commercial');
  const [purposes, setPurposes] = useState<string[]>(['general-assistant']);
  const [domainTags, setDomainTags] = useState<string[]>([]);
  const [enableToolCalling, setEnableToolCalling] = useState<boolean>(true);
  const [enableReasoning, setEnableReasoning] = useState<boolean>(true);
  const [tokenRegime, setTokenRegime] = useState<TokenRegimeKey>('competitive');
  const [customTpp, setCustomTpp] = useState<number>(200);
  const [selectedWings, setSelectedWings] = useState<WingKey[]>([...WING_KEYS]);
  const [pinnedBookcases, setPinnedBookcases] = useState<string[]>([]);
  const [excludedBookcases, setExcludedBookcases] = useState<string[]>([]);
  const [openWing, setOpenWing] = useState<WingKey | ''>('english');
  const [computeTier, setComputeTier] = useState<ComputeTierKey>('balanced');
  const [name, setName] = useState<string>('');
  const [showLicences, setShowLicences] = useState(false);

  // Live Postgres tree + licence details + user packs
  const [liveTree, setLiveTree] = useState<LibraryTreePayload | null>(null);
  const [loadingTree, setLoadingTree] = useState(true);
  const [eligibility, setEligibility] = useState<EligibilityReply | null>(null);
  const [availableUserPacks, setAvailableUserPacks] = useState<ContentPipelineRecord[]>([]);
  const [selectedUserPacks, setSelectedUserPacks] = useState<string[]>([]);
  const [pipelineTemplates, setPipelineTemplates] = useState<PipelineTemplate[]>([]);
  const [pipelinesNeedLogin, setPipelinesNeedLogin] = useState(false);
  const [showQuickPipeline, setShowQuickPipeline] = useState(false);
  const [quickTemplateId, setQuickTemplateId] = useState('us-healthcare');
  const [quickPackName, setQuickPackName] = useState('US Healthcare & Clinical Pack');
  const [quickUploadFile, setQuickUploadFile] = useState<File | null>(null);
  const [quickBusy, setQuickBusy] = useState(false);
  const [quickNotice, setQuickNotice] = useState<{ ok: boolean; text: string } | null>(null);

  // Preflight, credits & jobs
  const [compose, setCompose] = useState<ComposeReply | null>(null);
  const [composing, setComposing] = useState(false);
  const [liveQuota, setLiveQuota] = useState<QuotaApiReply | null>(null);
  const [sailing, setSailing] = useState(false);
  const [sailed, setSailed] = useState<RegisterReply | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobRow[] | null>(null);
  const [queued, setQueued] = useState<{ queued?: number; at_sea?: number } | null>(null);

  // Restore saved draft state on mount
  useEffect(() => {
    const draft = readFactoryDraft();
    if (draft.scratchTargetParams && draft.scratchTargetParams >= 100_000_000) {
      setTargetParams(draft.scratchTargetParams);
    }
    if (draft.licence === 'commercial' || draft.licence === 'research') {
      setLicence(draft.licence);
    }
    if (draft.scratchPurposes && draft.scratchPurposes.length > 0) {
      setPurposes(draft.scratchPurposes);
    }
    if (draft.scratchDomainTags) {
      setDomainTags(draft.scratchDomainTags);
    }
    if (typeof draft.scratchToolCalling === 'boolean') {
      setEnableToolCalling(draft.scratchToolCalling);
    }
    if (typeof draft.scratchReasoning === 'boolean') {
      setEnableReasoning(draft.scratchReasoning);
    }
    if (draft.scratchTokenRegime) {
      setTokenRegime(draft.scratchTokenRegime);
    }
    if (draft.shipName) {
      setName(draft.shipName);
    }
  }, []);

  // Load live Postgres 5x5xbookcase Library tree
  useEffect(() => {
    let alive = true;
    setLoadingTree(true);
    fetch('/api/library/tree')
      .then((r) => (r.ok ? (r.json() as Promise<LibraryTreePayload>) : null))
      .then((data) => {
        if (alive && data && Array.isArray(data.wings) && data.wings.length > 0) {
          setLiveTree(data);
        }
      })
      .catch(() => {
        // offline fallback
      })
      .finally(() => {
        if (alive) setLoadingTree(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  // Load Postgres licence group nuances
  useEffect(() => {
    let alive = true;
    const qs = new URLSearchParams({ model_class: 'on-premise', licence });
    fetch(`/api/factory/library-eligibility?${qs.toString()}`)
      .then((r) => (r.ok ? (r.json() as Promise<EligibilityReply>) : null))
      .then((data) => {
        if (alive && data && !data.error) setEligibility(data);
      })
      .catch(() => {
        /* optional */
      });
    return () => {
      alive = false;
    };
  }, [licence]);

  const loadQuota = useCallback(async () => {
    try {
      const res = await fetch('/api/settings/training_quota');
      if (!res.ok) return;
      const data = (await res.json()) as QuotaApiReply;
      if (data?.username) setLiveQuota(data);
    } catch {
      /* visitor / offline */
    }
  }, []);

  const loadJobs = useCallback(async () => {
    try {
      const res = await fetch('/api/factory/jobs');
      if (!res.ok) {
        setJobs(null);
        return;
      }
      const data = (await res.json()) as JobsReply;
      setJobs(data.jobs ?? []);
      setQueued(data.queue ?? null);
    } catch {
      setJobs(null);
    }
  }, []);

  const loadPipelines = useCallback(async () => {
    try {
      const [catRes, listRes] = await Promise.all([
        fetch('/api/factory/pipelines/catalogue'),
        fetch('/api/factory/pipelines'),
      ]);
      let sharedList: ContentPipelineRecord[] = [];
      if (catRes.ok) {
        const cat = (await catRes.json()) as {
          templates?: PipelineTemplate[];
          shared_packs?: ContentPipelineRecord[];
        };
        setPipelineTemplates(cat.templates ?? []);
        sharedList = cat.shared_packs ?? [];
      }
      if (listRes.ok) {
        const lp = (await listRes.json()) as {
          mine?: ContentPipelineRecord[];
          shared?: ContentPipelineRecord[];
          login?: boolean;
        };
        setPipelinesNeedLogin(Boolean(lp.login));
        const byId = new Map<string, ContentPipelineRecord>();
        for (const p of lp.mine ?? []) byId.set(p.pipeline_id, p);
        for (const p of lp.shared ?? sharedList) {
          if (!byId.has(p.pipeline_id)) byId.set(p.pipeline_id, p);
        }
        setAvailableUserPacks(Array.from(byId.values()));
      } else {
        setPipelinesNeedLogin(true);
        setAvailableUserPacks(sharedList);
      }
    } catch {
      /* offline */
    }
  }, []);

  useEffect(() => {
    void loadQuota();
    void loadJobs();
    void loadPipelines();
  }, [loadQuota, loadJobs, loadPipelines]);

  // Synthesize opinionated hull & auto tokeniser from the 100M -> 7B slider
  const hull = useMemo(() => synthesizeHull(targetParams), [targetParams]);
  const regimes = useMemo(() => competitiveTokenBudgets(hull.actualParams), [hull.actualParams]);

  const targetTokens = useMemo(() => {
    if (tokenRegime === 'custom') {
      return Math.max(500_000_000, Math.round((hull.actualParams * customTpp) / 1e8) * 1e8);
    }
    return regimes[tokenRegime].tokens;
  }, [customTpp, hull.actualParams, regimes, tokenRegime]);

  const effectiveTpp = Math.round(targetTokens / Math.max(1, hull.actualParams));

  // Dynamic hierarchical Library allocation over Postgres 5x5xbookcase tree
  const activeTree = liveTree ?? OFFLINE_LIBRARY_TREE;
  const activeControlTokens = useMemo(
    () => controlTokensFor('nothingup-qwen3', { toolCalling: enableToolCalling, reasoning: enableReasoning }),
    [enableReasoning, enableToolCalling],
  );
  const plan = useMemo(
    () =>
      allocateLibrary(activeTree, {
        targetTokens,
        licence,
        purposes,
        domainTags,
        selectedWings,
        pinnedBookcases,
        excludedBookcases,
        toolCalling: enableToolCalling,
        reasoning: enableReasoning,
      }),
    [activeTree, domainTags, enableReasoning, enableToolCalling, excludedBookcases, licence, pinnedBookcases, purposes, selectedWings, targetTokens],
  );

  // Continuous compute quotes
  const quotes = useMemo(
    () => computeContinuousScratchQuotes(hull.actualParams, targetTokens, computeTier),
    [computeTier, hull.actualParams, targetTokens],
  );
  const selectedQuote = quotes.selected_quote;
  const customerPrice = compose?.describe?.quotes?.tiers?.find((t) => t.id === selectedQuote.id)?.price;

  const shardedSelectedUserPacks = useMemo(
    () =>
      selectedUserPacks.filter((pid) => {
        const found = availableUserPacks.find((p) => p.pipeline_id === pid);
        if (!found) return true;
        if (found.status !== 'sharded') return false;
        if (licence === 'commercial' && !found.commercial_allowed) return false;
        return true;
      }),
    [availableUserPacks, licence, selectedUserPacks],
  );

  const builtSpec = useMemo(
    () =>
      buildSimpleScratchSpec({
        name,
        hull,
        targetTokens,
        licence,
        purposes,
        domainTags,
        toolCalling: enableToolCalling,
        reasoning: enableReasoning,
        plan,
        selectedQuote,
        userPacks: shardedSelectedUserPacks,
      }),
    [domainTags, enableReasoning, enableToolCalling, hull, licence, name, plan, purposes, selectedQuote, shardedSelectedUserPacks, targetTokens],
  );

  // Keep FactoryDraft synchronized so flipping Simple -> Advanced preserves everything
  useEffect(() => {
    writeFactoryDraft({
      licence,
      shipName: name,
      scratchTargetParams: targetParams,
      scratchTargetTokens: targetTokens,
      scratchTokenRegime: tokenRegime,
      scratchPurposes: purposes,
      scratchDomainTags: domainTags,
      scratchToolCalling: enableToolCalling,
      scratchReasoning: enableReasoning,
      scratchSpec: builtSpec,
    });
  }, [builtSpec, domainTags, enableReasoning, enableToolCalling, licence, name, purposes, targetParams, targetTokens, tokenRegime]);

  // Debounced server preflight compose (gracefully falls back to local quotes if remote server predates continuous params)
  const composePayload = useMemo(
    () => ({
      target_params: targetParams,
      target_tokens: targetTokens,
      token_regime: tokenRegime,
      purposes,
      domain_tags: domainTags,
      tool_calling: enableToolCalling,
      reasoning: enableReasoning,
      control_token_standard: 'nothingup-qwen3',
      licence,
      compute_tier: computeTier,
      from_scratch: true,
      name: name.trim() || `${hull.model.preset}-scratch`,
      shares: plan.shares,
      library_plan: {
        shares: plan.shares,
        target_tokens: targetTokens,
        allocated_tokens: plan.allocatedTokens,
        bookcases: plan.bookcases,
      },
      ...(shardedSelectedUserPacks.length > 0 ? { user_packs: shardedSelectedUserPacks } : {}),
      mode: 'intermediate',
    }),
    [computeTier, domainTags, enableReasoning, enableToolCalling, hull.model.preset, licence, name, plan.allocatedTokens, plan.bookcases, plan.shares, purposes, shardedSelectedUserPacks, targetParams, targetTokens, tokenRegime],
  );

  useEffect(() => {
    let alive = true;
    const timer = window.setTimeout(() => {
      setComposing(true);
      fetch('/api/factory/compose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(composePayload),
      })
        .then(async (r) => {
          const txt = await r.text();
          if (!r.ok || !txt) return null;
          try {
            return JSON.parse(txt) as ComposeReply;
          } catch {
            return null;
          }
        })
        .then((data) => {
          if (alive && data && data.valid !== false) {
            setCompose(data);
          } else if (alive) {
            setCompose(null);
          }
        })
        .catch(() => {
          if (alive) setCompose(null);
        })
        .finally(() => {
          if (alive) setComposing(false);
        });
    }, 200);
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [composePayload]);

  // Credits resolution
  const credits: CreditsInfo = useMemo(() => {
    const reqUsd = selectedQuote.total_usd;
    if (compose?.credits?.logged_in) {
      const rem = compose.credits.remaining_usd ?? 0;
      const quotaCap = compose.credits.quota_usd ?? 0;
      const sufficient = quotaCap <= 0 || rem >= reqUsd;
      return {
        ...compose.credits,
        required_usd: reqUsd,
        sufficient,
        shortfall_usd: sufficient ? 0 : Math.round((reqUsd - rem) * 100) / 100,
      };
    }
    if (liveQuota?.username) {
      const rem = Number(liveQuota.remaining_usd ?? 0);
      const quotaCap = Number(liveQuota.quota_usd ?? 0);
      const sufficient = quotaCap <= 0 || rem >= reqUsd;
      return {
        logged_in: true,
        username: liveQuota.username,
        role_label: liveQuota.role_label ?? 'Founder',
        quota_usd: quotaCap,
        spent_usd: Number(liveQuota.spent_usd ?? 0),
        remaining_usd: Math.round(rem * 100) / 100,
        required_usd: reqUsd,
        sufficient,
        shortfall_usd: sufficient ? 0 : Math.round((reqUsd - rem) * 100) / 100,
        buy_credits_url: '/settings/billing',
      };
    }
    return { logged_in: false, required_usd: reqUsd, buy_credits_url: '/settings/billing' };
  }, [compose?.credits, liveQuota, selectedQuote.total_usd]);

  const togglePurpose = useCallback((id: string) => {
    setPurposes((prev) => {
      if (prev.includes(id)) {
        return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      }
      return [...prev, id];
    });
  }, []);

  const toggleDomainTag = useCallback((id: string) => {
    setDomainTags((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  }, []);

  const toggleWing = useCallback((key: WingKey) => {
    setSelectedWings((prev) => {
      if (prev.includes(key)) {
        return prev.length > 1 ? prev.filter((w) => w !== key) : prev;
      }
      return [...prev, key];
    });
  }, []);

  const togglePinBookcase = useCallback((bcKey: string) => {
    setExcludedBookcases((prev) => prev.filter((k) => k !== bcKey));
    setPinnedBookcases((prev) => (prev.includes(bcKey) ? prev.filter((k) => k !== bcKey) : [...prev, bcKey]));
  }, []);

  const toggleExcludeBookcase = useCallback((bcKey: string) => {
    setPinnedBookcases((prev) => prev.filter((k) => k !== bcKey));
    setExcludedBookcases((prev) => (prev.includes(bcKey) ? prev.filter((k) => k !== bcKey) : [...prev, bcKey]));
  }, []);

  const handleOverrideInAdvanced = useCallback(
    (reason: string) => {
      writeFactoryDraft({
        scratchMode: 'advanced',
        scratchSpec: builtSpec,
        scratchOverrideNote: reason,
        scratchTargetParams: targetParams,
        scratchTargetTokens: targetTokens,
        scratchTokenRegime: tokenRegime,
        scratchPurposes: purposes,
        scratchDomainTags: domainTags,
        licence,
        shipName: name,
      });
      onSwitchToAdvanced?.();
    },
    [builtSpec, domainTags, licence, name, onSwitchToAdvanced, purposes, targetParams, targetTokens, tokenRegime],
  );

  const quickCreateAndPushPack = useCallback(async () => {
    setQuickBusy(true);
    setQuickNotice(null);
    try {
      const tpl = pipelineTemplates.find((t) => t.id === quickTemplateId);
      const saveRes = await fetch('/api/factory/pipelines/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          template_id: quickTemplateId !== 'custom-domain' ? quickTemplateId : undefined,
          name: quickPackName.trim() || (tpl?.name ?? 'Custom Domain Pack'),
          licence_id: licence === 'commercial' ? 'cc-by-4.0' : 'cc-by-nc-4.0',
          target_sizes: [hull.model.preset, hull.tokeniserPreset],
        }),
      });
      if (saveRes.status === 401) {
        window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
        return;
      }
      const saved = (await saveRes.json()) as { ok?: boolean; error?: string; login?: boolean; pipeline?: ContentPipelineRecord };
      if (!saved.ok || !saved.pipeline) {
        if (saved.login) {
          window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
          return;
        }
        setQuickNotice({ ok: false, text: saved.error ?? 'Could not create pipeline' });
        return;
      }
      const pid = saved.pipeline.pipeline_id;
      if (quickUploadFile) {
        const content = await quickUploadFile.text();
        await fetch('/api/factory/pipelines/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ pipeline_id: pid, filename: quickUploadFile.name, content, rights: 'own' }),
        });
      }
      const runRes = await fetch('/api/factory/pipelines/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pipeline_id: pid }),
      });
      const runData = (await runRes.json()) as { ok?: boolean; error?: string };
      if (!runData.ok) {
        setQuickNotice({ ok: false, text: runData.error ?? 'Pipeline launch failed' });
        return;
      }
      setQuickUploadFile(null);
      setSelectedUserPacks((prev) => (prev.includes(pid) ? prev : [...prev, pid]));
      setQuickNotice({ ok: true, text: `Launched "${saved.pipeline.name}" — sharding into Hugging Face…` });
      await loadPipelines();
    } catch (err: unknown) {
      setQuickNotice({ ok: false, text: String(err) });
    } finally {
      setQuickBusy(false);
    }
  }, [hull.model.preset, hull.tokeniserPreset, licence, loadPipelines, pipelineTemplates, quickPackName, quickTemplateId, quickUploadFile]);

  const sail = useCallback(async () => {
    setSailing(true);
    setError(null);
    try {
      const res = await fetch('/api/factory/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...composePayload, spec: builtSpec, sail: true }),
      });
      const data = (await res.json()) as RegisterReply;
      if (!data.registered) {
        if ((data as { login?: boolean }).login) {
          window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
          return;
        }
        setError(data.error ?? 'the factory would not take her');
      } else {
        setSailed(data);
        void loadJobs();
        void loadQuota();
      }
    } catch (err: unknown) {
      setError(String(err));
    } finally {
      setSailing(false);
    }
  }, [builtSpec, composePayload, loadJobs, loadQuota]);

  const cancelJob = useCallback(
    async (jobId: string) => {
      await fetch('/api/factory/jobs/cancel', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ job_id: jobId }),
      });
      void loadJobs();
    },
    [loadJobs],
  );

  const memberLicences = eligibility?.licence?.member_licences ?? [];
  const excludedLicences = eligibility?.licence?.excluded_licences ?? [];
  const needsMoreCredits = Boolean(credits.logged_in && credits.sufficient === false);
  const topupAmount = Math.ceil(credits.shortfall_usd || selectedQuote.total_usd || 25);
  const buyCreditsHref = `${credits.buy_credits_url}?topup=${topupAmount}`;
  const loginNextHref = '/login?next=/factory/scratch?mode=simple';

  const stage1Toks = Math.round(targetTokens * 0.8);
  const stage2Toks = Math.round(targetTokens * 0.1);
  const stage3Toks = targetTokens - stage1Toks - stage2Toks;

  return (
    <div className="bench" data-testid="simple-scratch-bench">
      <header className="bench-head">
        <div className="bench-kicker">The Factory · Train From Scratch (Simple)</div>
        <h1>Design a model from scratch</h1>
        <p>
          Pick any parameter size from <b>100M to 7B</b>, choose what the model is for, and let the Library matcher
          balance wings, rooms, and bookcases to hit competitive token-per-parameter targets across a 3-stage context
          curriculum (<code>2k → 4k → 8k</code>).
        </p>
      </header>

      {/* STEP 1: CONTINUOUS 100M -> 7B SIZE SLIDER + OPINIONATED HULL & TOKENISER */}
      <section className="bench-step" data-testid="scratch-step-size">
        <h2>1 · Choose your model size (100M – 7B)</h2>
        <p className="said">
          Slide anywhere between 100M and 7B parameters. Simple mode automatically selects our research-backed hull
          geometry, layer pattern, and Byte-BPE tokeniser for your chosen size.
        </p>

        <div className="ss-slider-panel">
          <div className="ss-slider-head">
            <div>
              <div className="bench-kicker">{hull.classLabel}</div>
              <div className="ss-size-readout">
                <strong>{formatParamSize(targetParams)}</strong>
                <span>
                  Exact hull: <b>{formatWeightCount(hull.actualParams)}</b> weights · Q4 ~{formatMemory(hull.q4Mb)} · BF16 ~
                  {formatMemory(hull.bf16Mb)}
                </span>
              </div>
            </div>
            <span className="ss-hw-hint">{hull.hardwareHint}</span>
          </div>

          <input
            aria-label="Target model size from 100M to 7B parameters"
            className="ss-range"
            type="range"
            min={0}
            max={1000}
            step={1}
            value={paramsToSlider(targetParams)}
            onChange={(e) => setTargetParams(sliderToParams(Number(e.target.value)))}
          />

          <div className="ss-stops" role="group" aria-label="Quick parameter size stops">
            {SIZE_SNAP_STOPS.map((stop) => {
              const active = Math.abs(targetParams - stop.params) / stop.params <= 0.03;
              return (
                <button
                  key={stop.label}
                  type="button"
                  className="ss-stop"
                  aria-pressed={active}
                  onClick={() => setTargetParams(stop.params)}
                >
                  {stop.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* OPINIONATED RESEARCH-BACKED HULL & AUTO TOKENISER READOUT */}
        <div className="ss-arch-card" data-testid="scratch-auto-architecture">
          <div className="ss-arch-head">
            <div>
              <div className="bench-kicker">Recommended Architecture &amp; Tokeniser (Auto-selected)</div>
              <h3>
                4:1 Gated DeltaNet (neg-eigval) + Global NoPE · {hull.model.layers}L × {hull.model.width}w
              </h3>
            </div>
            {onSwitchToAdvanced && (
              <button
                type="button"
                className="ss-override-btn"
                onClick={() =>
                  handleOverrideInAdvanced(
                    `Carried ${formatWeightCount(hull.actualParams)} (${hull.model.layers}L × ${hull.model.width}w) + ${hull.tokeniserLabel} from Simple mode`,
                  )
                }
              >
                Override hull / layers / tokeniser in Advanced →
              </button>
            )}
          </div>

          <div className="ss-arch-grid">
            <div className="ss-arch-metric">
              <span>Backbone pattern</span>
              <b>4× GDN + 1× Gated NoPE</b>
              <small>hd={hull.model.head_dim} · {hull.model.heads}Q / {hull.model.kv_heads}KV GQA · {hull.model.layers / 5} NoPE layers</small>
            </div>
            <div className="ss-arch-metric">
              <span>Feed-forward &amp; stability</span>
              <b>SwiGLU ({hull.ffnHidden.toLocaleString()})</b>
              <small>RMSNorm · QK-Norm · Softplus Gate · ValRes{hull.model.mtp ? ' · MTP-1' : ''}</small>
            </div>
            <div className="ss-arch-metric">
              <span>Auto tokeniser</span>
              <b>{hull.tokeniserLabel}</b>
              <small>{hull.vocab.toLocaleString()} vocab · {hull.embedSharePct}% embed ({formatWeightCount(hull.nonEmbedParams)} body)</small>
            </div>
            <div className="ss-arch-metric">
              <span>Optimiser &amp; context</span>
              <b>AdamW + Muon · 8,192 ctx</b>
              <small>Muon {hull.optim.muon.lr} / AdamW {hull.optim.lr} · WSD-Slope · {(hull.optim.batch_tokens / 1024).toFixed(0)}k batch</small>
            </div>
          </div>

          <p className="ss-arch-note">
            {hull.rationale} To choose a different architecture (e.g. pure Transformer, Mamba-2, MoE, custom layer
            depth/width) or swap the tokeniser, switch to the{' '}
            {onSwitchToAdvanced ? (
              <button
                type="button"
                className="bench-link-btn"
                onClick={() =>
                  handleOverrideInAdvanced(
                    `Carried ${formatWeightCount(hull.actualParams)} (${hull.model.layers}L × ${hull.model.width}w) from Simple mode`,
                  )
                }
              >
                Advanced tab
              </button>
            ) : (
              <b>Advanced tab</b>
            )}
            .
          </p>
        </div>
      </section>

      {/* STEP 2: CAPABILITY PURPOSES + DOMAIN TAGS + LICENCE POSTURE */}
      <section className="bench-step" data-testid="scratch-step-purposes">
        <h2>2 · Choose purposes, domain focus &amp; licence</h2>
        <p className="said">
          Select one or more capability purposes and optional domain tags. These steer both the wing balance and which
          specific Library rooms and bookcases are prioritised first for your model size.
        </p>

        {/* Licence Posture */}
        <div className="bench-classes bench-classes-2" style={{ marginBottom: 18 }}>
          <button
            type="button"
            className="bench-class"
            aria-pressed={licence === 'commercial'}
            onClick={() => setLicence('commercial')}
          >
            <div className="bench-class-top">
              <strong>Commercial</strong>
              <b className="bench-badge">Commercial-permissive</b>
            </div>
            <span>Products, customer-facing apps &amp; commercial deployments</span>
            <em>
              Admits Public Domain, CC0, MIT, Apache-2.0, BSD, CC BY, CC BY-SA &amp; ODC-By. Holds back all NC shelves.
            </em>
          </button>

          <button
            type="button"
            className="bench-class"
            aria-pressed={licence === 'research'}
            onClick={() => setLicence('research')}
          >
            <div className="bench-class-top">
              <strong>Research</strong>
              <b className="bench-badge">CC BY-NC 4.0 · Research</b>
            </div>
            <span>Academic study, open benchmarks, classrooms &amp; exploration</span>
            <em>
              Unlocks the full provenanced Library — commercial-permissive corpora plus CC BY-NC shelves, Parliament
              Hansard, and Nothing Up’s synthetic lessons.
            </em>
          </button>
        </div>

        {memberLicences.length > 0 && (
          <Collapsible render={<div className="bench-licence-drawer" style={{ marginBottom: 20 }} />} open={showLicences} onOpenChange={setShowLicences}>
            <div className="bench-licence-bar">
              <span>
                <b>{memberLicences.length}</b> licences admitted in <b>{licence === 'commercial' ? 'Commercial' : 'Research'}</b>
                {excludedLicences.length > 0 ? ` · ${excludedLicences.length} non-commercial held back` : ''}
              </span>
              <CollapsibleTrigger className="bench-link-btn">
                {showLicences ? 'Hide licence nuances' : `Inspect all ${memberLicences.length} licences`}
              </CollapsibleTrigger>
            </div>
            <CollapsiblePanel className="bench-licence-table">
              {memberLicences.map((lic) => (
                <div key={lic.id} className="bench-licence-row">
                  <div className="bench-licence-id">
                    <strong>{lic.short_label}</strong>
                    <span>{postureBadge(lic)}</span>
                  </div>
                  <p>{lic.nuances}</p>
                </div>
              ))}
            </CollapsiblePanel>
          </Collapsible>
        )}

        {/* Core Model Capabilities: Tool Calling & Reasoning */}
        <div className="ss-sublabel">Core model capabilities (toggle on or off)</div>
        <div className="bench-classes bench-classes-2" role="group" aria-label="Tool calling and reasoning options" style={{ marginBottom: 12 }}>
          <button
            type="button"
            className="bench-class"
            aria-pressed={enableToolCalling}
            onClick={() => setEnableToolCalling((v) => !v)}
          >
            <div className="bench-class-top">
              <strong>Tool Calling</strong>
              <b className="bench-badge">{enableToolCalling ? 'Enabled · ✓' : 'Off'}</b>
            </div>
            <span>&lt;tools&gt; · &lt;tool_call&gt; · &lt;tool_response&gt;</span>
            <em>
              Trains structured function calling and argument schemas, declaring tool control tokens and prioritising{' '}
              <code>Skills → Tools and the web</code> shelves.
            </em>
          </button>

          <button
            type="button"
            className="bench-class"
            aria-pressed={enableReasoning}
            onClick={() => setEnableReasoning((v) => !v)}
          >
            <div className="bench-class-top">
              <strong>Reasoning</strong>
              <b className="bench-badge">{enableReasoning ? 'Enabled · ✓' : 'Off'}</b>
            </div>
            <span>&lt;think&gt; … &lt;/think&gt;</span>
            <em>
              Trains explicit step-by-step chain-of-thought reasoning traces, declaring reasoning control tokens and
              prioritising <code>Skills → Logic and reasoning</code> &amp; <code>Mathematics</code> shelves.
            </em>
          </button>
        </div>

        <div className="ss-ctrl-strip" data-testid="scratch-control-tokens-note">
          <div className="ss-ctrl-top">
            <span>
              <b>Control tokens (Nothing Up / Qwen 3 default):</b> {activeControlTokens.length} special pieces
            </span>
            {onSwitchToAdvanced && (
              <button
                type="button"
                className="bench-link-btn"
                onClick={() =>
                  handleOverrideInAdvanced(
                    `Carried ${formatWeightCount(hull.actualParams)} (${enableToolCalling ? 'Tool Calling' : 'No Tools'}, ${enableReasoning ? 'Reasoning' : 'No Reasoning'}) — select ChatML, Harmony, Llama 3, Gemma, DeepSeek, or custom control tokens below.`,
                  )
                }
              >
                Choose specific control token standard in Advanced →
              </button>
            )}
          </div>
          <div className="ss-ctrl-chips">
            {activeControlTokens.map((tok) => (
              <code key={tok} className="ss-ctrl-chip">
                {tok}
              </code>
            ))}
          </div>
          <p className="ss-ctrl-hint">
            Simple mode uses Nothing Up / Qwen 3 control tokens automatically based on your Tool Calling and Reasoning
            switches. To pick ChatML, OpenAI Harmony, Llama 3, Gemma, DeepSeek, or custom control token standards, use
            the <b>Advanced</b> tab.
          </p>
        </div>

        {/* Capability Purposes */}
        <div className="ss-sublabel">Capability purposes (select one or more)</div>
        <div className="ss-purpose-grid" role="group" aria-label="Capability purposes">
          {CAPABILITY_PURPOSES.map((p) => {
            const active = purposes.includes(p.id);
            return (
              <button
                key={p.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => togglePurpose(p.id)}
              >
                <div className="bench-class-top">
                  <strong>{p.label}</strong>
                  <span className="bench-vertical-check" aria-hidden="true">
                    {active ? '✓' : ''}
                  </span>
                </div>
                <span>{p.badge}</span>
                <em>{p.about}</em>
              </button>
            );
          })}
        </div>

        {/* Optional Domain Tags */}
        <div className="ss-domain-bar">
          <div className="ss-sublabel" style={{ marginBottom: 8 }}>
            Optional domain focus tags — boosts matching Postgres Library bookcases directly
          </div>
          <div className="bench-tools" role="group" aria-label="Optional domain tags">
            {DOMAIN_TAGS.map((tag) => {
              const active = domainTags.includes(tag.id);
              return (
                <button
                  key={tag.id}
                  type="button"
                  className="bench-tool"
                  aria-pressed={active}
                  onClick={() => toggleDomainTag(tag.id)}
                >
                  {active ? '✓ ' : ''}
                  <b>{tag.label}</b> <span style={{ opacity: 0.7 }}>· {tag.badge}</span>
                </button>
              );
            })}
          </div>
        </div>
      </section>

      {/* STEP 3: RESEARCH-BACKED TOKENS/PARAM + DYNAMIC POSTGRES LIBRARY MATCHER */}
      <section className="bench-step" data-testid="scratch-step-library">
        <h2>3 · Token budget &amp; dynamic Library wings</h2>
        <p className="said">
          Smaller models require far more tokens per parameter than 7B models to compete with world leaders at inference
          time. Pick your token budget regime below, then adjust the <b>5 Postgres Library wings, rooms, and
          bookcases</b> — the matcher automatically trims oversized wings (like English on a 100M model) so small
          curated shelves aren’t drowned out, while enforcing the 4× repetition ceiling.
        </p>

        {/* Token-per-Parameter Regime Cards */}
        <div className="ss-regime-grid" role="radiogroup" aria-label="Tokens per parameter regime">
          {(['chinchilla', 'competitive', 'frontier'] as const).map((rKey) => {
            const opt = regimes[rKey];
            const active = tokenRegime === rKey;
            return (
              <button
                key={rKey}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => setTokenRegime(rKey)}
              >
                <div className="bench-class-top">
                  <strong>{opt.label}</strong>
                  <b className="bench-badge">{opt.badge}</b>
                </div>
                <span>
                  {formatTokenCount(opt.tokens)} tokens · {opt.peers}
                </span>
                <em>{opt.note}</em>
              </button>
            );
          })}
          <button
            type="button"
            className="bench-class"
            aria-pressed={tokenRegime === 'custom'}
            onClick={() => {
              if (tokenRegime !== 'custom') setCustomTpp(effectiveTpp);
              setTokenRegime('custom');
            }}
          >
            <div className="bench-class-top">
              <strong>Custom budget</strong>
              <b className="bench-badge">{effectiveTpp.toLocaleString()} tok / param</b>
            </div>
            <span>{formatTokenCount(targetTokens)} tokens</span>
            <em>Dial any tokens-per-parameter ratio manually (10× to 2,500×) and watch the Library matcher adapt live.</em>
          </button>
        </div>

        {tokenRegime === 'custom' && (
          <div className="ss-custom-tpp">
            <label htmlFor="ss-custom-tpp-range">
              Custom tokens per parameter: <b>{customTpp.toLocaleString()}×</b> ({formatTokenCount(targetTokens)} total
              tokens for {formatWeightCount(hull.actualParams)} weights)
            </label>
            <input
              id="ss-custom-tpp-range"
              className="ss-range"
              type="range"
              min={10}
              max={2500}
              step={10}
              value={customTpp}
              onChange={(e) => setCustomTpp(Number(e.target.value))}
            />
          </div>
        )}

        {/* Library Supply & Coverage Strip */}
        <div className="bench-summary-strip" style={{ marginTop: 18 }}>
          <div>
            <b>{formatTokenCount(targetTokens)}</b>
            <span>target budget ({effectiveTpp.toLocaleString()} tok/param)</span>
          </div>
          <div>
            <b>{formatTokenCount(plan.allocatedTokens)}</b>
            <span>matched from Library ({plan.coveragePct}%)</span>
          </div>
          <div>
            <b>{formatTokenCount(plan.availableUniqueTokens)}</b>
            <span>unique {licence} stock ({formatTokenCount(plan.available4xTokens)} @ 4×)</span>
          </div>
          <div>
            <b>{plan.bookcases.length}</b>
            <span>active bookcases · {loadingTree ? 'syncing…' : liveTree ? 'Postgres live' : 'offline snapshot'}</span>
          </div>
        </div>

        {plan.hasGap && plan.gapNotice && (
          <p className="bench-callout" data-testid="scratch-library-gap-notice">
            <b>Library stock note ({plan.coveragePct}% covered · {formatTokenCount(plan.gapTokens)} gap):</b>{' '}
            {plan.gapNotice}
          </p>
        )}

        {/* Interactive 5 Wings -> 5 Rooms -> Bookcases Matcher */}
        <div className="ss-wings-list" data-testid="scratch-library-wings">
          {plan.wings.map((w) => {
            const isOpen = openWing === w.key;
            const badge = wingStatusBadge(w);
            const activeBcCount = w.rooms.reduce(
              (acc, r) => acc + r.bookcases.filter((b) => b.allocatedTokens > 0).length,
              0,
            );
            const totalBcCount = w.rooms.reduce((acc, r) => acc + r.bookcases.length, 0);
            return (
              <Collapsible
                key={w.key}
                open={isOpen}
                onOpenChange={(o) => setOpenWing(o ? w.key : '')}
                render={<div className={`ss-wing-card${w.selected ? '' : ' is-off'}`} />}
              >
                <div className="ss-wing-head">
                  <label className="ss-wing-check">
                    <input type="checkbox" checked={w.selected} onChange={() => toggleWing(w.key)} />
                    <span className="ss-wing-title">
                      <strong>{w.name}</strong>
                      <em>{w.about}</em>
                    </span>
                  </label>

                  <div className="ss-wing-stats">
                    <span className="ss-wing-numbers">
                      {w.selected ? (
                        <>
                          <b>{Math.round(w.targetShare * 100)}%</b> · using <b>{formatTokenCount(w.allocatedTokens)}</b> of{' '}
                          {formatTokenCount(w.availableTokens)} unique ({activeBcCount}/{totalBcCount} bookcases)
                        </>
                      ) : (
                        <>{formatTokenCount(w.availableTokens)} unique available</>
                      )}
                    </span>
                    <span className={`ss-pill ${badge.cls}`}>{badge.text}</span>
                    <CollapsibleTrigger className="bench-link-btn">
                      {isOpen ? 'Hide rooms' : `Inspect ${w.rooms.length} rooms`}
                    </CollapsibleTrigger>
                  </div>
                </div>

                <CollapsiblePanel className="ss-rooms-panel">
                  {w.rooms.map((room) => (
                    <div key={room.roomKey} className="ss-room-block">
                      <div className="ss-room-head">
                        <div>
                          <strong>{room.name}</strong>
                          <span>{room.about}</span>
                        </div>
                        <span className="ss-room-tok">
                          {formatTokenCount(room.allocatedTokens)} / {formatTokenCount(room.availableTokens)} unique
                        </span>
                      </div>

                      <div className="ss-bookcases-grid">
                        {room.bookcases.map((bc) => {
                          const st = bookcaseStateBadge(bc);
                          return (
                            <div
                              key={bc.bookcaseKey}
                              className={`ss-bc-row${bc.allocatedTokens > 0 ? ' is-active' : ''}${bc.isExcluded ? ' is-excluded' : ''}`}
                            >
                              <div className="ss-bc-info">
                                <b>
                                  {bc.name}
                                  {bc.isDomainMatch && <i className="ss-domain-dot">domain</i>}
                                  {bc.isPinned && <i className="ss-pin-dot">pinned</i>}
                                </b>
                                <small>{formatTokenCount(bc.availableTokens)} unique</small>
                              </div>
                              <div className="ss-bc-actions">
                                <span className={`ss-pill ${st.cls}`}>{st.text}</span>
                                <button
                                  type="button"
                                  className="ss-mini-btn"
                                  aria-pressed={bc.isPinned}
                                  onClick={() => togglePinBookcase(bc.bookcaseKey)}
                                  title="Prioritise this bookcase first inside its wing"
                                >
                                  {bc.isPinned ? 'Unpin' : 'Pin'}
                                </button>
                                <button
                                  type="button"
                                  className="ss-mini-btn"
                                  aria-pressed={bc.isExcluded}
                                  onClick={() => toggleExcludeBookcase(bc.bookcaseKey)}
                                  title="Exclude this bookcase from the mix"
                                >
                                  {bc.isExcluded ? 'Restore' : 'Skip'}
                                </button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </CollapsiblePanel>
              </Collapsible>
            );
          })}
        </div>

        {/* Custom / Regional HF Shard Packs (collapsible) */}
        <Collapsible
          open={showQuickPipeline}
          onOpenChange={setShowQuickPipeline}
          render={<div className="bench-user-packs" style={{ marginTop: 18 }} />}
        >
          <div className="bench-teach-head" style={{ marginBottom: 6 }}>
            <span>
              <b>Custom &amp; Regional HF Shard Packs</b> — attach your own uploaded corpus or regional packs to
              supplement the Library.
            </span>
            <div className="bench-teach-actions">
              <CollapsibleTrigger className="bench-link-btn">
                {showQuickPipeline ? 'Close quick builder' : '+ New custom / regional pack'}
              </CollapsibleTrigger>
              <a className="bench-link-btn" href="/factory/pipelines">
                Open Pipelines Studio →
              </a>
            </div>
          </div>

          {availableUserPacks.length > 0 && (
            <div className="bench-verticals" style={{ marginTop: 10 }}>
              {availableUserPacks.map((pack) => {
                const isSharded = pack.status === 'sharded';
                const licBlocked = licence === 'commercial' && !pack.commercial_allowed;
                const active = selectedUserPacks.includes(pack.pipeline_id) && isSharded && !licBlocked;
                return (
                  <button
                    key={pack.pipeline_id}
                    type="button"
                    className="bench-class"
                    disabled={!isSharded || licBlocked}
                    aria-pressed={active}
                    onClick={() =>
                      setSelectedUserPacks((prev) =>
                        prev.includes(pack.pipeline_id)
                          ? prev.filter((x) => x !== pack.pipeline_id)
                          : [...prev, pack.pipeline_id],
                      )
                    }
                  >
                    <div className="bench-class-top">
                      <strong>{pack.name}</strong>
                      <span className="bench-vertical-check">{active ? '✓' : ''}</span>
                    </div>
                    <span>
                      {pack.region} · {pack.effective_licence} ·{' '}
                      {isSharded ? `${formatTokenCount(pack.stats?.primary_tokens)} tok` : pack.status}
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          <CollapsiblePanel className="bench-quick-pipe">
            <div className="bench-grid2">
              <div className="bench-field" style={{ marginBottom: 0 }}>
                <label htmlFor="ss-quick-tpl">Starter pipeline template</label>
                <Select
                  id="ss-quick-tpl"
                  value={quickTemplateId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setQuickTemplateId(nextId);
                    const found = pipelineTemplates.find((t) => t.id === nextId);
                    if (found) setQuickPackName(found.name);
                  }}
                >
                  {(pipelineTemplates.length > 0
                    ? pipelineTemplates
                    : [
                        { id: 'us-healthcare', name: 'US Healthcare & Clinical Pack', region: 'US' },
                        { id: 'uk-nhs-nice', name: 'UK Healthcare · NHS & NICE Open Clinical Pack', region: 'UK' },
                        { id: 'us-agriculture', name: 'US Agriculture · USDA & Land-Grant Agronomy Pack', region: 'US' },
                        { id: 'us-mining-energy', name: 'US Mining, USGS & CDC/NIOSH Safety Pack', region: 'US' },
                        { id: 'custom-domain', name: 'Blank Custom Pipeline (Upload File)', region: 'Custom' },
                      ]
                  ).map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name} ({t.region})
                    </option>
                  ))}
                </Select>
              </div>
              <div className="bench-field" style={{ marginBottom: 0 }}>
                <label htmlFor="ss-quick-name">Pack name</label>
                <input id="ss-quick-name" type="text" value={quickPackName} onChange={(e) => setQuickPackName(e.target.value)} />
              </div>
            </div>
            <div className="bench-grid2" style={{ marginTop: 10, alignItems: 'end' }}>
              <div className="bench-field" style={{ marginBottom: 0 }}>
                <label htmlFor="ss-quick-file">Optional file upload (.txt, .md, .jsonl, .csv)</label>
                <input
                  id="ss-quick-file"
                  type="file"
                  accept=".txt,.md,.markdown,.jsonl,.csv,.json,.yaml,.yml"
                  onChange={(e) => setQuickUploadFile(e.target.files?.[0] ?? null)}
                />
              </div>
              <div className="bench-actions">
                {pipelinesNeedLogin && !credits.logged_in ? (
                  <a className="bench-buy-btn" href={loginNextHref}>
                    Sign in to push HF shards →
                  </a>
                ) : (
                  <button
                    type="button"
                    className="bench-train-btn"
                    disabled={quickBusy}
                    onClick={() => void quickCreateAndPushPack()}
                  >
                    {quickBusy ? 'Building & pushing…' : 'Build & Push to HF Shards'}
                  </button>
                )}
              </div>
            </div>
            {quickNotice && <p className={quickNotice.ok ? 'bench-ok' : 'bench-error'}>{quickNotice.text}</p>}
          </CollapsiblePanel>
        </Collapsible>
      </section>

      {/* STEP 4: 3-STAGE CURRICULUM + SPEED VS COST QUOTE & SAIL */}
      <section className="bench-step" data-testid="scratch-step-quote">
        <h2>4 · 3-stage curriculum, compute quote &amp; sail</h2>
        <p className="said">
          Every from-scratch run trains across three progressive context stages (<code>2k → 4k → 8k</code>). Choose your
          speed vs. cost cluster tier and name your model.
        </p>

        <div className="bench-stages-grid" style={{ marginBottom: 20 }}>
          <div className="bench-stage-card">
            <strong>Stage 1 · Foundation</strong>
            <span>2,048 context · {formatTokenCount(stage1Toks)} tokens (80%)</span>
            <p>
              Atomic span packing across your matched Library wings &amp; bookcases (<code>wsd-slope</code>, LR 1.0 → 0.85×).
            </p>
          </div>
          <div className="bench-stage-card">
            <strong>Stage 2 · Mid-Context</strong>
            <span>4,096 context · {formatTokenCount(stage2Toks)} tokens (10%)</span>
            <p>Longer technical books, codebases &amp; domain shelves (spans ≥ 2k + 30% short replay, LR 0.85 → 0.45×).</p>
          </div>
          <div className="bench-stage-card">
            <strong>Stage 3 · Long Anneal</strong>
            <span>8,192 context · {formatTokenCount(stage3Toks)} tokens (10%)</span>
            <p>8k long-document synthesis, conversation &amp; calibrated restraint cooldown (spans ≥ 4k, LR 0.45 → 0.10×).</p>
          </div>
        </div>

        <div className="bench-quotes-grid" role="radiogroup" aria-label="Training speed vs. cost tier">
          {quotes.tiers.map((tier) => {
            const active = computeTier === tier.id;
            return (
              <button
                key={tier.id}
                type="button"
                className="bench-quote-card"
                aria-pressed={active}
                onClick={() => setComputeTier(tier.id)}
              >
                <div className="bench-class-top">
                  <strong>{tier.label}</strong>
                  <b className="bench-badge">{tier.badge}</b>
                </div>
                <div className="bench-quote-price">
                  <strong>{formatUsd(tier.train_usd)}</strong>
                  <span>{formatDuration(tier.train_hours)}</span>
                </div>
                <div className="bench-quote-hw">
                  {tier.hardware_label} · {tier.offer_type === 'ondemand' ? 'On-demand' : 'Spot/Bid'} ($
                  {tier.dph_usd.toFixed(2)}/hr)
                </div>
                <div className="bench-quote-sub">
                  <b>3-stage from scratch</b> ({formatTokenCount(tier.train_tokens)} tokens ·{' '}
                  {tier.tok_per_sec.toLocaleString()} tok/s)
                </div>
                <div className="bench-quote-sub">{tier.tagline}</div>
              </button>
            );
          })}
        </div>

        <div className="bench-credit-bar">
          {credits.logged_in ? (
            credits.sufficient ? (
              <>
                <span>
                  <b>Credits available:</b> {formatUsd(credits.remaining_usd)} on your <b>{credits.role_label}</b> account
                  — covers this <b>{formatUsd(selectedQuote.total_usd)}</b> {selectedQuote.label} run.
                </span>
                <a className="bench-link-btn" href="/settings/billing">
                  Manage credits →
                </a>
              </>
            ) : (
              <>
                <span>
                  <b>More credits needed:</b> this {selectedQuote.label} quote is{' '}
                  <b>{formatUsd(selectedQuote.total_usd)}</b>, and your account has{' '}
                  <b>{formatUsd(credits.remaining_usd)}</b> remaining ({formatUsd(credits.shortfall_usd)} short).
                </span>
                <a className="bench-buy-btn" href={buyCreditsHref}>
                  Buy {formatUsd(topupAmount)}+ credits →
                </a>
              </>
            )
          ) : (
            <>
              <span>
                <b>Selected quote:</b> {formatUsd(selectedQuote.total_usd)} ({selectedQuote.label} ·{' '}
                {formatDuration(selectedQuote.total_hours)}). Sign in to check your credit balance or buy credits.
              </span>
              <a className="bench-buy-btn" href={loginNextHref}>
                Sign in / Buy credits →
              </a>
            </>
          )}
        </div>

        <div className="bench-field" style={{ marginBottom: 0 }}>
          <label htmlFor="ss-model-name">Her name</label>
          <input
            id="ss-model-name"
            type="text"
            value={name}
            placeholder="Jerilderie"
            onChange={(e) => setName(e.target.value)}
          />
        </div>
      </section>

      {/* STICKY PREFLIGHT READOUT */}
      <div className="bench-readout">
        <div className="bench-facts">
          <div className="bench-fact">
            <b>{formatWeightCount(hull.actualParams)}</b>
            <span>{hull.model.layers}L × {hull.model.width}w GDN+NoPE</span>
          </div>
          <div className="bench-fact">
            <b>{formatTokenCount(targetTokens)}</b>
            <span>{effectiveTpp.toLocaleString()} tok / param</span>
          </div>
          <div className="bench-fact">
            <b>{plan.bookcases.length} shelves</b>
            <span>{plan.coveragePct}% Library · {licence}</span>
          </div>
          <div className="bench-fact">
            <b>{hull.vocab === 32768 ? '32k' : hull.vocab === 49152 ? '49k' : '65k'} BPE</b>
            <span>auto tokeniser</span>
          </div>
          <div className="bench-fact">
            <b>{formatUsd(selectedQuote.total_usd)}</b>
            <span>
              {selectedQuote.label} · {formatDuration(selectedQuote.total_hours)}
            </span>
          </div>
          {customerPrice && (
            <div className="bench-fact">
              <b>{formatUsd(customerPrice.au.price)}</b>
              <span>AU incl. GST · {formatUsd(customerPrice.elsewhere.price)} elsewhere</span>
            </div>
          )}
          <div className="bench-fact">
            <b>{composing ? '…' : 'ready'}</b>
            <span>preflight</span>
          </div>
        </div>

        {needsMoreCredits ? (
          <a className="bench-sail" href={buyCreditsHref} style={{ textDecoration: 'none' }}>
            Buy credits ({formatUsd(topupAmount)}+)
          </a>
        ) : (
          <button type="button" className="bench-sail" onClick={() => void sail()} disabled={sailing}>
            {sailing ? 'Sailing…' : `Sail her · ${formatUsd(selectedQuote.total_usd)}`}
          </button>
        )}
      </div>

      {error && <p className="bench-error">{error}</p>}

      {jobs && jobs.length > 0 && (
        <section className="bench-ships">
          <h2>Your ships</h2>
          <p className="said">
            {queued?.at_sea ? `${queued.at_sea} at sea now, ` : ''}
            {jobs.length} of yours in the queue. Only you can see this list.
          </p>
          <ul>
            {jobs.map((job) => (
              <li key={job.job_id}>
                <b>{job.text}</b>
                <span>
                  queued {job.position}
                  {queued?.queued ? ` of ${queued.queued}` : ''} · {job.lane}
                </span>
                <button type="button" onClick={() => void cancelJob(job.job_id)}>
                  Cancel
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {sailed?.registered && (
        <p className="bench-ok">
          She is registered as <b>{sailed.run_id?.slice(0, 12)}</b>
          {typeof sailed.tagged_documents === 'number' && sailed.tagged_documents > 0
            ? ` with ${sailed.tagged_documents.toLocaleString()} Library documents tagged`
            : ''}
          {sailed.job?.position ? ` and queued at position ${sailed.job.position}.` : '.'}
        </p>
      )}
    </div>
  );
}
