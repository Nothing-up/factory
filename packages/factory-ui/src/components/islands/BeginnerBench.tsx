// The Bench (/ends-of-invention/factory/begin) and Intermediate Bench (/ends-of-invention/factory/intermediate).
//
// Guided flow (6 December):
//   1. Deployment class (Edge 70M, Mobile Device 500M, On-premise 1B, Cloud > 1B)
//   2. Licence group (Commercial vs Research, backed by Postgres library.licences & library.licence_groups)
//   3. Focus verticals (multiselect: Robotics, Agriculture, Mining, Health, Other — diet balanced automatically)
//   4. Starting point: fine-tune a Nothing Up base model vs create from scratch (Edith Phase B 3-stage 2k -> 4k -> 8k)
//   5. [Intermediate only] Tokeniser selection & live performance difference stats (compression, weights, context,
//      tok/s, KB/s text throughput, decode speed & training quote delta vs class default)
//   5/6. Speed vs. cost quote (Teaching leg with per-vertical "Train" button + Economy / Balanced / Express tiers),
//        Name & Pay with Credits (or Buy Credits)

import { useCallback, useEffect, useMemo, useState } from 'react';
import { useApi } from '../../lib/useApi';
import { recommendedBase, useShipClasses, type ShipClassView } from '../../lib/useShipClasses';
import type { ContentPipelineRecord, PipelineTemplate } from './PipelinesStudio';
import '../../styles/bench.css';
import { Select } from '../ui/select';
import { Collapsible, CollapsiblePanel, CollapsibleTrigger } from '@ui-sdk/react/collapsible';

import {
  MODEL_CLASS_CARDS,
  VERTICAL_CARDS,
  CLASS_TOKENS,
  TEACH_BY_CLASS,
  TEACH_H100_DPH,
  TIER_PROFILES,
  TIER_META,
  DEFAULT_TOKENISER_BY_CLASS,
  CLASS_HULL_GEOM,
  VERTICAL_CODE_SHARE,
  TOKENISER_PRESETS,
  TOKENISER_PRESET_MAP,
  VERTICAL_SAMPLES,
  tokeniserActiveCost,
  tokeniserSpeedMultiplier,
  computeTokeniserStats,
  segmentSampleForPreset,
  computeInstantQuotes,
  formatWeightCount,
  formatTokenCount,
  formatUsd,
  formatDuration,
  formatSignedPct,
  formatSignedWeights,
  postureBadge,
  type BenchMode,
  type ModelClassKey,
  type LicenceKey,
  type VerticalKey,
  type ComputeTierKey,
  type TokeniserPresetKey,
  type ModelClassCard,
  type VerticalCard,
  type TierProfileTuple,
  type TokeniserPresetCard,
  type MemberLicence,
  type VerticalPackEligibility,
  type LicenceInfoPayload,
  type EligibilityReply,
  type CurriculumStageDesc,
  type TeachingItemQuote,
  type TeachingLegQuote,
  type ComputeTierQuote,
  type CustomerPrice,
  type QuotesPayload,
  type CreditsInfo,
  type QuotaApiReply,
  type ComposeReply,
  type RepairsReply,
  type JobRow,
  type JobsReply,
  type RegisterReply,
  type TeachVerticalReply,
  type TokeniserPresetMetrics,
  type TokeniserComparisonStats,
} from '../../lib/beginnerBenchModel';
export { TOKENISER_PRESETS, computeTokeniserStats, tokeniserSpeedMultiplier, type BenchMode, type TokeniserComparisonStats, type TokeniserPresetKey, type TokeniserPresetMetrics } from '../../lib/beginnerBenchModel';

export interface BeginnerBenchProps {
  mode?: BenchMode;
  scratchOnly?: boolean;
}

export default function BeginnerBench({ mode = 'beginner', scratchOnly = false }: BeginnerBenchProps = {}) {
  const isIntermediate = mode === 'intermediate' || scratchOnly;
  const { classes: allClasses, available, reason } = useShipClasses();
  const [modelClass, setModelClass] = useState<ModelClassKey>('edge');
  const [licence, setLicence] = useState<LicenceKey>('commercial');
  const [verticals, setVerticals] = useState<VerticalKey[]>(['robotics']);
  const [otherVerticalNote, setOtherVerticalNote] = useState('');
  const [selectedUserPacks, setSelectedUserPacks] = useState<string[]>([]);
  const [availableUserPacks, setAvailableUserPacks] = useState<ContentPipelineRecord[]>([]);
  const [pipelineTemplates, setPipelineTemplates] = useState<PipelineTemplate[]>([]);
  const [pipelinesNeedLogin, setPipelinesNeedLogin] = useState(false);
  const [showQuickPipeline, setShowQuickPipeline] = useState(false);
  const [quickTemplateId, setQuickTemplateId] = useState('us-healthcare');
  const [quickPackName, setQuickPackName] = useState('US Healthcare & Clinical Pack');
  const [quickUploadFile, setQuickUploadFile] = useState<File | null>(null);
  const [quickBusy, setQuickBusy] = useState(false);
  const [quickNotice, setQuickNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [computeTier, setComputeTier] = useState<ComputeTierKey>('balanced');
  const [tokeniserChoice, setTokeniserChoice] = useState<TokeniserPresetKey | null>(null);
  const [tokeniserAutoScratchNote, setTokeniserAutoScratchNote] = useState(false);
  const [showLicences, setShowLicences] = useState(false);
  const [fromScratch, setFromScratch] = useState(scratchOnly);
  const [selectedBaseId, setSelectedBaseId] = useState<string>('');
  const [name, setName] = useState('');
  const [repair, setRepair] = useState<string>('');
  const [eligibility, setEligibility] = useState<EligibilityReply | null>(null);
  const [loadingEligibility, setLoadingEligibility] = useState(false);
  const [compose, setCompose] = useState<ComposeReply | null>(null);
  const [composing, setComposing] = useState(false);
  const [liveQuota, setLiveQuota] = useState<QuotaApiReply | null>(null);
  const [localTeachState, setLocalTeachState] = useState<Record<string, Partial<TeachingItemQuote>>>({});
  const [trainingVertical, setTrainingVertical] = useState<string | null>(null);
  const [teachNotice, setTeachNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [sailing, setSailing] = useState(false);
  const [sailed, setSailed] = useState<RegisterReply | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [jobs, setJobs] = useState<JobRow[] | null>(null);
  const [queued, setQueued] = useState<{ queued?: number; at_sea?: number } | null>(null);

  const repairs = useApi<RepairsReply>('/api/factory/repairs', 0);

  const loadQuota = useCallback(async () => {
    try {
      const res = await fetch('/api/settings/training_quota');
      if (!res.ok) return;
      const data = (await res.json()) as QuotaApiReply;
      if (data && data.username) setLiveQuota(data);
    } catch {
      // visitor / offline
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
      // visitor / offline
    }
  }, []);

  useEffect(() => {
    void loadQuota();
    void loadJobs();
    void loadPipelines();
  }, [loadQuota, loadJobs, loadPipelines]);

  // Poll while an inline-created user pipeline is actively running (`fetching` / `sharding` / `pushing_hf`).
  const hasRunningUserPack = useMemo(
    () => availableUserPacks.some((p) => p.status === 'running'),
    [availableUserPacks],
  );
  useEffect(() => {
    if (!hasRunningUserPack) return;
    const t = window.setInterval(() => {
      void loadPipelines();
    }, 2500);
    return () => window.clearInterval(t);
  }, [hasRunningUserPack, loadPipelines]);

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

  // Support deep links: `?class=edge|robotics|mobile|on-premise|cloud&licence=commercial|research&verticals=robotics,mining&tier=economy|balanced|fast&from=scratch`
  useEffect(() => {
    const q = new URLSearchParams(window.location.search);
    const clsParam = q.get('class');
    if (clsParam === 'robotics' || clsParam === 'edge') {
      setModelClass('edge');
    } else if (clsParam === 'mobile' || clsParam === 'on-premise' || clsParam === 'cloud') {
      setModelClass(clsParam);
      if (clsParam === 'on-premise' || clsParam === 'cloud') setFromScratch(true);
    }
    const licParam = q.get('licence');
    if (licParam === 'commercial' || licParam === 'research') {
      setLicence(licParam);
    }
    const vertParam = q.get('verticals');
    if (vertParam) {
      const valid = vertParam
        .split(',')
        .map((s) => s.trim().toLowerCase())
        .filter((s): s is VerticalKey =>
          s === 'robotics' || s === 'agriculture' || s === 'mining' || s === 'health' || s === 'other',
        );
      if (valid.length > 0) setVerticals(valid);
    }
    const tierParam = q.get('tier');
    if (tierParam === 'economy' || tierParam === 'balanced' || tierParam === 'fast') {
      setComputeTier(tierParam);
    }
    if (q.get('from') === 'scratch') {
      setFromScratch(true);
    }
    const packParam = q.get('pack');
    if (packParam) {
      const ids = packParam
        .split(',')
        .map((x) => x.trim())
        .filter(Boolean);
      if (ids.length > 0) setSelectedUserPacks(ids);
    }
    if (isIntermediate) {
      const tokParam = q.get('tokeniser')?.trim().toLowerCase() as TokeniserPresetKey | undefined;
      if (tokParam && TOKENISER_PRESET_MAP[tokParam]) {
        setTokeniserChoice(tokParam);
        setFromScratch(true);
      }
    }
  }, [isIntermediate]);

  const toggleVertical = useCallback((v: VerticalKey) => {
    setVerticals((prev) => (prev.includes(v) ? prev.filter((item) => item !== v) : [...prev, v]));
  }, []);

  const toggleUserPack = useCallback((pid: string) => {
    setSelectedUserPacks((prev) => (prev.includes(pid) ? prev.filter((x) => x !== pid) : [...prev, pid]));
  }, []);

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
          target_sizes: isIntermediate ? ['70m', '32k-byte-bpe'] : ['70m'],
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
        const upRes = await fetch('/api/factory/pipelines/upload', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            pipeline_id: pid,
            filename: quickUploadFile.name,
            content,
            rights: 'own',
          }),
        });
        const upData = (await upRes.json()) as { ok?: boolean; error?: string };
        if (!upData.ok) {
          setQuickNotice({ ok: false, text: upData.error ?? 'Could not attach uploaded file' });
          return;
        }
      }
      const runRes = await fetch('/api/factory/pipelines/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pipeline_id: pid }),
      });
      const runData = (await runRes.json()) as { ok?: boolean; error?: string; pipeline?: ContentPipelineRecord };
      if (!runData.ok) {
        setQuickNotice({ ok: false, text: runData.error ?? 'Pipeline launch failed' });
        return;
      }
      setQuickUploadFile(null);
      setSelectedUserPacks((prev) => (prev.includes(pid) ? prev : [...prev, pid]));
      setQuickNotice({
        ok: true,
        text: `Launched "${saved.pipeline.name}" — fetching, decontaminating, tokenising, and pushing chunks into HF shards…`,
      });
      await loadPipelines();
    } catch (err: unknown) {
      setQuickNotice({ ok: false, text: String(err) });
    } finally {
      setQuickBusy(false);
    }
  }, [isIntermediate, licence, loadPipelines, pipelineTemplates, quickPackName, quickTemplateId, quickUploadFile]);

  const currentClassCard = useMemo(
    () => MODEL_CLASS_CARDS.find((c) => c.id === modelClass) ?? MODEL_CLASS_CARDS[0],
    [modelClass],
  );

  const matchedShipClass: ShipClassView | undefined = useMemo(
    () => allClasses.find((c) => c.slug === currentClassCard.shipClassSlug || c.id === currentClassCard.shipClassSlug),
    [allClasses, currentClassCard.shipClassSlug],
  );

  const registryBacked = matchedShipClass?.source === 'registry';
  const allClassBases = matchedShipClass?.bases ?? [];
  const bases = useMemo(
    () =>
      allClassBases.filter((b) => {
        if (b.status === 'retired') return false;
        if (licence === 'commercial') return b.licence_track === 'commercial';
        return true;
      }),
    [allClassBases, licence],
  );
  const hasNothingUpBase = bases.length > 0;
  const recommendedBaseId = useMemo(() => {
    if (!matchedShipClass) return '';
    return recommendedBase({ ...matchedShipClass, bases }, licence)?.id ?? bases[0]?.id ?? '';
  }, [bases, licence, matchedShipClass]);
  const activeBaseId = bases.some((b) => b.id === selectedBaseId) ? selectedBaseId : recommendedBaseId;
  const activeBase = bases.find((b) => b.id === activeBaseId) ?? null;

  const classDefaultTokeniserId = DEFAULT_TOKENISER_BY_CLASS[currentClassCard.shipClassSlug] ?? 'spm-bpe-16k';
  const baseNativeTokeniserId: TokeniserPresetKey | null =
    registryBacked &&
    !fromScratch &&
    activeBase?.tokeniser_preset &&
    TOKENISER_PRESET_MAP[activeBase.tokeniser_preset as TokeniserPresetKey]
      ? (activeBase.tokeniser_preset as TokeniserPresetKey)
      : null;
  const defaultTokeniserId: TokeniserPresetKey = baseNativeTokeniserId ?? classDefaultTokeniserId;
  const activeTokeniserId: TokeniserPresetKey = isIntermediate
    ? (tokeniserChoice ?? defaultTokeniserId)
    : defaultTokeniserId;
  const hasCustomTokeniser = isIntermediate && activeTokeniserId !== defaultTokeniserId;

  const effectiveFromScratch = !hasNothingUpBase || fromScratch || hasCustomTokeniser;

  const selectTokeniser = useCallback(
    (presetId: TokeniserPresetKey) => {
      if (presetId === defaultTokeniserId) {
        setTokeniserChoice(null);
        setTokeniserAutoScratchNote(false);
        return;
      }
      setTokeniserChoice(presetId);
      if (!fromScratch && hasNothingUpBase) {
        setFromScratch(true);
        setTokeniserAutoScratchNote(true);
      }
    },
    [defaultTokeniserId, fromScratch, hasNothingUpBase],
  );

  // Fetch Postgres licence-group & vertical pack eligibility whenever `(modelClass, licence, verticals)` changes.
  const verticalsParam = verticals.join(',');
  useEffect(() => {
    let live = true;
    setLoadingEligibility(true);
    const params = new URLSearchParams({ model_class: modelClass, licence });
    if (verticalsParam) params.set('verticals', verticalsParam);
    fetch(`/api/factory/library-eligibility?${params.toString()}`)
      .then((r) => r.json() as Promise<EligibilityReply>)
      .then((data) => {
        if (live) setEligibility(data);
      })
      .catch((err: unknown) => {
        if (live) setEligibility({ error: String(err) });
      })
      .finally(() => {
        if (live) setLoadingEligibility(false);
      });
    return () => {
      live = false;
    };
  }, [modelClass, licence, verticalsParam]);

  const shardedSelectedUserPacks = useMemo(
    () =>
      selectedUserPacks.filter((pid) => {
        const found = availableUserPacks.find((p) => p.pipeline_id === pid);
        if (!found) return true; // allow deep-linked pack ID before list resolves
        if (found.status !== 'sharded') return false;
        if (licence === 'commercial' && !found.commercial_allowed) return false;
        return true;
      }),
    [availableUserPacks, licence, selectedUserPacks],
  );

  const choices = useMemo(
    () => ({
      model_class: modelClass,
      licence,
      verticals,
      compute_tier: computeTier,
      ...(verticals.includes('other') && otherVerticalNote.trim()
        ? { other_vertical: otherVerticalNote.trim() }
        : {}),
      ...(shardedSelectedUserPacks.length > 0 ? { user_packs: shardedSelectedUserPacks } : {}),
      ...(matchedShipClass ? { class_id: matchedShipClass.id } : {}),
      ...(effectiveFromScratch ? { from_scratch: true } : {}),
      ...(!effectiveFromScratch && registryBacked && activeBaseId ? { base_id: activeBaseId } : {}),
      ...(isIntermediate ? { tokeniser: activeTokeniserId } : {}),
      name: name.trim() || 'untitled',
      tools: ['lookup'],
      ...(!effectiveFromScratch && repair ? { repair: { target: repair } } : {}),
    }),
    [
      modelClass,
      licence,
      verticals,
      computeTier,
      otherVerticalNote,
      shardedSelectedUserPacks,
      matchedShipClass,
      effectiveFromScratch,
      registryBacked,
      activeBaseId,
      isIntermediate,
      activeTokeniserId,
      name,
      repair,
    ],
  );

  // Debounced server-side composition, inspection & credit balance sync.
  useEffect(() => {
    let live = true;
    const timer = window.setTimeout(() => {
      setComposing(true);
      fetch('/api/factory/compose', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...choices, mode }),
      })
        .then(async (r) => {
          const txt = await r.text();
          if (!r.ok || !txt) {
            return { valid: false, errors: ['Live preflight API is offline — showing instant local compute quotes.'] } as ComposeReply;
          }
          try {
            return JSON.parse(txt) as ComposeReply;
          } catch {
            return { valid: false, errors: [`Preflight API returned HTTP ${r.status} (non-JSON).`] } as ComposeReply;
          }
        })
        .then((data) => {
          if (live) setCompose(data);
        })
        .catch(() => {
          if (live) setCompose({ valid: false, errors: ['Live preflight API unreachable — using local quote estimates.'] });
        })
        .finally(() => {
          if (live) setComposing(false);
        });
    }, 150);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [choices]);

  // Merge server-side cached/queued teaching leg status onto our instant 0ms client-side quote engine.
  const mergedTeachingMap = useMemo(() => {
    const out: Record<string, Partial<TeachingItemQuote>> = {};
    for (const item of compose?.describe?.quotes?.teaching_leg?.items ?? []) {
      out[item.vertical] = item;
    }
    for (const [k, v] of Object.entries(localTeachState)) {
      out[k] = { ...out[k], ...v };
    }
    return out;
  }, [compose?.describe?.quotes?.teaching_leg?.items, localTeachState]);

  const tokeniserStats = useMemo(
    () =>
      computeTokeniserStats(
        currentClassCard.shipClassSlug,
        effectiveFromScratch,
        effectiveFromScratch ? '' : activeBaseId,
        verticals,
        computeTier,
        isIntermediate ? activeTokeniserId : null,
        effectiveFromScratch ? null : baseNativeTokeniserId,
      ),
    [
      currentClassCard.shipClassSlug,
      effectiveFromScratch,
      activeBaseId,
      verticals,
      computeTier,
      isIntermediate,
      activeTokeniserId,
      baseNativeTokeniserId,
    ],
  );

  const quotes = useMemo(
    () =>
      computeInstantQuotes(
        currentClassCard.shipClassSlug,
        effectiveFromScratch,
        effectiveFromScratch ? '' : activeBaseId,
        verticals,
        otherVerticalNote,
        computeTier,
        mergedTeachingMap,
        isIntermediate ? activeTokeniserId : null,
      ),
    [
      currentClassCard.shipClassSlug,
      effectiveFromScratch,
      activeBaseId,
      verticals,
      otherVerticalNote,
      computeTier,
      mergedTeachingMap,
      isIntermediate,
      activeTokeniserId,
    ],
  );

  const selectedQuote = quotes.selected_quote;
  // the customer's price comes from the server's quote for the same tier (pricing.py is the one copy of the rule)
  const customerPrice = compose?.describe?.quotes?.tiers?.find((t) => t.id === selectedQuote.id)?.price;
  const teachingLeg = quotes.teaching_leg;

  // Resolve live account credits immediately from `/api/settings/training_quota` OR `compose.credits`.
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
    return {
      logged_in: false,
      required_usd: reqUsd,
      buy_credits_url: '/settings/billing',
    };
  }, [compose?.credits, liveQuota, selectedQuote.total_usd]);

  const params = compose?.inspection?.params?.total ?? tokeniserStats.selected.totalParams;
  const bad = compose?.valid === false ? (compose.errors?.[0] ?? 'that combination will not sail') : null;
  const sailable =
    modelClass === 'edge' ? (compose?.sailable ?? compose?.describe?.sailable ?? true) : false;
  const sailableReason =
    compose?.sailable_reason ??
    compose?.describe?.sailable_reason ??
    (modelClass !== 'edge'
      ? `${currentClassCard.label} (${currentClassCard.sizeBadge}) can be configured and quoted now; GPU training lanes above 70M unlock once Edith Cowan (70M) clears Gate B.`
      : null);

  const verticalPackByKey = useMemo(() => {
    const map: Partial<Record<VerticalKey, VerticalPackEligibility>> = {};
    for (const p of eligibility?.vertical_packs ?? []) {
      map[p.id] = p;
    }
    return map;
  }, [eligibility]);

  const memberLicences = eligibility?.licence?.member_licences ?? [];
  const excludedLicences = eligibility?.licence?.excluded_licences ?? [];
  const basePolicy = eligibility?.licence?.base_policy;
  const curriculumStages = compose?.describe?.curriculum ?? null;

  const verticalsSummaryLabel = useMemo(() => {
    if (verticals.length === 0) return 'Core English';
    return verticals.map((v) => VERTICAL_CARDS.find((c) => c.id === v)?.label ?? v).join(' + ');
  }, [verticals]);

  const needsMoreCredits = Boolean(credits.logged_in && credits.sufficient === false);
  const topupAmount = Math.ceil(credits.shortfall_usd || selectedQuote.total_usd || 25);
  const buyCreditsHref = `${credits.buy_credits_url}?topup=${topupAmount}`;

  const trainTeachingLeg = useCallback(
    async (vertKey: string) => {
      setTrainingVertical(vertKey);
      setTeachNotice(null);
      setError(null);
      try {
        const res = await fetch('/api/factory/teaching/vertical', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            vertical: vertKey,
            other_vertical: vertKey === 'other' ? otherVerticalNote.trim() : undefined,
            model_class: modelClass,
            licence,
          }),
        });
        const data = (await res.json()) as TeachVerticalReply;
        if (!data.ok) {
          if (data.login) {
            window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
            return;
          }
          setTeachNotice({ ok: false, text: data.error ?? 'Could not queue teaching leg' });
          return;
        }
        const jobId = data.job?.job_id ?? null;
        if (data.already_cached) {
          setLocalTeachState((prev) => ({
            ...prev,
            [vertKey]: { cached: true, queued: false, cost_usd: 0, note: 'Already taught in Library — free' },
          }));
          setTeachNotice({ ok: true, text: `${data.label ?? vertKey} is already cached in the Library — $0.00!` });
        } else {
          setLocalTeachState((prev) => ({
            ...prev,
            [vertKey]: {
              cached: false,
              queued: true,
              job_id: jobId,
              job_status: 'queued',
              cost_usd: 0,
              note: `Teaching leg queued${jobId ? ` (Job ${jobId.slice(0, 8)})` : ''} — funded from your credits`,
            },
          }));
          const availTxt =
            data.credits?.remaining_usd !== undefined ? ` (${formatUsd(data.credits.remaining_usd)} credits verified)` : '';
          setTeachNotice({
            ok: true,
            text: `${data.label ?? vertKey} teaching leg queued${jobId ? ` · Job ${jobId.slice(0, 8)}` : ''} — ${formatUsd(data.quote_usd)} checked against your account${availTxt}.`,
          });
        }
        void loadQuota();
      } catch (err: unknown) {
        setTeachNotice({ ok: false, text: String(err) });
      } finally {
        setTrainingVertical(null);
      }
    },
    [licence, loadQuota, modelClass, otherVerticalNote],
  );

  const cancelTeachingLeg = useCallback(
    async (vertKey: string, jobId: string) => {
      setTrainingVertical(vertKey);
      try {
        await fetch('/api/factory/teaching/jobs/cancel', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: jobId }),
        });
        setLocalTeachState((prev) => ({
          ...prev,
          [vertKey]: { cached: false, queued: false, job_id: null, job_status: null },
        }));
        setTeachNotice({ ok: true, text: `Cancelled queued ${vertKey} teaching job.` });
        void loadQuota();
      } finally {
        setTrainingVertical(null);
      }
    },
    [loadQuota],
  );

  const sail = useCallback(async () => {
    setSailing(true);
    setError(null);
    try {
      const res = await fetch('/api/factory/register', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...choices, sail: true, mode }),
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
  }, [choices, loadJobs, loadQuota]);

  const sampleVerticalKey: VerticalKey = verticals[0] ?? 'other';
  const sampleFixture = VERTICAL_SAMPLES[sampleVerticalKey] ?? VERTICAL_SAMPLES.other;
  const selectedSamplePieces = useMemo(
    () => segmentSampleForPreset(sampleFixture.text, TOKENISER_PRESET_MAP[tokeniserStats.selectedId]),
    [sampleFixture.text, tokeniserStats.selectedId],
  );
  const baselineSamplePieces = useMemo(
    () => segmentSampleForPreset(sampleFixture.text, TOKENISER_PRESET_MAP[tokeniserStats.defaultId]),
    [sampleFixture.text, tokeniserStats.defaultId],
  );
  const samplePieceDiff = selectedSamplePieces.length - baselineSamplePieces.length;
  const quoteStepNumber = scratchOnly ? 5 : isIntermediate ? 6 : 5;
  const loginNextHref = isIntermediate
    ? '/login?next=/factory/scratch?mode=simple'
    : '/login?next=/factory/scratch?mode=simple';

  return (
    <div className="bench">
      <header className="bench-head">
        <div className="bench-kicker">
          The Factory · {scratchOnly ? 'Train From Scratch (Simple)' : isIntermediate ? 'the Intermediate Bench' : 'the Bench'}
        </div>
        <h1>{scratchOnly ? 'Train a model from scratch' : 'Build your own model'}</h1>
        <p>
          {scratchOnly
            ? 'Pick your target deployment class, licence posture, domain verticals or custom pipelines, and tokeniser — then train a brand-new sovereign model from random weights across three progressive context stages (2k → 4k → 8k).'
            : `Pick the deployment class, licence, and verticals you want to focus on, choose whether to fine-tune a Nothing Up base or raise a model from scratch across three context stages,${
                isIntermediate
                  ? ' select the tokeniser you want to use and inspect its performance difference, then train your vertical teaching leg or sail your chosen speed vs. cost tier using training credits.'
                  : ' then train your vertical teaching leg or sail your chosen speed vs. cost tier using training credits.'
              }`}
        </p>
        {!available && (
          <p className="bench-note">
            The ship registry is not answering{reason ? ` (${reason})` : ''}; the built-in classes are shown instead.
          </p>
        )}
      </header>

      {/* STEP 1: DEPLOYMENT CLASS */}
      <section className="bench-step">
        <h2>1 · Choose the class of model you want to build</h2>
        <p className="said">
          Every model on the Nothing Up leaderboard is ranked in one of these four deployment classes. Pick the hardware
          envelope you are targeting — her parameter budget and locked hull architecture follow from this choice.
        </p>
        <div className="bench-classes bench-classes-4">
          {MODEL_CLASS_CARDS.map((card) => {
            const active = card.id === modelClass;
            return (
              <button
                key={card.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => {
                  setModelClass(card.id);
                  if (card.id === 'on-premise' || card.id === 'cloud') {
                    setFromScratch(true);
                  }
                }}
              >
                <div className="bench-class-top">
                  <strong>{card.label}</strong>
                  <b className="bench-badge">{card.sizeBadge}</b>
                </div>
                <span>{card.range}</span>
                <em>{card.about}</em>
              </button>
            );
          })}
        </div>
      </section>

      {/* STEP 2: LICENCE GROUP */}
      <section className="bench-step">
        <h2>2 · Choose which licence you are building under</h2>
        <p className="said">
          Are you building a commercial product or non-commercial research? Each option maps to a licence group in
          Postgres (<code>library.licence_groups</code>) aggregating individual document licences and their nuances.
        </p>
        <div className="bench-classes bench-classes-2">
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
            <span>Products, customer-facing apps &amp; internal commercial deployments</span>
            <em>
              Includes Public Domain, CC0, MIT, Apache-2.0, BSD, CC BY, CC BY-SA and ODC-By documents. Holds back all
              Non-Commercial (NC) and copyleft shelves.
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
            <span>Academic study, open benchmarks, classroom learning &amp; exploration</span>
            <em>
              Unlocks the full provenanced Library — every commercial-permissive licence plus CC BY-NC corpora,
              Commonwealth Hansard and Nothing Up’s synthetic lessons.
            </em>
          </button>
        </div>

        {memberLicences.length > 0 && (
          <Collapsible render={<div className="bench-licence-drawer" />} open={showLicences} onOpenChange={setShowLicences}>
            <div className="bench-licence-bar">
              <span>
                <b>{memberLicences.length}</b> distinct licences admitted in the{' '}
                <b>{licence === 'commercial' ? 'Commercial' : 'Research'}</b> group
                {excludedLicences.length > 0 ? ` · ${excludedLicences.length} non-commercial licences held back` : ''}
              </span>
              <CollapsibleTrigger className="bench-link-btn">
                {showLicences ? 'Hide licence nuances' : `Inspect all ${memberLicences.length} licences & nuances`}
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
                {excludedLicences.length > 0 && (
                  <div className="bench-licence-held">
                    <div className="bench-kicker" style={{ marginBottom: 8 }}>
                      Held back from Commercial ({excludedLicences.length})
                    </div>
                    {excludedLicences.map((lic) => (
                      <div key={lic.id} className="bench-licence-row is-excluded">
                        <div className="bench-licence-id">
                          <strong>{lic.short_label}</strong>
                          <span>Held back</span>
                        </div>
                        <p>{lic.nuances}</p>
                      </div>
                    ))}
                  </div>
                )}
              </CollapsiblePanel>
          </Collapsible>
        )}
      </section>

      {/* STEP 3: VERTICAL FOCUS MULTISELECT */}
      <section className="bench-step">
        <h2>3 · Choose which verticals you want to focus on</h2>
        <p className="said">
          Select one or more verticals. Her reading diet is balanced automatically across foundational English, plain
          STEM knowledge, systems code, and your chosen vertical packs — plus a vertical teaching leg that is{' '}
          <b>free whenever that vertical has already been taught</b> in the Library.
        </p>
        <div className="bench-verticals" role="group" aria-label="Industry verticals (multiselect)">
          {VERTICAL_CARDS.map((vcard) => {
            const active = verticals.includes(vcard.id);
            const packInfo = verticalPackByKey[vcard.id];
            return (
              <button
                key={vcard.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => toggleVertical(vcard.id)}
              >
                <div className="bench-class-top">
                  <strong>
                    {vcard.number}. {vcard.label}
                  </strong>
                  <span className="bench-vertical-check" aria-hidden="true">
                    {active ? '✓' : ''}
                  </span>
                </div>
                <span>
                  {vcard.badge}
                  {packInfo ? ` · ${packInfo.eligible_count} shelves` : ''}
                </span>
                <em>{vcard.about}</em>
              </button>
            );
          })}
        </div>

        {verticals.includes('other') && (
          <div className="bench-field" style={{ marginTop: 16 }}>
            <label htmlFor="bench-other-vertical">
              Custom vertical name (leave blank for pure General Core at $0 teaching cost, or name a domain to quote a
              bespoke teaching leg):
            </label>
            <input
              id="bench-other-vertical"
              type="text"
              maxLength={120}
              value={otherVerticalNote}
              placeholder="e.g. Maritime logistics, Energy grid, Legal compliance…"
              onChange={(e) => setOtherVerticalNote(e.target.value)}
            />
          </div>
        )}

        {/* REGIONAL & USER-AUTHORED HF SHARD PACKS */}
        <Collapsible open={showQuickPipeline} onOpenChange={setShowQuickPipeline} render={<div className="bench-user-packs" data-testid="bench-user-packs" />}>
          <div className="bench-teach-head" style={{ marginBottom: 6 }}>
            <span>
              <b>Regional &amp; Custom HF Shard Packs</b> — swap or extend Australian-centric shelves (e.g.{' '}
              <b>US Healthcare</b>, USDA, or your own uploaded corpus) pushed straight into Hugging Face shards.
            </span>
            <div className="bench-teach-actions">
              <CollapsibleTrigger className="bench-link-btn">
                {showQuickPipeline ? 'Close quick builder' : '+ New regional / custom pack'}
              </CollapsibleTrigger>
              <a className="bench-link-btn" href="/factory/pipelines">
                Open Pipelines Studio →
              </a>
            </div>
          </div>

          {availableUserPacks.length > 0 ? (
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
                    onClick={() => toggleUserPack(pack.pipeline_id)}
                  >
                    <div className="bench-class-top">
                      <strong>{pack.name}</strong>
                      <span className="bench-vertical-check" aria-hidden="true">
                        {active ? '✓' : ''}
                      </span>
                    </div>
                    <span>
                      {pack.region} · {pack.effective_licence} ·{' '}
                      {isSharded
                        ? `${formatTokenCount(pack.stats?.primary_tokens)} tok in HF shards`
                        : pack.status === 'running'
                          ? `Sharding (${pack.stats?.stage ?? 'running'})…`
                          : pack.status}
                    </span>
                    {licBlocked && (
                      <em className="bench-why">Non-commercial pack — switch Step 2 to Research to include</em>
                    )}
                  </button>
                );
              })}
            </div>
          ) : (
            <p className="bench-note" style={{ marginTop: 4 }}>
              No custom shard packs attached yet — click <b>+ New regional / custom pack</b> to build e.g. a{' '}
              <b>US Healthcare</b> pack and push it to Hugging Face shards, or open the{' '}
              <a href="/factory/pipelines" style={{ color: 'var(--bench-brass)' }}>
                Pipelines Studio
              </a>
              .
            </p>
          )}

          <CollapsiblePanel className="bench-quick-pipe">
              <div className="bench-grid2">
                <div className="bench-field" style={{ marginBottom: 0 }}>
                  <label htmlFor="bench-quick-tpl">Starter pipeline template</label>
                  <Select
                    id="bench-quick-tpl"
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
                  <label htmlFor="bench-quick-name">Pack name</label>
                  <input
                    id="bench-quick-name"
                    type="text"
                    value={quickPackName}
                    onChange={(e) => setQuickPackName(e.target.value)}
                  />
                </div>
              </div>

              <div className="bench-grid2" style={{ marginTop: 10, alignItems: 'end' }}>
                <div className="bench-field" style={{ marginBottom: 0 }}>
                  <label htmlFor="bench-quick-file">
                    Optional file upload (<code>.txt</code>, <code>.md</code>, <code>.jsonl</code>, <code>.csv</code>,
                    OpenAPI)
                  </label>
                  <input
                    id="bench-quick-file"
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

              {quickNotice && (
                <p className={quickNotice.ok ? 'bench-ok' : 'bench-error'} style={{ marginTop: 8 }}>
                  {quickNotice.text}
                </p>
              )}
            </CollapsiblePanel>
        </Collapsible>

        {eligibility?.summary && (
          <div className="bench-summary-strip" style={{ marginTop: 16, marginBottom: 0 }}>
            <div>
              <b>
                {eligibility.summary.eligible_collections} / {eligibility.summary.total_collections}
              </b>
              <span>qualifying shelves</span>
            </div>
            <div>
              <b>{formatTokenCount(eligibility.summary.eligible_tokens)}</b>
              <span>{licence}-eligible tokens</span>
            </div>
            <div>
              <b>Auto-balanced</b>
              <span>4-pass ceiling enforced</span>
            </div>
            {loadingEligibility && <span className="bench-muted">updating…</span>}
          </div>
        )}
      </section>

      {/* STEP 4: BASE MODEL VS FROM SCRATCH */}
      {!scratchOnly && (
      <section className="bench-step">
        <h2>4 · Start from a Nothing Up base model, or create from scratch</h2>
        <p className="said">
          Fine-tuning an existing checkpoint is fastest and cheapest; raising a brand-new {currentClassCard.label} (
          {currentClassCard.sizeBadge}) model from random weights across three progressive context stages (
          <code>2k → 4k → 8k</code>) gives full architectural, tokeniser, and licence independence.
        </p>

        <div className="bench-classes bench-classes-2">
          <button
            type="button"
            className="bench-class"
            disabled={!hasNothingUpBase}
            aria-pressed={!effectiveFromScratch}
            onClick={() => {
              if (hasNothingUpBase) {
                setFromScratch(false);
                if (hasCustomTokeniser) {
                  setTokeniserChoice(null);
                  setTokeniserAutoScratchNote(false);
                }
              }
            }}
          >
            <div className="bench-class-top">
              <strong>Fine-tune a Nothing Up base</strong>
              <b className="bench-badge">{hasNothingUpBase ? `${bases.length} available` : 'Not released yet'}</b>
            </div>
            <span>
              {hasNothingUpBase
                ? `${matchedShipClass?.title} · ${matchedShipClass?.size.toUpperCase()} · ~1.2B domain tokens`
                : `No Nothing Up checkpoint at ${currentClassCard.sizeBadge} yet`}
            </span>
            <em>
              {hasNothingUpBase
                ? 'Start from weights Nothing Up has already raised, then fit her out on your chosen verticals in ~35 min – 3.5 hrs for ~$1–$3.'
                : `Nothing Up has not yet published a base checkpoint for ${currentClassCard.label} (${currentClassCard.sizeBadge}) — choose From scratch to build in this class.`}
            </em>
          </button>

          <button
            type="button"
            className="bench-class bench-scratch"
            aria-pressed={effectiveFromScratch}
            onClick={() => setFromScratch(true)}
          >
            <div className="bench-class-top">
              <strong>Create completely from scratch</strong>
              <b className="bench-badge">3 stages · 2k → 4k → 8k</b>
            </div>
            <span>
              {currentClassCard.label} · {currentClassCard.sizeBadge} locked hull · Random weights
            </span>
            <em>
              Zero checkpoint inheritance: trains from random weights across all three progressive context stages solely
              on {licence}-eligible documents and your vertical packs.
            </em>
          </button>
        </div>

        {!effectiveFromScratch && hasNothingUpBase && (
          <div className="bench-shape">
            <p className="said" style={{ margin: '14px 0 8px' }}>
              Choose which Nothing Up base checkpoint in <b>{matchedShipClass?.title}</b> to fine-tune:
            </p>
            <div className="bench-tools">
              {bases.map((base) => (
                <button
                  key={base.id}
                  type="button"
                  className="bench-tool"
                  aria-pressed={base.id === activeBaseId}
                  onClick={() => setSelectedBaseId(base.id)}
                >
                  {base.label}
                  {' · '}
                  {String(base.model.layers ?? '?')}L × {String(base.model.width ?? '?')}w
                  {base.status === 'active'
                    ? ' · active'
                    : base.status === 'control'
                      ? ' · control'
                      : base.status === 'draft'
                        ? ' · draft'
                        : ''}
                  {` · ${base.licence_track}`}
                </button>
              ))}
            </div>
            {basePolicy?.requires_approval && (
              <p className="bench-callout">
                <b>Commercial licence note:</b> {basePolicy.note}{' '}
                <a href="/licensing">Read commercial licensing terms →</a>
              </p>
            )}
          </div>
        )}

        {effectiveFromScratch && (
          <div className="bench-shape">
            <p className="said" style={{ margin: '12px 0 6px' }}>
              <b>{currentClassCard.label} ({currentClassCard.sizeBadge}) 3-stage context curriculum</b> (composed automatically onto <code>spec.phases</code>):
            </p>
            <div className="bench-stages-grid">
              <div className="bench-stage-card">
                <strong>Stage 1 · Foundation</strong>
                <span>
                  2,048 context · {curriculumStages?.[0] ? formatTokenCount(curriculumStages[0].tokens) : '80%'} tokens
                </span>
                <p>
                  Atomic span packing (≤ 2k) on core English prose, plain STEM knowledge &amp; foundational skills
                  (<code>wsd-slope</code>, LR 1.0 → 0.85×).
                </p>
              </div>
              <div className="bench-stage-card">
                <strong>Stage 2 · Mid-Context</strong>
                <span>
                  4,096 context · {curriculumStages?.[1] ? formatTokenCount(curriculumStages[1].tokens) : '10%'} tokens
                </span>
                <p>
                  Longer technical manuals, systems code &amp; selected {verticalsSummaryLabel} packs (spans ≥ 2k + 30%
                  short replay, LR 0.85 → 0.45×).
                </p>
              </div>
              <div className="bench-stage-card">
                <strong>Stage 3 · Long Anneal</strong>
                <span>
                  8,192 context · {curriculumStages?.[2] ? formatTokenCount(curriculumStages[2].tokens) : '10%'} tokens
                </span>
                <p>
                  8k long-document synthesis, vertical teacher lessons &amp; calibrated restraint cooldown (spans ≥ 4k +
                  30% replay, LR 0.45 → 0.10×).
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
      )}

      {isIntermediate && (
        <section className="bench-step" data-testid="intermediate-tokeniser-step">
          <h2>{scratchOnly ? '4' : '5'} · Choose your tokeniser &amp; inspect the performance difference</h2>
          <p className="said">
            Select how text, code, numbers, and tool schemas are cut into token pieces. A compact vocabulary shrinks the
            embedding matrix and speeds up raw GPU <code>tok/s</code>; a wider or Regex Byte-BPE vocabulary packs more
            bytes into every token, expanding your effective 8k context window and cutting token count per document.
          </p>

          <div className="bench-tok-grid" role="radiogroup" aria-label="Tokeniser preset">
            {TOKENISER_PRESETS.map((preset) => {
              const active = preset.id === tokeniserStats.selectedId;
              const isClassDef = preset.id === tokeniserStats.defaultId;
              return (
                <button
                  key={preset.id}
                  type="button"
                  className="bench-class bench-tok-card"
                  aria-pressed={active}
                  onClick={() => selectTokeniser(preset.id)}
                >
                  <div className="bench-class-top">
                    <strong>{preset.label}</strong>
                    <b className="bench-badge">{isClassDef ? 'Class default' : preset.shortLabel}</b>
                  </div>
                  <span>
                    {preset.badge} · {preset.proseBpt.toFixed(2)} B/tok prose · {preset.codeBpt.toFixed(2)} B/tok code
                  </span>
                  <em>{preset.about}</em>
                </button>
              );
            })}
          </div>

          {hasCustomTokeniser && tokeniserAutoScratchNote && (
            <p className="bench-callout">
              <b>Switched Step 4 to Create from scratch:</b> released Nothing Up checkpoints bind their embedding rows
              to their native tokeniser (<b>{tokeniserStats.baseline.shortLabel}</b>). Select{' '}
              <b>{tokeniserStats.baseline.label}</b> above if you want to fine-tune an existing checkpoint instead.
            </p>
          )}

          {/* LIVE PERFORMANCE DIFFERENCE STATS PANEL */}
          <div className="bench-tok-stats" aria-live="polite">
            <div className="bench-tok-stats-head">
              <div>
                <div className="bench-kicker">Performance difference vs. {currentClassCard.label} default</div>
                <h3>
                  {tokeniserStats.selected.label}{' '}
                  {tokeniserStats.isDefault ? (
                    <span className="bench-delta-neutral">Baseline ({tokeniserStats.baseline.shortLabel})</span>
                  ) : (
                    <span className="bench-muted">compared against {tokeniserStats.baseline.label}</span>
                  )}
                </h3>
              </div>
              <span className="bench-muted">
                Blended for {verticalsSummaryLabel} (~{tokeniserStats.codeSharePct}% code/JSON/schemas) ·{' '}
                {selectedQuote.label} tier
              </span>
            </div>

            <div className="bench-tok-metrics">
              {/* 1. Compression */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Text compression</span>
                  <b
                    className={
                      tokeniserStats.delta.bytesPerTokenPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.bytesPerTokenPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.isDefault
                      ? 'Baseline'
                      : `${formatSignedPct(tokeniserStats.delta.bytesPerTokenPct)} B/tok`}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.bytesPerToken.toFixed(2)} bytes/tok</strong>
                <small>
                  Prose {tokeniserStats.selected.proseBpt.toFixed(2)} · Code/JSON{' '}
                  {tokeniserStats.selected.codeBpt.toFixed(2)} (default {tokeniserStats.baseline.bytesPerToken.toFixed(2)}{' '}
                  B/tok)
                </small>
              </div>

              {/* 2. Weights & Embedding Share */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Total weights &amp; embed share</span>
                  <b
                    className={
                      tokeniserStats.delta.paramsDiff < 0
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.paramsDiff > 0
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.delta.paramsDiff === 0
                      ? '0 weights'
                      : `${formatSignedWeights(tokeniserStats.delta.paramsDiff)} (${formatSignedPct(tokeniserStats.delta.paramsPct)})`}
                  </b>
                </div>
                <strong>
                  {formatWeightCount(tokeniserStats.selected.totalParams)} · {tokeniserStats.selected.embedSharePct}%
                  embed
                </strong>
                <small>
                  Q4 footprint ~{tokeniserStats.selected.q4Mb} MB · BF16 ~{tokeniserStats.selected.bf16Mb} MB (default{' '}
                  {tokeniserStats.baseline.embedSharePct}% embed)
                </small>
              </div>

              {/* 3. Effective 8k Context Window */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Effective 8k context span</span>
                  <b
                    className={
                      tokeniserStats.delta.context8kWordsDiff > 0
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.context8kWordsDiff < 0
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {tokeniserStats.delta.context8kWordsDiff === 0
                      ? 'Baseline'
                      : `${tokeniserStats.delta.context8kWordsDiff > 0 ? '+' : '−'}${Math.abs(tokeniserStats.delta.context8kWordsDiff).toLocaleString()} words`}
                  </b>
                </div>
                <strong>
                  ~{tokeniserStats.selected.context8kKb} KB (~
                  {tokeniserStats.selected.context8kWords.toLocaleString()} words)
                </strong>
                <small>
                  Real text held inside an 8,192-token window (default ~{tokeniserStats.baseline.context8kKb} KB)
                </small>
              </div>

              {/* 4. Raw GPU Step Speed */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>GPU step speed ({selectedQuote.label})</span>
                  <b
                    className={
                      tokeniserStats.delta.tokPerSecPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.tokPerSecPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.tokPerSecPct) < 0.05
                      ? '0.0% tok/s'
                      : formatSignedPct(tokeniserStats.delta.tokPerSecPct, ' tok/s')}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.tokPerSec.toLocaleString()} tok/s</strong>
                <small>
                  {selectedQuote.hardware_label} · LM-head over {tokeniserStats.selected.vocab.toLocaleString()} pieces
                  (default {tokeniserStats.baseline.tokPerSec.toLocaleString()} tok/s)
                </small>
              </div>

              {/* 5. Net Text Throughput (KB/s) & Corpus Tokens */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Net text throughput</span>
                  <b
                    className={
                      tokeniserStats.delta.textKbPerSecPct > 0.05
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.textKbPerSecPct < -0.05
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.textKbPerSecPct) < 0.05
                      ? 'Baseline'
                      : formatSignedPct(tokeniserStats.delta.textKbPerSecPct, ' KB/s')}
                  </b>
                </div>
                <strong>{tokeniserStats.selected.textKbPerSec.toLocaleString()} KB/s</strong>
                <small>
                  Same corpus needs{' '}
                  {Math.abs(tokeniserStats.delta.equivCorpusTokensPct) < 0.05
                    ? 'the same token count'
                    : `${formatSignedPct(tokeniserStats.delta.equivCorpusTokensPct)} tokens`}{' '}
                  vs default
                </small>
              </div>

              {/* 6. On-Device Decode & Training Cost Impact */}
              <div className="bench-tok-metric">
                <div className="bench-tok-metric-top">
                  <span>Decode speed &amp; quote delta</span>
                  <b
                    className={
                      tokeniserStats.delta.trainUsdDiff < -0.005
                        ? 'bench-delta-pos'
                        : tokeniserStats.delta.trainUsdDiff > 0.005
                          ? 'bench-delta-neg'
                          : 'bench-delta-neutral'
                    }
                  >
                    {Math.abs(tokeniserStats.delta.trainUsdDiff) < 0.01
                      ? '$0.00 quote Δ'
                      : `${tokeniserStats.delta.trainUsdDiff > 0 ? '+' : '−'}${formatUsd(Math.abs(tokeniserStats.delta.trainUsdDiff))} (${tokeniserStats.delta.trainHoursDiff > 0 ? '+' : '−'}${Math.abs(tokeniserStats.delta.trainHoursDiff).toFixed(1)}h)`}
                  </b>
                </div>
                <strong>
                  {Math.abs(tokeniserStats.delta.decodeWordsSpeedPct) < 0.05
                    ? '1.00× decode words/s'
                    : `${formatSignedPct(tokeniserStats.delta.decodeWordsSpeedPct)} words/s`}
                </strong>
                <small>
                  Inference words/sec on {currentClassCard.label} · {selectedQuote.label} train:{' '}
                  {formatUsd(tokeniserStats.selected.trainUsd)} vs {formatUsd(tokeniserStats.baseline.trainUsd)}
                </small>
              </div>
            </div>

            {/* Live Vertical Snippet Tokenisation Preview */}
            <div className="bench-tok-preview">
              <div className="bench-tok-preview-head">
                <span>
                  <b>Sample cut ({sampleFixture.label}):</b> <code>{selectedSamplePieces.length} pieces</code> with{' '}
                  <b>{tokeniserStats.selected.shortLabel}</b>
                  {!tokeniserStats.isDefault && (
                    <>
                      {' '}
                      vs <code>{baselineSamplePieces.length} pieces</code> with{' '}
                      <b>{tokeniserStats.baseline.shortLabel}</b> (
                      {samplePieceDiff === 0
                        ? 'same piece count'
                        : `${samplePieceDiff > 0 ? '+' : '−'}${Math.abs(samplePieceDiff)} pieces`}
                      )
                    </>
                  )}
                </span>
                <span className="bench-muted">
                  {tokeniserStats.selected.kind === 'byte-bpe'
                    ? '0% byte fallback (lossless 256-byte base)'
                    : `${tokeniserStats.selected.byteFallbackPct.toFixed(2)}% byte fallback`}
                </span>
              </div>
              <div className="bench-tok-pieces" aria-label="Segmented sample pieces">
                {selectedSamplePieces.map((piece, idx) => (
                  <span key={`${idx}-${piece}`} className="bench-tok-piece">
                    {piece.replace(/ /g, '·')}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* STEP 5 / 6: TEACHING LEG (WITH TRAIN BUTTON), 3 SPEED/COST TIER QUOTES, NAME & CREDITS */}
      <section className="bench-step">
        <h2>
          {quoteStepNumber} · Train your vertical teaching leg, pick your speed vs. cost quote &amp; pay in credits
        </h2>
        <p className="said">
          First, check whether your vertical’s teaching leg is already in the Library (<b>free · $0.00</b>) or click{' '}
          <b>Train</b> to run it from your credit balance. Then choose between our cheapest spot option, a balanced
          middle ground, or an express cluster for the {effectiveFromScratch ? '3-stage from-scratch run' : 'fine-tune'}.
        </p>

        {/* Teaching Leg Breakdown + Per-Vertical "Train" Action */}
        {teachingLeg.items.length > 0 && (
          <div className="bench-teach-box">
            <div className="bench-teach-head">
              <span>
                <b>Vertical Teaching Leg</b> · Writer: <code>{teachingLeg.writer_model}</code> → Verifiers → Grader:{' '}
                <code>{teachingLeg.grader_model}</code>
              </span>
              {teachingLeg.all_cached_free ? (
                <span className="bench-pill-free">
                  {teachingLeg.queued_count ? 'READY / QUEUED · $0.00 extra' : 'FREE · $0.00 (cached in Library)'}
                </span>
              ) : (
                <span className="bench-pill-paid">
                  {teachingLeg.uncached_count} uncached · {formatUsd(teachingLeg.cost_usd)} ({teachingLeg.gpu})
                </span>
              )}
            </div>

            <div className="bench-teach-rows">
              {teachingLeg.items.map((item) => {
                const busy = trainingVertical === item.vertical;
                return (
                  <div className="bench-teach-row" key={`${item.vertical}-${item.label}`}>
                    <span>
                      <b>{item.label}</b> — <em>{item.note}</em>
                    </span>
                    <div className="bench-teach-actions">
                      {item.cached ? (
                        <span className="bench-pill-free">Free ($0.00)</span>
                      ) : item.queued ? (
                        <>
                          <span className="bench-pill-free">
                            Queued{item.job_id ? ` · ${item.job_id.slice(0, 8)}` : ''}
                          </span>
                          {item.job_id && (
                            <button
                              type="button"
                              className="bench-link-btn"
                              disabled={busy}
                              onClick={() => void cancelTeachingLeg(item.vertical, item.job_id!)}
                            >
                              Cancel
                            </button>
                          )}
                        </>
                      ) : (
                        <>
                          <span className="bench-pill-paid">
                            {formatUsd(item.cost_usd)} · {formatDuration(item.hours)} ({formatTokenCount(item.tokens)}{' '}
                            tok)
                          </span>
                          <button
                            type="button"
                            className="bench-train-btn"
                            disabled={busy}
                            onClick={() => void trainTeachingLeg(item.vertical)}
                          >
                            {busy ? 'Checking credits…' : `Train · ${formatUsd(item.cost_usd)}`}
                          </button>
                        </>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {teachNotice && (
              <p className={teachNotice.ok ? 'bench-ok' : 'bench-error'} style={{ marginTop: 10 }}>
                {teachNotice.text}
              </p>
            )}
          </div>
        )}

        {/* Three Time-vs-Cost Compute Tier Cards */}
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
                  <b>{effectiveFromScratch ? '3-stage from scratch' : 'Base fine-tune'}</b> (
                  {formatTokenCount(tier.train_tokens)} tokens)
                  {tier.teaching_usd > 0 ? (
                    <>
                      {' '}
                      · Total with uncached teaching: <b>{formatUsd(tier.total_usd)}</b> (
                      {formatDuration(tier.total_hours)})
                    </>
                  ) : (
                    <>
                      {' '}
                      · Teaching leg: <b>$0.00 (free / queued)</b>
                    </>
                  )}
                </div>
                <div className="bench-quote-sub">{tier.tagline}</div>
              </button>
            );
          })}
        </div>

        {/* Account Credits Status & Top-up */}
        <div className="bench-credit-bar">
          {credits.logged_in ? (
            credits.sufficient ? (
              <>
                <span>
                  <b>Credits available:</b> {formatUsd(credits.remaining_usd)} on your <b>{credits.role_label}</b>{' '}
                  account — covers this <b>{formatUsd(selectedQuote.total_usd)}</b> {selectedQuote.label}{' '}
                  {effectiveFromScratch ? 'from-scratch' : 'fine-tune'} quote.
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

        <div className="bench-field" style={{ marginBottom: effectiveFromScratch ? 0 : 18 }}>
          <label htmlFor="bench-name">Her name</label>
          <input
            id="bench-name"
            type="text"
            value={name}
            placeholder="Jerilderie"
            onChange={(e) => setName(e.target.value)}
          />
        </div>

        {!effectiveFromScratch && (
          <div className="bench-field" style={{ marginTop: 18, marginBottom: 0 }}>
            <label htmlFor="bench-repair">Targeted fine-tune repair (optional)</label>
            <Select id="bench-repair" value={repair} onChange={(e) => setRepair(e.target.value)}>
              <option value="">Nothing — general fitout on your chosen verticals</option>
              {(repairs.data?.targets ?? []).map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label} — {t.question}
                </option>
              ))}
            </Select>
          </div>
        )}
      </section>

      {/* STICKY PREFLIGHT & CREDIT CHECKOUT READOUT */}
      <div className="bench-readout">
        <div className="bench-facts">
          <div className="bench-fact">
            <b>{formatWeightCount(params)}</b>
            <span>{currentClassCard.label} weights</span>
          </div>
          <div className="bench-fact">
            <b>
              {verticalsSummaryLabel.slice(0, 18)}
              {shardedSelectedUserPacks.length > 0 ? ` +${shardedSelectedUserPacks.length} pack` : ''}
            </b>
            <span>{licence} · verticals</span>
          </div>
          {isIntermediate && (
            <div className="bench-fact">
              <b>{tokeniserStats.selected.shortLabel}</b>
              <span>
                {tokeniserStats.selected.bytesPerToken.toFixed(2)} B/tok
                {!tokeniserStats.isDefault
                  ? ` (${formatSignedPct(tokeniserStats.delta.textKbPerSecPct, ' KB/s')})`
                  : ' · default'}
              </span>
            </div>
          )}
          <div className="bench-fact">
            <b>{formatUsd(selectedQuote.total_usd)}</b>
            <span>
              {selectedQuote.label} compute · {formatDuration(selectedQuote.total_hours)}
            </span>
          </div>
          <div
            className="bench-fact"
            title={
              customerPrice
                ? `compute ${formatUsd(customerPrice.au.compute)} + 10% to run the non-profit ${formatUsd(customerPrice.au.margin)}; the card fee is part of the price${customerPrice.au.gst_charged ? `, and GST ${formatUsd(customerPrice.au.gst)} for Australians` : ''}`
                : undefined
            }
          >
            <b>{customerPrice ? formatUsd(customerPrice.au.price) : composing ? '…' : '—'}</b>
            <span>
              {customerPrice
                ? `you pay in Australia · ${formatUsd(customerPrice.elsewhere.price)} elsewhere · includes ${formatUsd(customerPrice.au.margin)} (10%) to run Nothing Up, a not-for-profit`
                : 'your price'}
            </span>
          </div>
          <div className="bench-fact">
            <b>{credits.logged_in ? formatUsd(credits.remaining_usd) : 'Sign in'}</b>
            <span>your credits</span>
          </div>
          <div className="bench-fact">
            <b>{composing ? '…' : bad ? 'no' : sailable ? 'ready' : 'blueprint'}</b>
            <span>preflight</span>
          </div>
        </div>
        {needsMoreCredits ? (
          <a className="bench-sail" href={buyCreditsHref} style={{ textDecoration: 'none' }}>
            Buy credits ({formatUsd(topupAmount)}+)
          </a>
        ) : (
          <button
            type="button"
            className="bench-sail"
            onClick={() => void sail()}
            disabled={Boolean(bad) || !sailable || sailing}
            title={!sailable && sailableReason ? sailableReason : undefined}
          >
            {sailing
              ? 'Sailing…'
              : sailable
                ? `Sail her · ${formatUsd(selectedQuote.total_usd)}`
                : 'Lane gated'}
          </button>
        )}
      </div>

      {!sailable && sailableReason && (
        <p className="bench-callout">
          <b>GPU lane status ({currentClassCard.label} · {currentClassCard.sizeBadge}):</b>{' '}
          {sailableReason.replace(/\.+$/, '')}. You can inspect her exact parameter count, hull, 3-tier quotes, and
          train her teaching leg here now; select <b>Edge (70M)</b> to sail a live model training run today.
        </p>
      )}
      {bad && <p className="bench-error">{bad}</p>}
      {error && (
        <p className="bench-error">
          {error}{' '}
          {error.includes('/settings/billing') && (
            <a href={buyCreditsHref} style={{ color: 'var(--bench-brass)' }}>
              Buy credits →
            </a>
          )}
        </p>
      )}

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
                <button type="button" onClick={() => void cancelJob(job.job_id)} aria-label={`Cancel ${job.text}`}>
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
