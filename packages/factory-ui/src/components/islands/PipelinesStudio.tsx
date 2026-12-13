// Content & Regional Shard Pipelines Studio (/ends-of-invention/factory/pipelines).
//
// Lets logged-in builders replace or extend Nothing Up's Australian-centric shelves with regional or bespoke corpora
// (e.g. US Healthcare: OpenFDA, ClinicalTrials.gov, HL7 FHIR US Core, PubMed Central OA, HuggingFace datasets,
// GitHub docs, HTTPS feeds, or direct file uploads), run 8-word benchmark decontamination + multi-tokeniser sharding,
// and push deterministic `.npy` + `.bytes` tar chunks straight into Hugging Face shard buckets (`hf://buckets/...`).

import { useCallback, useEffect, useMemo, useState } from 'react';
import '../../styles/bench.css';
import { Select } from '../ui/select';

export interface PipelineSource {
  kind: 'openfda' | 'clinical_trials' | 'pubmed_oa' | 'hf_dataset' | 'github_docs' | 'url_feed' | 'upload';
  label: string;
  rights: string;
  endpoint?: string;
  search?: string;
  condition?: string;
  country?: string;
  query?: string;
  repo_id?: string;
  config?: string;
  split?: string;
  text_field?: string;
  repo?: string;
  branch?: string;
  path_prefix?: string;
  max_files?: number;
  max_records?: number;
  url?: string;
  title?: string;
  upload_id?: string;
  filename?: string;
  chars?: number;
}

export interface ShardManifestSummary {
  pack_id: string;
  store_uri: string;
  manifest_key: string;
  tokeniser_id: string;
  chunks: number;
  files: number;
  bytes: number;
  tokens: number;
}

export interface ContentPipelineRecord {
  pipeline_id: string;
  owner_username: string;
  slug: string;
  name: string;
  template_id?: string | null;
  vertical: 'robotics' | 'agriculture' | 'mining' | 'health' | 'other';
  region: string;
  wing: 'english' | 'knowledge' | 'skills' | 'conversation' | 'character';
  licence_id: string;
  effective_licence: string;
  licence_posture: string;
  commercial_allowed: boolean;
  visibility: 'private' | 'shared';
  target_sizes: string[];
  custom_hf_uri?: string | null;
  sources: PipelineSource[];
  status: 'draft' | 'running' | 'sharded' | 'failed';
  stats?: {
    stage?: string;
    documents?: number;
    volumes?: number;
    chars?: number;
    primary_tokens?: number;
    tokens_by_size?: Record<string, number>;
    chunks_pushed?: number;
    logs?: string[];
  };
  shard_manifests?: Record<string, ShardManifestSummary>;
  error?: string | null;
  updated_at?: string;
  last_run_at?: string | null;
}

export interface PipelineTemplate {
  id: string;
  name: string;
  badge: string;
  vertical: 'robotics' | 'agriculture' | 'mining' | 'health' | 'other';
  region: string;
  wing: 'english' | 'knowledge' | 'skills' | 'conversation' | 'character';
  licence_id: string;
  about: string;
  sources: PipelineSource[];
}

interface ConnectorFieldSchema {
  key: string;
  label: string;
  placeholder: string;
}

interface ConnectorSchema {
  kind: PipelineSource['kind'];
  label: string;
  badge: string;
  default_rights: string;
  about: string;
  fields: ConnectorFieldSchema[];
}

interface LicenceOption {
  id: string;
  label: string;
  posture: string;
  commercial_allowed: boolean;
  shareable: boolean;
}

interface TargetSizeOption {
  id: string;
  label: string;
  tokeniser_id: string;
}

interface CatalogueReply {
  templates?: PipelineTemplate[];
  connectors?: ConnectorSchema[];
  licences?: LicenceOption[];
  target_sizes?: TargetSizeOption[];
  shared_packs?: ContentPipelineRecord[];
}

interface ListPipelinesReply {
  mine?: ContentPipelineRecord[];
  shared?: ContentPipelineRecord[];
  username?: string;
  login?: boolean;
}

interface MutationReply {
  ok?: boolean;
  error?: string;
  login?: boolean;
  pipeline?: ContentPipelineRecord;
}

function formatTokens(n: number | undefined): string {
  if (!n || n <= 0) return '0';
  if (n >= 1_000_000_000) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1e3).toFixed(1)}k`;
  return n.toLocaleString();
}

function defaultConnectorInstance(kind: PipelineSource['kind'], defaultRights: string): PipelineSource {
  switch (kind) {
    case 'openfda':
      return {
        kind: 'openfda',
        label: 'OpenFDA Drug Monographs',
        rights: 'public-domain-us-gov',
        endpoint: 'drug/label',
        search: 'openfda.product_type:"HUMAN PRESCRIPTION DRUG"',
        max_records: 100,
      };
    case 'clinical_trials':
      return {
        kind: 'clinical_trials',
        label: 'ClinicalTrials.gov Studies',
        rights: 'public-domain-us-gov',
        condition: 'cardiology OR oncology',
        country: 'United States',
        max_records: 100,
      };
    case 'pubmed_oa':
      return {
        kind: 'pubmed_oa',
        label: 'PubMed Central Open-Access Articles',
        rights: 'cc-by-4.0',
        query: '("United States" OR "FDA") AND "clinical guideline"',
        max_records: 80,
      };
    case 'hf_dataset':
      return {
        kind: 'hf_dataset',
        label: 'Hugging Face Dataset',
        rights: defaultRights === 'own' ? 'apache-2.0' : defaultRights,
        repo_id: 'KisanVaani/agriculture-qa-english-only',
        config: 'default',
        split: 'train',
        text_field: 'answers',
        max_records: 250,
      };
    case 'github_docs':
      return {
        kind: 'github_docs',
        label: 'GitHub Documentation & Schemas',
        rights: defaultRights === 'own' ? 'apache-2.0' : defaultRights,
        repo: 'HL7/US-Core',
        branch: 'master',
        path_prefix: 'input/pagecontent',
        max_files: 60,
      };
    case 'url_feed':
      return {
        kind: 'url_feed',
        label: 'HTTPS Document / RSS Feed',
        rights: defaultRights,
        url: 'https://www.fda.gov/about-fda/fda-organization/rss.xml',
        title: 'FDA Updates Feed',
      };
    case 'upload':
      return {
        kind: 'upload',
        label: 'Uploaded Document',
        rights: defaultRights,
        upload_id: '',
      };
  }
}

export default function PipelinesStudio() {
  const [catalogue, setCatalogue] = useState<CatalogueReply | null>(null);
  const [mine, setMine] = useState<ContentPipelineRecord[]>([]);
  const [shared, setShared] = useState<ContentPipelineRecord[]>([]);
  const [needsLogin, setNeedsLogin] = useState(false);
  const [username, setUsername] = useState<string | null>(null);

  // Active editor state
  const [editingId, setEditingId] = useState<string>('');
  const [selectedTemplateId, setSelectedTemplateId] = useState<string>('us-healthcare');
  const [name, setName] = useState('US Healthcare & Clinical Pack');
  const [region, setRegion] = useState('US');
  const [vertical, setVertical] = useState<ContentPipelineRecord['vertical']>('health');
  const [wing, setWing] = useState<ContentPipelineRecord['wing']>('knowledge');
  const [licenceId, setLicenceId] = useState('cc-by-4.0');
  const [visibility, setVisibility] = useState<'private' | 'shared'>('private');
  const [targetSizes, setTargetSizes] = useState<string[]>(['70m', '32k-byte-bpe']);
  const [bucketMode, setBucketMode] = useState<'managed' | 'byo'>('managed');
  const [customHfUri, setCustomHfUri] = useState('');
  const [hfToken, setHfToken] = useState('');
  const [sources, setSources] = useState<PipelineSource[]>([]);

  // File upload staging
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadRights, setUploadRights] = useState('own');
  const [busy, setBusy] = useState<'' | 'save' | 'upload' | 'run'>('');
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);

  const loadAll = useCallback(async () => {
    try {
      const [catRes, listRes] = await Promise.all([
        fetch('/api/factory/pipelines/catalogue'),
        fetch('/api/factory/pipelines'),
      ]);
      if (catRes.ok) {
        const catData = (await catRes.json()) as CatalogueReply;
        setCatalogue(catData);
      }
      if (listRes.ok) {
        const listData = (await listRes.json()) as ListPipelinesReply;
        setNeedsLogin(Boolean(listData.login));
        setUsername(listData.username ?? null);
        setMine(listData.mine ?? []);
        setShared(listData.shared ?? []);
      } else if (listRes.status === 401) {
        setNeedsLogin(true);
      }
    } catch {
      // Offline / dev fallback
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // Pre-fill initial template sources once catalogue arrives if user has not started editing yet.
  useEffect(() => {
    if (!catalogue?.templates?.length || editingId || sources.length > 0) return;
    const usHealth = catalogue.templates.find((t) => t.id === 'us-healthcare') ?? catalogue.templates[0];
    if (usHealth) {
      setSelectedTemplateId(usHealth.id);
      setName(usHealth.name);
      setRegion(usHealth.region);
      setVertical(usHealth.vertical);
      setWing(usHealth.wing);
      setLicenceId(usHealth.licence_id);
      setSources(usHealth.sources.map((s) => ({ ...s })));
    }
  }, [catalogue, editingId, sources.length]);

  // Poll every 2.5s whenever one of the user's pipelines is actively running (`fetching` / `sharding` / `pushing_hf`).
  const hasRunning = useMemo(() => mine.some((p) => p.status === 'running'), [mine]);
  useEffect(() => {
    if (!hasRunning) return;
    const timer = window.setInterval(() => {
      void loadAll();
    }, 2500);
    return () => window.clearInterval(timer);
  }, [hasRunning, loadAll]);

  const applyTemplate = useCallback((tpl: PipelineTemplate) => {
    setEditingId('');
    setSelectedTemplateId(tpl.id);
    setName(tpl.name);
    setRegion(tpl.region);
    setVertical(tpl.vertical);
    setWing(tpl.wing);
    setLicenceId(tpl.licence_id);
    setVisibility('private');
    setSources(tpl.sources.map((s) => ({ ...s })));
    setNotice(null);
  }, []);

  const editExisting = useCallback((rec: ContentPipelineRecord) => {
    setEditingId(rec.pipeline_id);
    setSelectedTemplateId(rec.template_id ?? '');
    setName(rec.name);
    setRegion(rec.region);
    setVertical(rec.vertical);
    setWing(rec.wing);
    setLicenceId(rec.licence_id);
    setVisibility(rec.visibility);
    setTargetSizes(rec.target_sizes?.length ? rec.target_sizes : ['70m']);
    if (rec.custom_hf_uri) {
      setBucketMode('byo');
      setCustomHfUri(rec.custom_hf_uri);
    } else {
      setBucketMode('managed');
      setCustomHfUri('');
    }
    setSources(rec.sources.map((s) => ({ ...s })));
    setNotice(null);
  }, []);

  const toggleTargetSize = useCallback((sz: string) => {
    setTargetSizes((prev) => (prev.includes(sz) ? (prev.length > 1 ? prev.filter((x) => x !== sz) : prev) : [...prev, sz]));
  }, []);

  const addConnector = useCallback(
    (kind: PipelineSource['kind']) => {
      if (kind === 'upload') return;
      setSources((prev) => [...prev, defaultConnectorInstance(kind, licenceId)]);
    },
    [licenceId],
  );

  const updateSourceField = useCallback((idx: number, key: string, val: string) => {
    setSources((prev) =>
      prev.map((s, i) => {
        if (i !== idx) return s;
        if (key === 'max_records' || key === 'max_files') {
          return { ...s, [key]: Math.max(1, Number(val.replace(/[^0-9]/g, '')) || 50) };
        }
        return { ...s, [key]: val };
      }),
    );
  }, []);

  const removeSource = useCallback((idx: number) => {
    setSources((prev) => prev.filter((_, i) => i !== idx));
  }, []);

  const saveDraft = useCallback(async (): Promise<ContentPipelineRecord | null> => {
    setBusy('save');
    setNotice(null);
    try {
      const res = await fetch('/api/factory/pipelines/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...(editingId ? { pipeline_id: editingId } : {}),
          template_id: selectedTemplateId || undefined,
          name,
          region,
          vertical,
          wing,
          licence_id: licenceId,
          visibility,
          target_sizes: targetSizes,
          custom_hf_uri: bucketMode === 'byo' ? customHfUri.trim() : null,
          sources: sources.filter((s) => s.kind !== 'upload' || Boolean(s.upload_id)),
        }),
      });
      if (res.status === 401) {
        window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
        return null;
      }
      const data = (await res.json()) as MutationReply;
      if (!data.ok || !data.pipeline) {
        if (data.login) {
          window.location.href = `/login?next=${encodeURIComponent(window.location.pathname)}`;
          return null;
        }
        setNotice({ ok: false, text: data.error ?? 'Could not save pipeline' });
        return null;
      }
      setEditingId(data.pipeline.pipeline_id);
      setSources(data.pipeline.sources);
      setNotice({ ok: true, text: `Saved pipeline "${data.pipeline.name}".` });
      await loadAll();
      return data.pipeline;
    } catch (err: unknown) {
      setNotice({ ok: false, text: String(err) });
      return null;
    } finally {
      setBusy('');
    }
  }, [
    bucketMode,
    customHfUri,
    editingId,
    licenceId,
    loadAll,
    name,
    region,
    selectedTemplateId,
    sources,
    targetSizes,
    vertical,
    visibility,
    wing,
  ]);

  const attachUpload = useCallback(async () => {
    if (!uploadFile) return;
    let pid = editingId;
    if (!pid) {
      const saved = await saveDraft();
      if (!saved) return;
      pid = saved.pipeline_id;
    }
    setBusy('upload');
    setNotice(null);
    try {
      const textBody = await uploadFile.text();
      const res = await fetch('/api/factory/pipelines/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pipeline_id: pid,
          filename: uploadFile.name,
          content: textBody,
          rights: uploadRights,
        }),
      });
      const data = (await res.json()) as MutationReply;
      if (!data.ok || !data.pipeline) {
        setNotice({ ok: false, text: data.error ?? 'Upload failed' });
        return;
      }
      setSources(data.pipeline.sources);
      setUploadFile(null);
      setNotice({ ok: true, text: `Attached ${uploadFile.name} (${textBody.length.toLocaleString()} chars) to "${data.pipeline.name}".` });
      await loadAll();
    } catch (err: unknown) {
      setNotice({ ok: false, text: String(err) });
    } finally {
      setBusy('');
    }
  }, [editingId, loadAll, saveDraft, uploadFile, uploadRights]);

  const runAndPushShards = useCallback(async () => {
    const saved = await saveDraft();
    if (!saved) return;
    setBusy('run');
    setNotice(null);
    try {
      const res = await fetch('/api/factory/pipelines/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          pipeline_id: saved.pipeline_id,
          ...(bucketMode === 'byo' && hfToken.trim() ? { hf_token: hfToken.trim() } : {}),
        }),
      });
      const data = (await res.json()) as MutationReply;
      if (!data.ok || !data.pipeline) {
        setNotice({ ok: false, text: data.error ?? 'Pipeline run refused' });
        return;
      }
      setHfToken(''); // clear ephemeral token from state immediately after dispatch
      setNotice({
        ok: true,
        text: `Pipeline "${data.pipeline.name}" launched — fetching sources, decontaminating, tokenising, and pushing chunks to Hugging Face shards…`,
      });
      await loadAll();
    } catch (err: unknown) {
      setNotice({ ok: false, text: String(err) });
    } finally {
      setBusy('');
    }
  }, [bucketMode, hfToken, loadAll, saveDraft]);

  const deleteOne = useCallback(
    async (pid: string) => {
      await fetch('/api/factory/pipelines/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ pipeline_id: pid }),
      });
      if (editingId === pid) setEditingId('');
      await loadAll();
    },
    [editingId, loadAll],
  );

  const [editorMode, setEditorMode] = useState<'visual' | 'yaml'>('visual');
  const [yamlText, setYamlText] = useState<string>('');
  const [yamlStatus, setYamlStatus] = useState<{ ok: boolean; text: string } | null>(null);

  const FALLBACK_TEMPLATES: PipelineTemplate[] = useMemo(
    () => [
      {
        id: 'us-healthcare',
        name: 'US Healthcare & Clinical Pack',
        badge: 'OpenFDA · ClinicalTrials · PubMed OA',
        vertical: 'health',
        region: 'US',
        wing: 'knowledge',
        licence_id: 'public-domain-us-gov',
        about: 'US Federal public-domain drug labels, active trials, and open-access clinical medicine.',
        sources: [
          { kind: 'openfda', label: 'OpenFDA Drug Monographs', rights: 'public-domain-us-gov', endpoint: 'drug/label' },
          { kind: 'pubmed_oa', label: 'PubMed Central OA', rights: 'cc-by-4.0', query: 'clinical guidelines[Title]' },
        ],
      },
      {
        id: 'robotics-ros2',
        name: 'Robotics & ROS 2 Systems Pack',
        badge: 'ROS 2 · PX4 · MAVLink',
        vertical: 'robotics',
        region: 'GLOBAL',
        wing: 'skills',
        licence_id: 'apache-2.0',
        about: 'Apache-2.0 robotics documentation, flight-stack manuals, and telemetry schemas.',
        sources: [
          { kind: 'github_docs', label: 'ROS 2 Documentation', rights: 'apache-2.0', repo: 'ros2/ros2_documentation', branch: 'rolling' },
        ],
      },
      {
        id: 'ag-usda',
        name: 'Agriculture & Agronomy Pack',
        badge: 'USDA · FAO · Open Agronomy',
        vertical: 'agriculture',
        region: 'US',
        wing: 'knowledge',
        licence_id: 'public-domain-us-gov',
        about: 'Soil, irrigation, and crop-science technical handbooks cleared for commercial use.',
        sources: [
          { kind: 'url_feed', label: 'USDA Technical Notes', rights: 'public-domain-us-gov', url: 'https://www.nrcs.usda.gov/' },
        ],
      },
      {
        id: 'blank-custom',
        name: 'Blank Custom Pipeline',
        badge: 'Bring Your Own Sources',
        vertical: 'other',
        region: 'GLOBAL',
        wing: 'knowledge',
        licence_id: 'own',
        about: 'Start from scratch with your own uploaded files, GitHub docs, or Hugging Face datasets.',
        sources: [],
      },
    ],
    [],
  );

  const FALLBACK_LICENCES: LicenceOption[] = useMemo(
    () => [
      { id: 'public-domain-us-gov', label: 'US Federal Public Domain (17 U.S.C. § 105)', posture: 'commercial_clean', commercial_allowed: true, shareable: true },
      { id: 'cc0-1.0', label: 'CC0 1.0 Public Domain', posture: 'commercial_clean', commercial_allowed: true, shareable: true },
      { id: 'apache-2.0', label: 'Apache-2.0', posture: 'commercial_clean', commercial_allowed: true, shareable: true },
      { id: 'mit', label: 'MIT Licence', posture: 'commercial_clean', commercial_allowed: true, shareable: true },
      { id: 'cc-by-4.0', label: 'CC BY 4.0 (Commercial + Attribution)', posture: 'commercial_attributed', commercial_allowed: true, shareable: true },
      { id: 'own', label: 'Own Private Corpus (Private only)', posture: 'commercial_clean', commercial_allowed: true, shareable: false },
    ],
    [],
  );

  const FALLBACK_CONNECTORS: ConnectorSchema[] = useMemo(
    () => [
      { kind: 'openfda', label: 'OpenFDA API', badge: 'US Gov PD', default_rights: 'public-domain-us-gov', about: 'Drug monographs and adverse-event labels.', fields: [] },
      { kind: 'github_docs', label: 'GitHub Docs', badge: 'Markdown / Code', default_rights: 'apache-2.0', about: 'Ingest docs trees from a public GitHub repo.', fields: [] },
      { kind: 'hf_dataset', label: 'Hugging Face Dataset', badge: 'Parquet / JSONL', default_rights: 'apache-2.0', about: 'Pull a public Hugging Face dataset split.', fields: [] },
      { kind: 'url_feed', label: 'HTTPS Feed', badge: 'SSRF-Guarded', default_rights: 'cc-by-4.0', about: 'Fetch public documentation over HTTPS.', fields: [] },
    ],
    [],
  );

  const templates = catalogue?.templates?.length ? catalogue.templates : FALLBACK_TEMPLATES;
  const connectorDefs = useMemo(
    () => ((catalogue?.connectors?.length ? catalogue.connectors : FALLBACK_CONNECTORS)).filter((c) => c.kind !== 'upload'),
    [catalogue?.connectors, FALLBACK_CONNECTORS],
  );
  const licences = catalogue?.licences?.length ? catalogue.licences : FALLBACK_LICENCES;
  const sizeOptions = catalogue?.target_sizes ?? [
    { id: 'auto', label: 'Auto (Canonical .jsonl + lazy Scratch/HF sharding)', tokeniser_id: 'auto' },
    { id: '70m', label: 'Edge 70M (16k SPM-BPE)', tokeniser_id: '' },
    { id: '500m', label: 'Fred Emery 500M (Unified 32k Byte-BPE)', tokeniser_id: '' },
    { id: '32k-byte-bpe', label: 'Unified 32k Regex Byte-BPE', tokeniser_id: '' },
  ];

  const buildLocalYaml = useCallback(() => {
    const kindToUses: Record<string, string> = {
      openfda: 'nothingup/openfda@v1',
      clinical_trials: 'nothingup/clinical-trials@v1',
      pubmed_oa: 'nothingup/pubmed-oa@v1',
      hf_dataset: 'nothingup/hf-dataset@v1',
      github_docs: 'nothingup/github-docs@v1',
      url_feed: 'nothingup/url-feed@v1',
      upload: 'nothingup/uploads@v1',
    };
    const srcLines = (sources.length ? sources : [{ kind: 'upload', label: 'my-docs', rights: 'own-private' }]).map((s) => {
      const uses = kindToUses[s.kind] || 'nothingup/uploads@v1';
      return `  - uses: ${uses}\n    name: ${s.label || s.kind}\n    with:\n      rights: ${s.rights || licenceId || 'apache-2.0'}`;
    });
    const tokList = targetSizes.length ? targetSizes.join(', ') : 'auto';
    return [
      `name: ${name || 'custom-domain-pack'}`,
      `region: ${region || 'GLOBAL'}`,
      `vertical: ${vertical}`,
      `wing: ${wing}`,
      `licence_posture: commercial_clean`,
      `visibility: ${visibility}`,
      `destination: ${bucketMode === 'byo' && customHfUri ? customHfUri : 'managed'}`,
      ``,
      `sources:`,
      ...srcLines,
      ``,
      `steps:`,
      `  - uses: nothingup/decontaminate-8gram@v1`,
      `  - uses: nothingup/shard@v1`,
      `    with:`,
      `      tokenisers: [${tokList}]`,
    ].join('\n');
  }, [name, region, vertical, wing, visibility, bucketMode, customHfUri, sources, licenceId, targetSizes]);

  const openYamlMode = useCallback(() => {
    setYamlText(buildLocalYaml());
    setYamlStatus(null);
    setEditorMode('yaml');
  }, [buildLocalYaml]);

  const validateYaml = useCallback(async () => {
    setYamlStatus(null);
    if (/\n\s*(run|shell|script|cmd|exec)\s*:/i.test(`\n${yamlText}`)) {
      setYamlStatus({ ok: false, text: 'Forbidden arbitrary execution key (`run`/`shell`/`cmd`). Use vetted `uses: nothingup/<step>@v1` only.' });
      return;
    }
    try {
      const res = await fetch('/api/factory/pipelines/yaml', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action: 'parse', yaml: yamlText }),
      });
      if (res.ok) {
        const data = (await res.json()) as { ok?: boolean; error?: string; yaml?: string };
        if (data.ok) {
          if (data.yaml) setYamlText(data.yaml);
          setYamlStatus({ ok: true, text: 'Valid pipeline.yaml — zero-RCE & SPDX commercial_clean checks passed.' });
        } else {
          setYamlStatus({ ok: false, text: data.error || 'YAML validation failed.' });
        }
        return;
      }
    } catch { /* offline fallback below */ }
    if (!/^\s*name\s*:/m.test(yamlText) || !/^\s*sources\s*:/m.test(yamlText)) {
      setYamlStatus({ ok: false, text: 'YAML must include top-level `name:` and `sources:` keys.' });
    } else {
      setYamlStatus({ ok: true, text: 'Local lint passed (zero-RCE & required keys present; start `thorp dash` for full server validation).' });
    }
  }, [yamlText]);

  return (
    <div className="bench" data-testid="pipelines-studio">
      <header className="bench-head" style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'flex-start', gap: 16 }}>
        <div style={{ maxWidth: 720 }}>
          <div className="bench-kicker">The Factory · Content &amp; HF Shard Pipelines</div>
          <h1>Build your own content pipeline</h1>
          <p>
            Spin up regional or bespoke domain packs using our visual builder or declarative GitHub Actions-style{' '}
            <code>pipeline.yaml</code>. Every pipeline compiles licence-audited canonical <code>.jsonl</code> first and
            auto-shards for both Nothing Up Byte-BPE and open Hugging Face tokenisers.
          </p>
          {needsLogin && (
            <p className="bench-callout">
              <b>Browse starter templates freely:</b>{' '}
              <a href="/login?next=/factory/pipelines">Sign in</a> to save custom pipelines, upload
              documents, and push shards to Hugging Face.
            </p>
          )}
        </div>
        <div
          role="group"
          aria-label="Pipeline editor mode"
          style={{ display: 'inline-flex', border: '1px solid rgba(201, 162, 74, 0.35)', background: 'rgba(11, 10, 9, 0.85)' }}
        >
          <button
            type="button"
            aria-pressed={editorMode === 'visual'}
            onClick={() => setEditorMode('visual')}
            style={{
              padding: '7px 14px', border: 0, cursor: 'pointer', fontSize: 11, letterSpacing: '0.1em', textTransform: 'uppercase',
              background: editorMode === 'visual' ? '#c9a24a' : 'transparent',
              color: editorMode === 'visual' ? '#14100a' : '#a8977a',
              fontWeight: editorMode === 'visual' ? 600 : 500,
            }}
          >
            Visual
          </button>
          <button
            type="button"
            aria-pressed={editorMode === 'yaml'}
            onClick={openYamlMode}
            style={{
              padding: '7px 14px', border: 0, borderLeft: '1px solid rgba(201, 162, 74, 0.25)', cursor: 'pointer', fontSize: 11, letterSpacing: '0.1em', textTransform: 'uppercase',
              background: editorMode === 'yaml' ? '#c9a24a' : 'transparent',
              color: editorMode === 'yaml' ? '#14100a' : '#a8977a',
              fontWeight: editorMode === 'yaml' ? 600 : 500,
            }}
          >
            pipeline.yaml
          </button>
        </div>
      </header>

      {editorMode === 'yaml' && (
        <section className="bench-step">
          <h2>Declarative <code>pipeline.yaml</code> (Zero-RCE)</h2>
          <p className="said">
            Version this file in Git and reuse the exact same licence-verified dataset across <b>Train From Scratch</b>{' '}
            and <b>Fine-Tune</b> (Nothing Up or Hugging Face models). Arbitrary shell <code>run:</code> keys are rejected.
          </p>
          <textarea
            value={yamlText}
            onChange={(e) => setYamlText(e.target.value)}
            rows={18}
            spellCheck={false}
            style={{
              width: '100%',
              background: '#080706',
              color: '#e8dcc4',
              border: '1px solid rgba(201, 162, 74, 0.28)',
              padding: '12px 14px',
              fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace',
              fontSize: 12.5,
              lineHeight: 1.55,
            }}
          />
          <div className="bench-actions" style={{ marginTop: 12 }}>
            <button type="button" className="bench-sail" onClick={() => void validateYaml()}>
              Lint &amp; Validate YAML
            </button>
            <button
              type="button"
              className="bench-tool"
              onClick={() => {
                void navigator.clipboard?.writeText(yamlText);
                setYamlStatus({ ok: true, text: 'Copied pipeline.yaml to clipboard.' });
              }}
            >
              Copy YAML
            </button>
            <button
              type="button"
              className="bench-tool"
              onClick={() => {
                const blob = new Blob([yamlText], { type: 'text/yaml' });
                const a = document.createElement('a');
                a.href = URL.createObjectURL(blob);
                a.download = `${(name || 'pipeline').toLowerCase().replace(/[^a-z0-9-]+/g, '-')}.pipeline.yaml`;
                a.click();
              }}
            >
              Download .yaml
            </button>
          </div>
          {yamlStatus && <p className={yamlStatus.ok ? 'bench-ok' : 'bench-error'}>{yamlStatus.text}</p>}
        </section>
      )}

      {/* STEP 1: REGIONAL & DOMAIN STARTER TEMPLATES */}
      <section className="bench-step">
        <h2>1 · Pick a regional starter template, or start blank</h2>
        <p className="said">
          Choose a pre-wired regional pack (every source already screened against No-Derivatives and copyleft traps) and
          tailor its queries, or start from a blank custom pipeline.
        </p>
        <div className="bench-tok-grid">
          {templates.map((tpl) => {
            const active = !editingId && selectedTemplateId === tpl.id;
            return (
              <button
                key={tpl.id}
                type="button"
                className="bench-class"
                aria-pressed={active}
                onClick={() => applyTemplate(tpl)}
              >
                <div className="bench-class-top">
                  <strong>{tpl.name}</strong>
                  <b className="bench-badge">{tpl.region}</b>
                </div>
                <span>{tpl.badge}</span>
                <em>{tpl.about}</em>
              </button>
            );
          })}
        </div>
      </section>

      {/* STEP 2: IDENTITY, LICENCE, VISIBILITY & HF SHARD DESTINATION */}
      <section className="bench-step">
        <h2>2 · Name, licence, visibility &amp; Hugging Face shard destination</h2>
        <p className="said">
          Packs stay <b>Private</b> to your account{username ? ` (${username})` : ''} by default, or can be{' '}
          <b>Shared</b> with the community when every connector carries an open public SPDX licence.
        </p>

        <div className="bench-grid2">
          <div className="bench-field">
            <label htmlFor="pipe-name">Pipeline / pack name</label>
            <input
              id="pipe-name"
              type="text"
              value={name}
              placeholder="US Healthcare & Clinical Pack"
              onChange={(e) => setName(e.target.value)}
            />
          </div>

          <div className="bench-field">
            <label htmlFor="pipe-region">Region / jurisdiction tag</label>
            <input
              id="pipe-region"
              type="text"
              value={region}
              placeholder="US, UK, EU, AU, Global…"
              onChange={(e) => setRegion(e.target.value)}
            />
          </div>

          <div className="bench-field">
            <label htmlFor="pipe-vertical">Focus vertical</label>
            <Select
              id="pipe-vertical"
              value={vertical}
              onChange={(e) => setVertical(e.target.value as ContentPipelineRecord['vertical'])}
            >
              <option value="health">Health</option>
              <option value="robotics">Robotics</option>
              <option value="agriculture">Agriculture</option>
              <option value="mining">Mining</option>
              <option value="other">Other / Custom</option>
            </Select>
          </div>

          <div className="bench-field">
            <label htmlFor="pipe-wing">Library wing placement</label>
            <Select
              id="pipe-wing"
              value={wing}
              onChange={(e) => setWing(e.target.value as ContentPipelineRecord['wing'])}
            >
              <option value="knowledge">Knowledge (manuals, clinical guides, monographs)</option>
              <option value="skills">Skills (schemas, FHIR/MAVLink JSON, code, APIs)</option>
              <option value="english">English prose</option>
              <option value="conversation">Conversation &amp; QA</option>
            </Select>
          </div>

          <div className="bench-field">
            <label htmlFor="pipe-licence">Primary licence</label>
            <Select id="pipe-licence" value={licenceId} onChange={(e) => setLicenceId(e.target.value)}>
              {licences.map((lic) => (
                <option key={lic.id} value={lic.id}>
                  {lic.label}
                </option>
              ))}
            </Select>
          </div>

          <div className="bench-field">
            <span className="bench-label">Pack visibility</span>
            <div className="bench-tools">
              <button
                type="button"
                className="bench-tool"
                aria-pressed={visibility === 'private'}
                onClick={() => setVisibility('private')}
              >
                Private (your account only)
              </button>
              <button
                type="button"
                className="bench-tool"
                aria-pressed={visibility === 'shared'}
                onClick={() => setVisibility('shared')}
              >
                Shared in Library (open-licence)
              </button>
            </div>
          </div>
        </div>

        <div className="bench-field" style={{ marginTop: 10 }}>
          <span className="bench-label">Tokenisers to shard for (packed into tar chunks &amp; pushed per size)</span>
          <div className="bench-tools">
            {sizeOptions.map((sz) => (
              <button
                key={sz.id}
                type="button"
                className="bench-tool"
                aria-pressed={targetSizes.includes(sz.id)}
                onClick={() => toggleTargetSize(sz.id)}
              >
                {targetSizes.includes(sz.id) ? '✓ ' : ''}
                {sz.label}
              </button>
            ))}
          </div>
        </div>

        <div className="bench-field" style={{ marginTop: 14, marginBottom: 0 }}>
          <span className="bench-label">Hugging Face shard bucket destination</span>
          <div className="bench-tools">
            <button
              type="button"
              className="bench-tool"
              aria-pressed={bucketMode === 'managed'}
              onClick={() => setBucketMode('managed')}
            >
              Nothing Up Managed HF Bucket (default · namespace isolated)
            </button>
            <button
              type="button"
              className="bench-tool"
              aria-pressed={bucketMode === 'byo'}
              onClick={() => setBucketMode('byo')}
            >
              Bring Your Own HF Bucket + Token
            </button>
          </div>

          {bucketMode === 'byo' && (
            <div className="bench-grid2" style={{ marginTop: 12 }}>
              <div className="bench-field" style={{ marginBottom: 0 }}>
                <label htmlFor="pipe-hf-uri">Your Hugging Face bucket URI</label>
                <input
                  id="pipe-hf-uri"
                  type="text"
                  value={customHfUri}
                  placeholder="hf://buckets/your-org/us-healthcare-shards"
                  onChange={(e) => setCustomHfUri(e.target.value)}
                />
              </div>
              <div className="bench-field" style={{ marginBottom: 0 }}>
                <label htmlFor="pipe-hf-token">
                  Ephemeral HF write token (used in-memory for push only — never saved)
                </label>
                <input
                  id="pipe-hf-token"
                  type="password"
                  value={hfToken}
                  placeholder="hf_..."
                  onChange={(e) => setHfToken(e.target.value)}
                />
              </div>
            </div>
          )}
        </div>
      </section>

      {/* STEP 3: SOURCE CONNECTORS & FILE UPLOADS */}
      <section className="bench-step">
        <h2>3 · Configure declarative connectors &amp; upload documents</h2>
        <p className="said">
          Combine live public APIs (OpenFDA, ClinicalTrials.gov, PubMed Central OA), Hugging Face datasets, GitHub
          repositories, HTTPS feeds, and your own uploaded files. Every text passes 8-word benchmark decontamination
          before tokenisation.
        </p>

        <div className="bench-tools" style={{ marginBottom: 16 }}>
          {connectorDefs.map((conn) => (
            <button
              key={conn.kind}
              type="button"
              className="bench-tool"
              onClick={() => addConnector(conn.kind)}
            >
              + {conn.label}
            </button>
          ))}
        </div>

        {sources.length === 0 ? (
          <p className="bench-note">No connectors added yet — click a connector above or upload a file below.</p>
        ) : (
          <div className="bench-pipe-sources">
            {sources.map((src, idx) => {
              const schema = (catalogue?.connectors ?? []).find((c) => c.kind === src.kind);
              return (
                <div key={`${src.kind}-${idx}`} className="bench-pipe-source">
                  <div className="bench-pipe-source-head">
                    <div>
                      <b className="bench-badge">{src.kind}</b>{' '}
                      <input
                        type="text"
                        className="bench-inline-input"
                        value={src.label}
                        aria-label={`Source ${idx + 1} label`}
                        onChange={(e) => updateSourceField(idx, 'label', e.target.value)}
                      />
                    </div>
                    <div className="bench-teach-actions">
                      <Select
                        value={src.rights}
                        aria-label={`Source ${idx + 1} licence`}
                        className="bench-inline-select"
                        onChange={(e) => updateSourceField(idx, 'rights', e.target.value)}
                      >
                        {licences.map((lic) => (
                          <option key={lic.id} value={lic.id}>
                            {lic.id}
                          </option>
                        ))}
                      </Select>
                      <button type="button" className="bench-link-btn" onClick={() => removeSource(idx)}>
                        Remove
                      </button>
                    </div>
                  </div>

                  {src.kind === 'upload' ? (
                    <p className="bench-note" style={{ marginTop: 6 }}>
                      Uploaded file: <code>{src.filename ?? src.upload_id}</code>
                      {src.chars ? ` (${src.chars.toLocaleString()} chars)` : ''}
                    </p>
                  ) : (
                    <div className="bench-pipe-fields">
                      {(schema?.fields ?? []).map((f) => {
                        const rawVal = (src as unknown as Record<string, unknown>)[f.key];
                        return (
                          <div key={f.key} className="bench-field" style={{ marginBottom: 0 }}>
                            <label>{f.label}</label>
                            <input
                              type="text"
                              value={rawVal !== undefined && rawVal !== null ? String(rawVal) : ''}
                              placeholder={f.placeholder}
                              onChange={(e) => updateSourceField(idx, f.key, e.target.value)}
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Direct File Upload Box */}
        <div className="bench-teach-box" style={{ marginTop: 18, marginBottom: 0 }}>
          <div className="bench-teach-head">
            <span>
              <b>Upload your own documents</b> (<code>.txt</code>, <code>.md</code>, <code>.jsonl</code>,{' '}
              <code>.csv</code>, <code>.json</code> / OpenAPI)
            </span>
          </div>
          <div className="bench-grid2" style={{ alignItems: 'end' }}>
            <div className="bench-field" style={{ marginBottom: 0 }}>
              <label htmlFor="pipe-upload-file">Choose file</label>
              <input
                id="pipe-upload-file"
                type="file"
                accept=".txt,.md,.markdown,.jsonl,.csv,.json,.yaml,.yml"
                onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
              />
            </div>
            <div className="bench-actions">
              <div className="bench-field" style={{ marginBottom: 0, flex: 1 }}>
                <label htmlFor="pipe-upload-rights">File licence</label>
                <Select
                  id="pipe-upload-rights"
                  value={uploadRights}
                  onChange={(e) => setUploadRights(e.target.value)}
                >
                  {licences.map((lic) => (
                    <option key={lic.id} value={lic.id}>
                      {lic.label}
                    </option>
                  ))}
                </Select>
              </div>
              <button
                type="button"
                className="bench-train-btn"
                disabled={!uploadFile || busy !== ''}
                onClick={() => void attachUpload()}
              >
                {busy === 'upload' ? 'Uploading…' : 'Attach file'}
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* STICKY ACTION READOUT */}
      <div className="bench-readout">
        <div className="bench-facts">
          <div className="bench-fact">
            <b>{region || 'Custom'}</b>
            <span>{vertical} · {wing}</span>
          </div>
          <div className="bench-fact">
            <b>{sources.length}</b>
            <span>source connector{sources.length === 1 ? '' : 's'}</span>
          </div>
          <div className="bench-fact">
            <b>{targetSizes.join(' + ')}</b>
            <span>shard tokenisers</span>
          </div>
          <div className="bench-fact">
            <b>{visibility}</b>
            <span>{bucketMode === 'byo' ? 'BYO HF bucket' : 'Managed HF bucket'}</span>
          </div>
        </div>

        <div className="bench-actions">
          {needsLogin ? (
            <a className="bench-sail" href="/login?next=/factory/pipelines" style={{ textDecoration: 'none' }}>
              Sign in to build &amp; push →
            </a>
          ) : (
            <>
              <button
                type="button"
                className="bench-tool"
                disabled={busy !== ''}
                onClick={() => void saveDraft()}
              >
                {busy === 'save' ? 'Saving…' : editingId ? 'Update draft' : 'Save draft'}
              </button>
              <button
                type="button"
                className="bench-sail"
                disabled={busy !== '' || sources.length === 0}
                onClick={() => void runAndPushShards()}
              >
                {busy === 'run' ? 'Launching push…' : 'Build & Push to HF Shards'}
              </button>
            </>
          )}
        </div>
      </div>

      {notice && <p className={notice.ok ? 'bench-ok' : 'bench-error'}>{notice.text}</p>}

      {/* SAVED USER PIPELINES & HF SHARD MANIFESTS */}
      {mine.length > 0 && (
        <section className="bench-ships">
          <h2>Your content pipelines &amp; HF shards</h2>
          <p className="said">
            Every sharded pack below is ready to attach in Step 3 of the Beginner or Intermediate Bench.
          </p>
          <div className="bench-pipe-cards">
            {mine.map((p) => {
              const manifests = Object.entries(p.shard_manifests ?? {});
              const logs = p.stats?.logs ?? [];
              return (
                <div key={p.pipeline_id} className="bench-pipe-card">
                  <div className="bench-pipe-source-head">
                    <div>
                      <strong>{p.name}</strong>{' '}
                      <span className="bench-badge">
                        {p.region} · {p.vertical} · {p.visibility}
                      </span>
                    </div>
                    <div className="bench-teach-actions">
                      <span className={p.status === 'sharded' ? 'bench-pill-free' : 'bench-pill-paid'}>
                        {p.status === 'running' ? `Running (${p.stats?.stage ?? 'working'})…` : p.status.toUpperCase()}
                      </span>
                      <button type="button" className="bench-link-btn" onClick={() => editExisting(p)}>
                        Edit
                      </button>
                      {p.status === 'sharded' && (
                        <>
                          <a
                            className="bench-link-btn"
                            href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                          >
                            Use in Beginner →
                          </a>
                          <a
                            className="bench-link-btn"
                            href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                          >
                            Use in Intermediate →
                          </a>
                        </>
                      )}
                      <button type="button" className="bench-link-btn" onClick={() => void deleteOne(p.pipeline_id)}>
                        Delete
                      </button>
                    </div>
                  </div>

                  <div className="bench-muted" style={{ marginTop: 4 }}>
                    Licence: {p.effective_licence} · {p.sources.length} connector{p.sources.length === 1 ? '' : 's'}
                    {p.stats?.documents ? ` · ${p.stats.documents.toLocaleString()} docs` : ''}
                    {p.stats?.primary_tokens ? ` · ${formatTokens(p.stats.primary_tokens)} tokens sharded` : ''}
                  </div>

                  {p.error && <p className="bench-error">{p.error}</p>}

                  {manifests.length > 0 && (
                    <div className="bench-pipe-manifests">
                      {manifests.map(([sz, mf]) => (
                        <div key={sz} className="bench-pipe-manifest-row">
                          <code>{sz}</code>
                          <span>
                            {formatTokens(mf.tokens)} tok · {mf.chunks} chunk{mf.chunks === 1 ? '' : 's'} →{' '}
                            <code>
                              {mf.store_uri}/{mf.manifest_key}
                            </code>
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  {logs.length > 0 && (
                    <details className="bench-samples" style={{ marginTop: 6 }}>
                      <summary>Pipeline build &amp; HF shard push log ({logs.length} lines)</summary>
                      <pre>{logs.join('\n')}</pre>
                    </details>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* COMMUNITY SHARED SHARD PACKS */}
      {shared.length > 0 && (
        <section className="bench-ships">
          <h2>Community shared HF shard packs</h2>
          <p className="said">Openly licensed regional and domain packs already sharded and available in the Bench.</p>
          <ul>
            {shared.map((p) => (
              <li key={p.pipeline_id}>
                <b>
                  {p.name} ({p.region} · {p.effective_licence})
                </b>
                <span>
                  {formatTokens(p.stats?.primary_tokens)} tokens · by {p.owner_username}
                </span>
                <a
                  className="bench-link-btn"
                  href={`/factory/scratch?mode=simple&pack=${encodeURIComponent(p.pipeline_id)}`}
                >
                  Use in Bench →
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
