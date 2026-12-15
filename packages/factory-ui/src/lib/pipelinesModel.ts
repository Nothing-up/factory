// Pure domain models, presets, and helpers extracted from components/islands/PipelinesStudio.tsx.

export type PipelineModality = 'text' | 'image' | 'audio';

export interface PipelineSource {
  kind: 'openfda' | 'clinical_trials' | 'pubmed_oa' | 'hf_dataset' | 'github_docs' | 'url_feed' | 'upload' | 'media_upload' | 'azure_blob';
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
  image_field?: string;
  audio_field?: string;
  modalities?: string;
  uri?: string;
  prefix?: string;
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
  modalities?: PipelineModality[];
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
  modalities?: PipelineModality[];
  about: string;
  sources: PipelineSource[];
}

export interface ConnectorFieldSchema {
  key: string;
  label: string;
  placeholder: string;
}

export interface ConnectorSchema {
  kind: PipelineSource['kind'];
  label: string;
  badge: string;
  default_rights: string;
  about: string;
  fields: ConnectorFieldSchema[];
}

export interface LicenceOption {
  id: string;
  label: string;
  posture: string;
  commercial_allowed: boolean;
  shareable: boolean;
}

export interface TargetSizeOption {
  id: string;
  label: string;
  tokeniser_id: string;
}

export interface CatalogueReply {
  templates?: PipelineTemplate[];
  connectors?: ConnectorSchema[];
  licences?: LicenceOption[];
  target_sizes?: TargetSizeOption[];
  shared_packs?: ContentPipelineRecord[];
}

export interface ListPipelinesReply {
  mine?: ContentPipelineRecord[];
  shared?: ContentPipelineRecord[];
  username?: string;
  login?: boolean;
}

export interface MutationReply {
  ok?: boolean;
  error?: string;
  login?: boolean;
  pipeline?: ContentPipelineRecord;
}

export function formatTokens(n: number | undefined): string {
  if (!n || n <= 0) return '0';
  if (n >= 1_000_000_000) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1_000_000) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1e3).toFixed(1)}k`;
  return n.toLocaleString();
}

export function defaultConnectorInstance(kind: PipelineSource['kind'], defaultRights: string): PipelineSource {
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
    case 'media_upload':
      return {
        kind: 'media_upload',
        label: 'Multimodal Media + JSONL Bundle',
        rights: defaultRights,
        upload_id: '',
        modalities: 'text,image',
      };
    case 'azure_blob':
      return {
        kind: 'azure_blob',
        label: 'Azure Blob Storage Pack',
        rights: defaultRights,
        uri: 'az://nothingup-data/datasets/my-pack',
        prefix: '',
        max_records: 500,
      };
  }
}
