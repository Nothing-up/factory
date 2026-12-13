// The shapes the JSON API returns, in one place (18 November, audit 5.10: 237 of 253 response bodies are
// `unknown` in the generated schema, and every island kept its own interface or an untyped `useApi`).
//
// Two kinds of entry:
//   - a response the generated schema types (`components['schemas'][...]`): re-exported through `Open`;
//   - one it does not (the OpenAPI says `unknown`): ONE interface here, per endpoint, naming the top-level
//     fields the backend sends and the pages read (from server.py and the consumers; no live read was made).
//
// `Open<T>` keeps the named fields typed and every other field `unknown`. As the schemas gain response
// models, delete the interface here and point the alias at the generated type.

import type { components } from '../types/api.gen';
import type { ShapeValue } from '../components/islands/ShapeFields';
import type { Release } from '../components/islands/SizeRelease';
import type { CompetitorStar } from '../scripts/views/competitor';
import type {
  FacesInput,
  ForecastBand,
  LeaderboardBoardEntry,
  LeaderboardCandidate,
  LeaderboardReference,
  LeaderboardShip,
  LeaderboardTableRow,
  ReasoningInput,
  SmokingPoint,
  SmokingReferenceItem,
} from '../scripts/views/leaderboard-main';
import type {
  ArcAi2Row,
  ArcBandReasoningInput,
  IfevalRow,
  StepsConfig,
  StepsTableRow,
  TenTimesRow,
} from '../scripts/views/leaderboard-steps';

type S = components['schemas'];
/** T with every field it does not name left open (`unknown`). */
export type Open<T> = T & { [key: string]: unknown };

// ---- typed by the generated schema ------------------------------------------------------------------

/** GET /api/ladder: the sizes, their runs, the queue, the harbours and the labs. The schema makes a rung's
 *  `name` optional; the server always sets it (the size's title), and every page reads it as a string. */
export type LadderData = Open<S['LadderResponse'] & { rungs: (S['LadderRung'] & { name: string })[] }>;
/** GET /api/runs: one row per run. */
export type RunRow = Open<S['RunSummary'] & { ship_key?: string | null; ship?: string | null; preset?: string | null }>;
/** GET /api/chat/models: one row per model the console can talk to. */
export type ChatModelRow = Open<S['ChatModel']>;

// ---- untyped in the schema: one interface per endpoint ---------------------------------------------

/** One sailing of a ship (a run, one per seed), as GET /api/ships lists it. */
export interface Sailing {
  run_id: string;
  name: string | null;
  label: string | null;
  seed: number | null;
  status: string;
  started: string | null;
  tokens_seen: number | null;
  wall_minutes: number | null;
  /** the Forgotten Tomes score, bits per byte in English (lower is better) */
  ft_en: number | null;
  [key: string]: unknown;
}

/** GET /api/ships: a ship with its sailings and how they did. */
export interface ShipRow {
  key: string;
  name?: string;
  preset?: string | null;
  subtitle?: string | null;
  archived?: boolean;
  expedition?: string | null;
  role: string | null;
  base_key: string | null;
  sailings: Sailing[];
  ft_en_mean: number | null;
  ft_en_best: number | null;
  started: string | null;
  latest: string | null;
  [key: string]: unknown;
}

/** GET /api/expeditions: an expedition (a goal and the voyages sailed for it). */
export interface ExpeditionRow {
  key: string;
  name: string;
  goal: string;
  status: string;
  runs: unknown[];
  ships: unknown[];
  plan: unknown[];
  stop: { max_runs: number; [key: string]: unknown };
  [key: string]: unknown;
}

/** GET /api/leaderboard: the best of each class on the climb to chaining two facts. */
export interface LeaderboardData {
  threshold?: number;
  noise?: number;
  table: (LeaderboardTableRow & StepsTableRow & Record<string, unknown>)[];
  ships?: LeaderboardShip[];
  board?: LeaderboardBoardEntry[];
  reference?: LeaderboardReference[];
  candidates?: Record<string, LeaderboardCandidate[]>;
  size_classes?: unknown;
  faces?: FacesInput & { [key: string]: unknown };
  reasoning?: ReasoningInput & ArcBandReasoningInput & { name?: string; about?: string; [key: string]: unknown };
  arc_ai2?: { chance?: number; rows?: ArcAi2Row[] };
  ifeval?: { prompts?: number; rows?: IfevalRow[] };
  steps?: StepsConfig;
  ten_times?: TenTimesRow[];
  tests?: { key: string; name: string }[];
  logic?: unknown;
  [key: string]: unknown;
}

/** GET /api/smoking_qwen: the forecast that a model a tenth of Qwen's size chains two facts. */
export interface SmokingQwenData {
  target: { model: string; params: number; chaining_lift: number | null; [key: string]: unknown };
  thorp?: {
    points?: SmokingPoint[];
    linear?: ForecastBand | null;
    bending?: ForecastBand | null;
  } | null;
  smoke_at: number;
  classes_above_noise: unknown[];
  forecastable: boolean;
  backtest?: { test: string; actual: number; linear?: ForecastBand; bending?: ForecastBand }[];
  noise?: number;
  threshold?: number;
  hardest?: string | null;
  p_range_linear?: number | null;
  p_range_bending?: number | null;
  reference?: SmokingReferenceItem[];
  range?: { model: string; label: string; params: number; scored: boolean; chaining_lift?: number; smoke_at?: number; linear?: ForecastBand | null; bending?: ForecastBand | null }[];
  [key: string]: unknown;
}

// ---- GET /api/class_charters (hand-written types moved out of SizeCharters.tsx) ----
export type Reading = { name: string; run_id: string | null; status: string; value: number | null };
export type Setting = { name: string; value: string };
export type DeltaRow = { param: string; label: string; words: string; removed: boolean };
export type Variant = {
  key: string; name: string; role: 'control' | 'arm'; settings: Setting[]; spec: string | null;
  why: string; expect: string; state: string; voyages: Reading[];
  rigged: boolean; label: string | null; metric: string; better: 'lower' | 'higher'; bar: string | null;
  kind: 'base' | 'experiment' | 'rigged'; proves: string[];
  version?: number | null; seeds?: number[]; delta_rows?: DeltaRow[];
  verdict?: string | null; reading?: { values: number[]; diff: number | null; noise: number | null; lone: boolean } | null;
  own?: { metric: string; better: string; bar: string | null; values: number[] } | null;
};
export type ValueRow = {
  param: string; label: string; gloss: string; kind: string; master_row: string | null; value: unknown; words: string; written: boolean;
  allowed?: unknown;
  hull_default: string | null; state: 'signed' | 'open' | 'default'; evidence_arm: string | null; evidence_runs: string[];
  signed_by: string | null; signed_words: string | null; signed_at: string | null; note: string;
  component: { name: string; status: string; backends: string[] } | null;
};
export type VersionInfo = { version: number; parent: number | null; status: 'draft' | 'current' | 'retired'; note: string; label?: string | null; made_by: string; made_at: string; voyages: number; arms: number };
export type ValueFamily = { key: string; name: string; gloss: string; groups: string[]; params: number };
export type ValueGroup = { key: string; name: string; family?: string; archived?: boolean; params: ValueRow[] };
export type Values = { version: number; tally: Record<string, number>; jobs?: { job: string; needs: string[]; fixed: boolean; building: boolean; params: { param: string; label: string; words: string; state: string }[] }[]; shape: ShapeValue; groups: ValueGroup[]; families?: ValueFamily[] };
export type CharterVersions = {
  current: number | null; viewing?: number; against?: string; versions: VersionInfo[];
  sails?: { expedition: string; version: number }[];
  values: Values | null;
  findings?: { param: string; status: string; finding: string }[];
};
export type Charter = { key: string; name: string; aim: string; bar: string; metric: string; better: 'lower' | 'higher'; words: string; variants: Variant[] };
export type Field = { key: string; name: string; group: string; value: string | null; locked: boolean; drifted: boolean; goals: string[] };
export type Finding = { key: string; topic: string; status: 'measured' | 'not measured' | 'open'; finding: string; detail: string; metric: string | null; next: string | null; readings: Reading[] };
export type Benchmark = { key: string; name: string; metric: string; better: 'lower' | 'higher'; unit: string; about: string; bar_model: string | null; bar_value: number | null; bar_basis: string; best: number | null; best_run: string | null; read_by: number };
/** GET /api/class_charters: one size's charter versions, their arms and the rows the page draws. */
export type ClassChartersData = { size: string; charters: Charter[]; findings: Finding[]; benchmarks: Benchmark[]; base_fields: Field[]; charter_versions?: CharterVersions | null; release?: Release | null; [key: string]: unknown };

/** GET /api/goal_ladder: the goal sets of one size. */
export interface GoalLadderData {
  size: string;
  version: number | null;
  sets: Record<string, { version: number; kind: string; held_out: unknown; body: Record<string, unknown> }>;
  [key: string]: unknown;
}

/** GET /api/personas: the persona vectors read from a model (or `found: false`). */
export interface PersonasData {
  model: string;
  found: boolean;
  layer?: number;
  width?: number;
  traits?: string[];
  master?: unknown;
  norms?: Record<string, number>;
  projection_on_plain?: Record<string, number>;
  cosine_on_plain?: Record<string, number>;
  vectors?: Record<string, number[]>;
  read_at?: string | null;
  [key: string]: unknown;
}

/** GET /api/discoveries: the goals, waypoints, tricks and stars the fleet has found. */
export interface DiscoveriesData {
  tricks?: unknown[];
  waypoints?: unknown[];
  known_tricks?: unknown[];
  known_heads?: unknown[];
  stars?: (CompetitorStar & Record<string, unknown>)[];
  [key: string]: unknown;
}

// ---- moved from scripts/types.ts (deleted 18 November) ---------------------------------------------

/** A metric series is [steps, values], as /api/metrics returns it. */
export type Series = number[][];

export type Metrics = Record<string, Series>;
