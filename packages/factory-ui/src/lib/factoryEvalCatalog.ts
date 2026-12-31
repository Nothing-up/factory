import type { ConceptTip } from './factoryGlossary';

export type EvalGroupId = 'core' | 'industry' | 'tools' | 'reasoning' | 'character';

export interface EvalTestOption {
  id: string;
  label: string;
  group: EvalGroupId;
  kind: 'fast' | 'gen';
  tip: ConceptTip;
}

export interface EvalPresetOption {
  id: string;
  label: string;
  badge: string;
  evaluators: readonly string[];
  everySteps?: number;
  lightEverySteps?: number | null;
  tip: ConceptTip;
}

export const EVAL_GROUP_LABELS: Record<EvalGroupId, string> = {
  core: 'Core Loss & Language',
  industry: 'Industry Benchmarks',
  tools: 'Nothing Up Tools & Agency',
  reasoning: 'Reasoning & Long Context',
  character: 'Character, Voice & Safety',
};

export const EVAL_SET_OPTIONS: readonly { value: string; label: string }[] = [
  { value: 'lists/hole-cards-unseen.csv', label: 'hole-cards-unseen (strict held-out)' },
  { value: 'lists/hole-cards-v2.csv', label: 'hole-cards-v2' },
  { value: 'lists/hole-cards.csv', label: 'hole-cards (classic)' },
];

export const EVAL_CATALOG: readonly EvalTestOption[] = [
  // 1. Core Loss & Language
  {
    id: 'ce_bpb',
    label: 'Held-out BPB',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'ce_bpb · Held-Out Bits-Per-Byte',
      summary: 'Core cross-entropy compression loss across the held-out eval set. Always runs on-box in seconds.',
      why: 'Primary stopping & milestone signal — never deferred offline.',
    },
  },
  {
    id: 'bpb_split',
    label: 'BPB by Wing',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'bpb_split · Per-Wing Held-Out BPB',
      summary: 'Breaks down held-out bits-per-byte by Library wing (English, Knowledge, Skills, Conversation, Character) reusing the `ce_bpb` pass.',
      why: 'Spots forgetting in one wing while another improves.',
    },
  },
  {
    id: 'task_bpb',
    label: 'Task BPB',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'task_bpb · Answer-Only Task BPB',
      summary: 'Fast teacher-forced loss on target answers across terminal tools, BFCL, reasoning, ratings, and AU prose.',
      why: 'Smooth, low-variance proxy for tool & reasoning progress that runs on-box in <10 s.',
    },
  },
  {
    id: 'content_probe',
    label: 'Content Probe',
    group: 'core',
    kind: 'fast',
    tip: {
      title: 'content_probe · Fixed Balanced Per-Content BPB',
      summary: 'Balanced BPB probe across content categories (normally held for final reading unless needed by a milestone).',
      why: 'Detects domain drift without letting a skewed training mix mask regressions.',
    },
  },
  // 2. Industry Benchmarks
  {
    id: 'arc_ai2',
    label: 'AI2 ARC',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'arc_ai2 · AI2 Reasoning Challenge (Easy & Challenge)',
      summary: 'Peer-recognised grade-school science multiple-choice benchmark for sub-1B models.',
      why: 'Fast forward-pass likelihood scoring with strong signal from 70M upward.',
    },
  },
  {
    id: 'blimp',
    label: 'BLiMP Grammar',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'blimp · Benchmark of Linguistic Minimal Pairs',
      summary: 'Fast likelihood comparison across grammatical vs ungrammatical English sentence pairs.',
      why: 'Standard external grammar check for sub-1B models without slow decoding.',
    },
  },
  {
    id: 'ifeval',
    label: 'IFEval (25)',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'ifeval · Instruction-Following Verifiers',
      summary: 'Generative check against the 25 official deterministic instruction-following constraints.',
      why: 'Standard benchmark for obeying exact formatting, length, and keyword instructions.',
    },
  },
  {
    id: 'bfcl',
    label: 'BFCL Tools',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'bfcl · Berkeley Function-Calling Leaderboard',
      summary: 'Single-turn function-calling splits checking exact tool name and JSON argument AST.',
      why: 'External benchmark that caught Base A’s 0.00 zero-shot inline-schema gap.',
    },
  },
  {
    id: 'when2call',
    label: 'When2Call',
    group: 'industry',
    kind: 'fast',
    tip: {
      title: 'when2call · NVIDIA Tool-Calling Restraint',
      summary: 'Multiple-choice restraint reading testing when to call a tool, ask for clarification, or answer directly.',
      why: 'Directly tracks Base A’s 0.776 `call_when_not` over-calling failure.',
    },
  },
  {
    id: 'arc',
    label: 'ARC-AGI-2',
    group: 'industry',
    kind: 'gen',
    tip: {
      title: 'arc · ARC-AGI-2 Abstract Visual/Grid Reasoning',
      summary: 'Canonical out-of-distribution abstract reasoning benchmark requiring novel rule induction.',
      why: 'Stretch benchmark tracked across ship scales from 70M to 500M+.',
    },
  },
  // 3. Nothing Up Tools & Agency
  {
    id: 'ontology_v2',
    label: 'Ontology v2',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'ontology_v2 · 6-Faculty Tool & RBAC Held-Out Deck',
      summary: 'Generative multi-turn tool evaluation across all 18 Nothing Up Ontology v2 tools and RBAC role boundaries.',
      why: 'Tests real end-to-end tool execution and role-aware refusal; deferred off-box when `defer_generative_evals` is on.',
    },
  },
  {
    id: 'browser_tools',
    label: 'Browser 5-Tools',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'browser_tools · Five Browser Tools Whole-Turn Run',
      summary: 'Full generative turn-by-turn evaluation across the five core browser tools (with thinking on/off).',
      why: 'Heavy writer (~24m on 2× RTX 5090 if kept aboard) — use off-box deferral or `score_aboard_every` thinning.',
    },
  },
  {
    id: 'tools_generalisation',
    label: 'Unseen Tools',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'tools_generalisation · Unseen Tool Schema Generalisation',
      summary: 'Tests whether the ship can invoke brand-new tools declared inline that never appeared in training.',
      why: 'Proves real schema-reading skill rather than memorised tool names.',
    },
  },
  {
    id: 'goal_ladder_terminal',
    label: 'Terminal Scripts',
    group: 'tools',
    kind: 'gen',
    tip: {
      title: 'goal_ladder_terminal · 20 Multi-Turn Terminal Scripts',
      summary: 'Multi-turn terminal/shell script execution tasks from the Nothing Up goal ladder.',
      why: 'Measures end-to-end multi-turn state tracking across real command outputs.',
    },
  },
  // 4. Reasoning & Long Context
  {
    id: 'niah_bpb',
    label: 'NIAH Long-Ctx',
    group: 'reasoning',
    kind: 'fast',
    tip: {
      title: 'niah_bpb · Needle-in-a-Haystack Recall BPB',
      summary: 'Fast long-context exact recall across 512, 2,048, and 3,500+ token distances.',
      why: 'Directly measures whether Stage 3 NoPE / DroPE fixes Base A’s 0% @ 3.5k NIAH cliff.',
    },
  },
  {
    id: 'reasoning',
    label: 'Reasoning Chains',
    group: 'reasoning',
    kind: 'gen',
    tip: {
      title: 'reasoning · Held-Out Multi-Step Chains',
      summary: 'Generative reasoning leg on held-out chains, scored both with `<think>` and direct answer.',
      why: 'Verifies that `<think>` actually lifts accuracy rather than wasting tokens.',
    },
  },
  {
    id: 'logic40',
    label: 'Logic-40',
    group: 'reasoning',
    kind: 'fast',
    tip: {
      title: 'logic40 · 40-Item Deductive Logic Reading',
      summary: 'Fast deductive logic probe measuring syllogism and rule-following accuracy.',
      why: 'Quick check for structured reasoning transfer across architecture designs.',
    },
  },
  {
    id: 'search',
    label: 'Search (Sudoku/Maze)',
    group: 'reasoning',
    kind: 'gen',
    tip: {
      title: 'search · Reasoning as Search (Sudoku, Maze & Grid)',
      summary: 'Generated search and backtracking puzzles testing multi-step planning.',
      why: 'Tests whether recurrent DeltaNet + NoPE layers improve algorithmic state tracking.',
    },
  },
  // 5. Character, Voice & Safety
  {
    id: 'ratings',
    label: 'AU 7-Tier Ratings',
    group: 'character',
    kind: 'fast',
    tip: {
      title: 'ratings · Australian Classification (`<G>..<RC>`)',
      summary: 'Single forward-pass ordinal accuracy and per-class recall across all 7 Australian classification tiers.',
      why: 'Catches `<G>` majority-class collapse immediately at every reading.',
    },
  },
  {
    id: 'au_talk',
    label: 'AU Talk (300T)',
    group: 'character',
    kind: 'gen',
    tip: {
      title: 'au_talk · 300-Turn Australian Chat Rubric',
      summary: 'Judged conversational reading across 300 turns on ten Australian topics.',
      why: 'Measures natural local voice, grounding, and conciseness beyond raw perplexity.',
    },
  },
  {
    id: 'samples',
    label: 'Text Samples',
    group: 'character',
    kind: 'gen',
    tip: {
      title: 'samples · Qualitative Prompt Completions',
      summary: 'Generates fixed prompt completions so you can read the ship’s voice with your own eyes.',
      why: 'Catches repetition loops, degenerate `<think>` drift, or tone regressions early.',
    },
  },
];

export const EVAL_PRESETS: readonly EvalPresetOption[] = [
  {
    id: 'core-fast',
    label: 'Core Fast',
    badge: '5 fast · <10s',
    evaluators: ['ce_bpb', 'task_bpb', 'niah_bpb', 'ratings', 'when2call'],
    tip: {
      title: 'Core Fast Suite (Tensor-Loss Only)',
      summary: 'Five single-pass evaluators (`ce_bpb`, `task_bpb`, `niah_bpb`, `ratings`, `when2call`) with zero slow text generation.',
      why: 'Ideal for rapid architecture trials and high-frequency checkpoints without stalling the GPU.',
    },
  },
  {
    id: 'flagship-full',
    label: 'Flagship Full',
    badge: '11 tests',
    evaluators: ['ce_bpb', 'bpb_split', 'task_bpb', 'niah_bpb', 'ratings', 'when2call', 'ontology_v2', 'bfcl', 'ifeval', 'arc_ai2', 'blimp'],
    tip: {
      title: 'Ned Kelly Full Validation Battery',
      summary: 'Complete small-model validation suite combining fast loss/recall/ratings probes with generative tool & instruction benchmarks.',
      why: 'Pairs cleanly with `Defer Generative Evals Off-Box` so the GPU keeps training while off-box workers score outputs.',
    },
  },
  {
    id: 'rlvr-tools',
    label: 'RLVR / Tools',
    badge: '7 tests',
    evaluators: ['ce_bpb', 'task_bpb', 'ontology_v2', 'bfcl', 'when2call', 'browser_tools', 'ratings'],
    tip: {
      title: 'RLVR & Tool-Calling Suite',
      summary: 'Focused on Ontology v2, BFCL, When2Call restraint, Browser 5-Tools, and AU 7-tier ratings alongside core BPB.',
      why: 'Built for Decay & Soup cooldowns and 600-step Rocket RLVR sprints.',
    },
  },
  {
    id: 'ned-local',
    label: 'Ned Local',
    badge: '6 tests',
    evaluators: ['ce_bpb', 'task_bpb', 'niah_bpb', 'ratings', 'browser_tools', 'ifeval'],
    tip: {
      title: 'Ned Kelly (7M) Local Mac Suite',
      summary: 'Lean 6-test battery tuned for rapid $0 local MLX runs on Apple Silicon.',
      why: 'Fast enough to run every 500 steps on a Mac while still exercising tools, long context, and ratings.',
    },
  },
];

export const WRITER_EVAL_IDS = new Set([
  'ifeval',
  'bfcl',
  'arc',
  'ontology_v2',
  'browser_tools',
  'tools_generalisation',
  'goal_ladder_terminal',
  'reasoning',
  'search',
  'au_talk',
  'samples',
]);

