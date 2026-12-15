// Shared Factory draft state persisted in sessionStorage so switching Simple <-> Advanced
// or promoting a recipe from "Try before you buy" never loses user selections.

export type SurfaceMode = 'simple' | 'advanced';

export interface FactoryDraft {
  scratchMode: SurfaceMode;
  finetuneMode: SurfaceMode;
  modelClass: 'edge' | 'mobile' | 'on-premise' | 'cloud';
  licence: 'commercial' | 'research';
  verticals: string[];
  shipName: string;
  promotedCorpusNote: string;
  promotedCorpusText?: string;
  promotedTestPrompt?: string;
  promotedLoRARank?: number;
  promotedHullId?: string;
  promotedTokeniserId?: string;
  attachedPipelineIds: string[];
  hfRepoId: string;
  // Continuous 100M -> 7B Simple Scratch state & Advanced handoff spec
  scratchTargetParams?: number;
  scratchTargetTokens?: number;
  scratchTokenRegime?: 'chinchilla' | 'competitive' | 'frontier' | 'custom';
  scratchPurposes?: string[];
  scratchDomainTags?: string[];
  scratchToolCalling?: boolean;
  scratchReasoning?: boolean;
  scratchSpec?: Record<string, unknown>;
  scratchOverrideNote?: string;
}

const KEY = 'nu.factory.draft.v1';

export const DEFAULT_DRAFT: FactoryDraft = {
  scratchMode: 'simple',
  finetuneMode: 'simple',
  modelClass: 'edge',
  licence: 'commercial',
  verticals: ['robotics'],
  shipName: '',
  promotedCorpusNote: '',
  attachedPipelineIds: [],
  hfRepoId: 'Qwen/Qwen2.5-0.5B',
};

export function readFactoryDraft(): FactoryDraft {
  if (typeof window === 'undefined') return { ...DEFAULT_DRAFT };
  try {
    const raw = window.sessionStorage.getItem(KEY);
    if (!raw) return { ...DEFAULT_DRAFT };
    const parsed = JSON.parse(raw) as Partial<FactoryDraft>;
    return { ...DEFAULT_DRAFT, ...parsed };
  } catch {
    return { ...DEFAULT_DRAFT };
  }
}

export function writeFactoryDraft(patch: Partial<FactoryDraft>): FactoryDraft {
  const next = { ...readFactoryDraft(), ...patch };
  if (typeof window !== 'undefined') {
    try {
      window.sessionStorage.setItem(KEY, JSON.stringify(next));
    } catch {
      /* ignore private-mode quota errors */
    }
  }
  return next;
}
