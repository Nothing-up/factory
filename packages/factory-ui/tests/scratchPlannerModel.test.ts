import { describe, it, expect } from 'vitest';
import {
  allocateLibrary,
  buildSimpleScratchSpec,
  competitiveTokenBudgets,
  computeContinuousScratchQuotes,
  stageBounds,
  controlTokensFor,
  detectControlTokenStandard,
  OFFLINE_LIBRARY_TREE,
  paramsToSlider,
  sliderToParams,
  synthesizeHull,
  WING_KEYS,
} from '../src/lib/scratchPlannerModel';

describe('Simple Scratch planner (100M -> 7B)', () => {
  it('maps log slider endpoints cleanly between 100M and 7B', () => {
    expect(sliderToParams(0)).toBe(100_000_000);
    expect(sliderToParams(1000)).toBe(7_000_000_000);
    expect(sliderToParams(paramsToSlider(500_000_000))).toBe(500_000_000);
    expect(sliderToParams(paramsToSlider(1_000_000_000))).toBe(1_000_000_000);
  });

  it('synthesizes FP8-aligned deep-and-thin 4:1 GDN+NoPE hulls (Option C at 100M) with AdamW across 100M-7B', () => {
    for (const target of [100e6, 250e6, 500e6, 1e9, 2e9, 3e9, 4e9, 7e9]) {
      const hull = synthesizeHull(target);
      expect(hull.model.width % 128).toBe(0);
      expect(hull.model.layers).toBeGreaterThanOrEqual(25);
      expect(hull.model.layers % 5).toBe(0);
      expect(hull.model.head_dim).toBe(128);
      expect(hull.model.attn_gate).toBe('softplus');
      expect(hull.model.value_residual).toBe(true);
      expect(hull.optim.name).toBe('adamw');
      expect('muon' in hull.optim).toBe(false);
      expect(hull.ffnHidden % 128).toBe(0);
      expect(hull.model.positions).toBe('nope');
      expect(hull.model.pattern).toContain('deltanet:neg_eigval');
    }
    const h100 = synthesizeHull(100e6);
    expect(h100.model.layers).toBe(25);
    expect(h100.model.width).toBe(512);
    expect(h100.model.heads).toBe(4);
    expect(h100.model.kv_heads).toBe(2);
    expect(h100.ffnHidden).toBe(1408);
    expect(h100.tokeniserPreset).toBe('byte-bpe-32k');
    expect(synthesizeHull(1e9).tokeniserPreset).toBe('byte-bpe-49k');
    expect(synthesizeHull(7e9).tokeniserPreset).toBe('byte-bpe-65k');
  });

  it('trims oversized English wing for a 100M model while keeping curated shelves whole', () => {
    const plan = allocateLibrary(OFFLINE_LIBRARY_TREE, {
      targetTokens: 2_000_000_000,
      licence: 'commercial',
      purposes: ['general-assistant'],
      domainTags: [],
      selectedWings: ['english'],
      pinnedBookcases: [],
      excludedBookcases: [],
    });
    const eng = plan.wings.find((w) => w.key === 'english')!;
    expect(eng.status).toBe('trimmed');
    expect(eng.allocatedTokens).toBe(2_000_000_000);
    const auLit = eng.rooms.flatMap((r) => r.bookcases).find((b) => b.bookcaseKey === 'english/australian-english/literature')!;
    expect(auLit.state).toBe('included');
    expect(auLit.allocatedTokens).toBe(auLit.availableTokens);
  });

  it('surfaces honest Library population gap for 7B competitive target without blocking', () => {
    const hull = synthesizeHull(7_000_000_000);
    const comp = competitiveTokenBudgets(hull.actualParams).competitive;
    const plan = allocateLibrary(OFFLINE_LIBRARY_TREE, {
      targetTokens: comp.tokens,
      licence: 'commercial',
      purposes: ['coding', 'science-reference'],
      domainTags: ['robotics'],
      selectedWings: [...WING_KEYS],
      pinnedBookcases: [],
      excludedBookcases: [],
    });
    expect(plan.hasGap).toBe(true);
    expect(plan.gapNotice).toContain('populated');
    const quotes = computeContinuousScratchQuotes(hull.actualParams, comp.tokens, 'balanced');
    const spec = buildSimpleScratchSpec({
      name: 'test-7b',
      hull,
      targetTokens: comp.tokens,
      licence: 'commercial',
      purposes: ['coding'],
      domainTags: ['robotics'],
      plan,
      selectedQuote: quotes.selected_quote,
    });
    expect((spec.phases as unknown[]).length).toBe(3);
    expect((spec.model as { layers: number }).layers).toBe(40);
  });

  it('generates and detects control token standards based on toolCalling and reasoning toggles', () => {
    const both = controlTokensFor('nothingup-qwen3', { toolCalling: true, reasoning: true });
    expect(both).toContain('<tool_call>');
    expect(both).toContain('<think>');
    expect(detectControlTokenStandard(both)).toBe('nothingup-qwen3');

    const noTools = controlTokensFor('nothingup-qwen3', { toolCalling: false, reasoning: true });
    expect(noTools).not.toContain('<tool_call>');
    expect(noTools).toContain('<think>');

    const harmony = controlTokensFor('harmony', { toolCalling: true, reasoning: true });
    expect(harmony).toContain('<|call|>');
    expect(harmony).toContain('<|channel|>analysis');
    expect(detectControlTokenStandard(harmony)).toBe('harmony');
  });
  it('quotes a 100M balanced run at Ned Kelly\'s measured rate and splits stages 62/26/12', () => {
    const hull = synthesizeHull(100e6);
    const q = computeContinuousScratchQuotes(hull.actualParams, 100e9, 'balanced').selected_quote;
    expect(Math.abs(q.tok_per_sec - 340_000)).toBeLessThan(5_000);
    expect(q.total_usd).toBeGreaterThan(160);
    expect(q.total_usd).toBeLessThan(175);
    expect(stageBounds(100e9)).toEqual([62e9, 88e9, 100e9]);
  });
});
