import {
  EVAL_CATALOG,
  EVAL_GROUP_LABELS,
  EVAL_PRESETS,
  EVAL_SET_OPTIONS,
  FIELD_TIPS,
  FITOUT_OPTIONS,
  WRITER_EVAL_IDS,
  type BaseId,
  type EvalGroupId,
  type EvalPresetOption,
  type FitoutId,
  type ShipClassConfig,
  type ShipClassId,
} from '../../lib/factoryGlossary';
import { Select } from '../ui/select';
import { Tip } from './FactoryPrimitives';

export interface EvalVerifierSectionProps {
  scratchOnly: boolean;
  experimentsOnly: boolean;
  shipClass: ShipClassConfig;
  shipClassId: ShipClassId;
  baseId: BaseId;
  activeBase: { code: string; label: string };
  fitoutId: FitoutId;
  rl: Record<string, unknown> | null;
  evalTests: string[];
  evalEverySteps: number;
  evalLightSteps: number;
  scoreAboardEvery: number;
  evalSet: string;
  applyEvalPreset: (preset: EvalPresetOption) => void;
  toggleEvalTest: (testId: string) => void;
  setEvalField: (key: string, value: unknown) => void;
  setLightEvalSteps: (steps: number) => void;
  setScoreAboardEvery: (n: number) => void;
}

/**
 * Card 6 (or 5 in scratchOnly mode) of Factory.tsx: Pretraining & Post-Training Scoring & Evals.
 */
export function EvalVerifierSection({
  scratchOnly,
  experimentsOnly,
  shipClass,
  shipClassId,
  baseId,
  activeBase,
  fitoutId,
  rl,
  evalTests,
  evalEverySteps,
  evalLightSteps,
  scoreAboardEvery,
  evalSet,
  applyEvalPreset,
  toggleEvalTest,
  setEvalField,
  setLightEvalSteps,
  setScoreAboardEvery,
}: EvalVerifierSectionProps) {
  const fastCount = evalTests.filter((id) => !WRITER_EVAL_IDS.has(id)).length;
  const genCount = evalTests.filter((id) => WRITER_EVAL_IDS.has(id)).length;
  const isPretrainRun = fitoutId === 'pretrain' && baseId !== 'base-a';
  const fitoutLabel = FITOUT_OPTIONS.find((f) => f.id === fitoutId)?.label ?? fitoutId;
  const rlSteps = rl ? Number(rl.steps ?? 600) : 0;
  const rlVerifierCount = rl && Array.isArray(rl.verifiers) ? rl.verifiers.length : 0;
  const quickSteps =
    fitoutId === 'rocket-rlvr'
      ? [50, 100, 150, 200, 300, 600]
      : fitoutId === 'decay-soup'
        ? [500, 1000, 2000, 3200, 6400]
        : [500, 1000, 2500, 5000, 10000, 15000];

  const renderEvalEditor = (scopeLabel: string) => (
    <>
      <div className="ff-segrow">
        {EVAL_PRESETS.map((preset) => {
          const isActive =
            evalTests.length === preset.evaluators.length &&
            preset.evaluators.every((id) => evalTests.includes(id));
          return (
            <Tip key={preset.id} tip={preset.tip}>
              <button
                type="button"
                className={`ff-seg${isActive ? ' active' : ''}`}
                onClick={() => applyEvalPreset(preset)}
              >
                <span>{preset.label}</span>
                <span className="ff-segbadge">{preset.badge}</span>
              </button>
            </Tip>
          );
        })}
      </div>

      <div className="ff-numgrid ff-eval-grid">
        <label className="ff-field">
          <Tip tip={FIELD_TIPS['eval.every_steps']}>
            <span className="ff-lbl">Full Eval Every (Steps)</span>
          </Tip>
          <input
            type="number"
            step={fitoutId === 'rocket-rlvr' ? 50 : 500}
            min={10}
            value={evalEverySteps}
            onChange={(e) => setEvalField('every_steps', Math.max(10, Number(e.target.value) || 500))}
          />
        </label>

        <label className="ff-field">
          <Tip tip={FIELD_TIPS['eval.light_every_steps']}>
            <span className="ff-lbl">Light Pulse (ce_bpb)</span>
          </Tip>
          <Select
            value={String(evalLightSteps)}
            onChange={(e) => setLightEvalSteps(Number(e.target.value))}
          >
            <option value="0">Off (full only)</option>
            <option value="100">Every 100 steps</option>
            <option value="250">Every 250 steps</option>
            <option value="500">Every 500 steps</option>
            <option value="1000">Every 1,000 steps</option>
            <option value="2000">Every 2,000 steps</option>
          </Select>
        </label>

        <label className="ff-field">
          <Tip tip={FIELD_TIPS['eval.score_aboard_every']}>
            <span className="ff-lbl">Writer Thinning</span>
          </Tip>
          <Select
            value={String(scoreAboardEvery)}
            onChange={(e) => setScoreAboardEvery(Number(e.target.value))}
          >
            <option value="1">Every reading (1×)</option>
            <option value="2">Every 2nd reading (2×)</option>
            <option value="4">Every 4th reading (4×)</option>
            <option value="8">Every 8th reading (8×)</option>
          </Select>
        </label>

        <label className="ff-field">
          <Tip tip={FIELD_TIPS['eval.sets']}>
            <span className="ff-lbl">Held-Out Set</span>
          </Tip>
          <Select
            value={evalSet}
            onChange={(e) => setEvalField('sets', [e.target.value])}
          >
            {EVAL_SET_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </Select>
        </label>
      </div>

      <div className="ff-eval-cadence">
        <span className="ff-eval-cadence-lbl">Quick cadence ({scopeLabel}):</span>
        {quickSteps.map((steps) => (
          <button
            key={steps}
            type="button"
            className={`ff-cadence-pill${evalEverySteps === steps ? ' active' : ''}`}
            onClick={() => setEvalField('every_steps', steps)}
          >
            {steps >= 1000 ? `${steps / 1000}k` : steps}
          </button>
        ))}
      </div>

      <div className="ff-eval-groups">
        {(['core', 'industry', 'tools', 'reasoning', 'character'] as EvalGroupId[]).map((groupId) => {
          const tests = EVAL_CATALOG.filter((t) => t.group === groupId);
          return (
            <div key={groupId} className="ff-eval-group">
              <span className="ff-eval-group-lbl">{EVAL_GROUP_LABELS[groupId]}</span>
              <div className="ff-chips">
                {tests.map((test) => {
                  const on = evalTests.includes(test.id);
                  return (
                    <Tip key={test.id} tip={test.tip}>
                      <button
                        type="button"
                        className={`ff-vchip ff-eval-chip${on ? ' active' : ''}`}
                        onClick={() => toggleEvalTest(test.id)}
                      >
                        <span>
                          {on ? '✓ ' : '+ '}
                          {test.label}
                        </span>
                        <span className={`ff-eval-kind ff-eval-kind-${test.kind}`}>{test.kind}</span>
                      </button>
                    </Tip>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>
    </>
  );

  return (
    <section className="ff-card bay">
      <div className="ff-cardhead">
        <Tip tip={FIELD_TIPS['eval.section']}>
          <h2 className="ff-cardtitle">{scratchOnly ? '5' : '6'}. Scoring &amp; Evals</h2>
        </Tip>
        <div className="ff-cardhead-right">
          <span className="ff-cardsub">
            {evalTests.length} test{evalTests.length === 1 ? '' : 's'} ({fastCount} fast · {genCount} gen) · every{' '}
            {evalEverySteps.toLocaleString()} steps
            {evalLightSteps > 0 ? ` · light @ ${evalLightSteps.toLocaleString()}` : ''}
          </span>
        </div>
      </div>

      <div className="ff-subblock">
        <div className="ff-subhead">
          <span className="smallcaps">
            {experimentsOnly ? `Pretraining Scoring · ${shipClass.shortName}` : `Pretraining Scoring · ${activeBase.label} (${activeBase.code})`}
          </span>
          {baseId === 'base-a' ? (
            <span className="ff-badge locked">Completed · Locked</span>
          ) : isPretrainRun ? (
            <span className="ff-badge good">Active Run</span>
          ) : (
            <span className="ff-badge">Defined on Pretrain Base</span>
          )}
        </div>

        {isPretrainRun ? (
          renderEvalEditor('Pretrain Base')
        ) : baseId === 'base-a' ? (
          <div className="ff-lockbar">
            <span>
              <strong>{activeBase.label}</strong> (<code>{activeBase.code}</code>) ran full pretraining
              evals{' '}
              <strong>
                {shipClassId === 'ned-7m'
                  ? 'every 3,000 steps on local MLX'
                  : '~every 15,000 steps (~60 readings across 909k steps)'}
              </strong>{' '}
              against <code>hole-cards-unseen</code> (<code>ce_bpb</code>, <code>bpb_split</code>,{' '}
              <code>browser_tools</code> aboard, <code>ifeval</code>, <code>bfcl</code>, <code>ratings</code>).
            </span>
          </div>
        ) : (
          <p className="ff-muted-note">
            Pretraining scoring runs on the <strong>Pretrain Base</strong> stage (default: every{' '}
            {shipClassId === 'ned-7m' ? '500' : shipClassId === 'emery-500m' ? '10,000' : '5,000'} steps
            {shipClassId === 'ned-7m' ? '' : ', ce_bpb light pulse every 1,000'}). Switch to{' '}
            <strong>Pretrain Base</strong> in Section 2 to edit it.
          </p>
        )}
      </div>

      <div className="ff-subblock ff-subblock-post">
        <div className="ff-subhead">
          <span className="smallcaps">
            Post-Training Scoring · {isPretrainRun ? 'Decay & Soup / Rocket RLVR' : fitoutLabel}
          </span>
          {!isPretrainRun ? (
            <span className="ff-badge good">
              {fitoutId === 'rocket-rlvr'
                ? `Active · ${rlSteps} RL steps (${rlVerifierCount} live verifiers)`
                : 'Active Run'}
            </span>
          ) : (
            <span className="ff-badge">Inactive on Pretrain Base</span>
          )}
        </div>

        {!isPretrainRun ? (
          renderEvalEditor(fitoutId === 'rocket-rlvr' ? `${fitoutLabel} (${rlSteps} steps)` : fitoutLabel)
        ) : (
          <p className="ff-muted-note">
            Post-training scoring activates when you choose <strong>Decay &amp; Soup</strong> (cooldown evals every ~1k–6.4k steps) or{' '}
            <strong>Rocket RLVR</strong> (600-step sprint evals every ~100 steps + live per-step verifiers) in Section 2.
          </p>
        )}
      </div>
    </section>
  );
}
