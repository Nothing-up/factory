/**
 * Train the 300k in this tab (18 November): the workshop's bench, with both lanes.
 *
 * Lane A builds the weights: a seeded random init, pretraining on the recruit's page, then the marked
 * turns of the tool lessons. Lane B takes the factory's checkpoint and teaches it the move directly.
 * Both watch the loss, and both watch the model *speak* — a greedy sample every fifty steps — because
 * a curve with no sample is the kind of number this project exists to distrust.
 *
 * The reading is the payoff: eight of the twenty-four held-out items in `reading.json`, generated,
 * parsed for the move, counted against chance (16.7%) and the keyword floor (70.8%). It is taken
 * before post-training and after, so the bench shows the change rather than asserting it.
 *
 * The honest limits are in the panel at the foot: float32, one seed, not bit-reproducible, not a
 * record. `scripts/nedkelly-train-check.mjs` is the engine's own reading.
 */

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';

import type { Bundle } from '../../lib/nedkelly/model';
import { BrowserTrainer as Engine, DEFAULT_SETTINGS, recipeShape, workshopBundle, type Judgement, type Reading, type StepReading } from '../../lib/nedkelly/train';
import { Tokenizer } from '../../lib/nedkelly/tokenizer';
import { Select } from '../ui/select';

const CONTEXTS = [32, 64, 128];
const STEPS = [100, 200, 400];
const RATES = [1e-4, 3e-4, 5e-4, 1e-3];
const SEED = 7;
const SAMPLE_EVERY = 50;
const READ_ITEMS = 5;
const MOVE_ITEMS = 5; // the held-out asks the in-training move loss is measured on
const MOVE_EVERY = 10; // steps between those measurements
const JUDGE_EVERY = 25; // steps between the five-question judgements

type Lane = 'own' | 'factory';
type Phase = 'idle' | 'loading' | 'pretrain' | 'posttrain' | 'reading' | 'stopped' | 'error';

const SAMPLE = `The engine is a small machine and the record is the point.

A language model is a stack of small arithmetic blocks. Each block reads the pieces before it, mixes what it finds, and passes the answer on. The mixer in this hull is two things at once: an attention head that looks back over the pieces, and a state space that carries a running memory of them. The block adds both, then adds a feed forward layer, and the next block does it again. Six of these make the 300k.

Training is the same arithmetic run backwards. For each piece the model guesses the next one, the guess is compared with what actually came next, and every weight is nudged in the direction that would have made the guess better. Do that a few hundred times on a page of text and the model can recite the page. It has not learned to write. That is the first lesson, and it is why the real run reads eight hundred million pieces rather than one page.`;


/** The bench's own explanations (18 November): four sentences a thing, in the voice the assays are written in.
 *  Hover or focus a card to read one; the point is that nobody should have to guess what a number means. */
const HELP: Record<string, string> = {
  laneA:
    "The hard way, and the only way that ends with weights you can call your own: every number in the machine starts as noise and is nudged by nothing but its own mistakes. It will learn to spell, then to imitate the page you gave it, and then, if you have been generous with the corpus, to sound like it has read something else as well. The reading at the end tells you which of those three happened, and it is usually the middle one. About a minute, two acts, and no promise that it will be good.",
  laneB:
    "Here we cheat in the respectable way: the factory has already spent eight hundred million pieces of text teaching this machine to finish a sentence, and you are borrowing the result. You teach it one small task, call the news tool or decline, with a few hundred marked examples, and watch the shape of the answer arrive before the answer does. It is the cheapest hour in AI and the most misleading, which is why the reading counts calls and correct apart. One act, twenty seconds.",
  corpus:
    "The corpus is the machine's whole world. In Lane A it is the page you paste, and it is the only thing that decides whether you get a model or a parrot: a page is memorised, a shelf gives it enough to generalise from. In Lane B the corpus is fixed — the news(hours) turns, one tool, five windows or a decline — because a task needs marked examples and a book of prose cannot teach one. The counts are the honest measure: pieces, turns, distinct pieces, because a corpus you cannot count is a rumour.",
  layers:
    "Depth is how many times the machine gets to think about the same pieces before committing to a guess. Six is enough to notice that a word refers back to another word; three is enough to notice almost nothing. Every extra layer multiplies the parameters and the patience required. Lane B is locked to the checkpoint's six, because a checkpoint is one shape.",
  width:
    "Width is how many numbers the machine uses to describe a single piece of text at any moment. Forty-eight is small enough to write on a napkin and still large enough to hold a surprising amount of grammar. Change it and the parameter count moves; change it a lot and the model's whole character changes with it. Two recipes of the same size can behave quite differently, which is the sort of fact that keeps a charter department employed.",
  context:
    "The window is how far back the model may look when it guesses the next piece. Sixty-four pieces is a paragraph; a thousand is a page. Training on longer windows costs more per step and teaches longer-range habits, which is why the factory's own runs use four thousand. Short windows are not wrong, they are simply short-sighted.",
  steps:
    "One step is one batch read, one score, and one nudge to every knob in the machine. Two hundred steps is a coffee break in the factory and an afternoon in a browser tab. It is also enough to watch a model memorise a page, which is the first lesson. More steps on a small page do not make a better model, only a more confident parrot.",
  lr:
    "The learning rate is how far each nudge moves a knob. Too small and the model needs a geological age to learn anything; too large and it overshoots the answer and careers into nonsense. Five times ten to the minus four is a sensible walking pace for this size. If the loss jumps about like a startled cat, this is the dial to blame.",
  machine:
    "This is what you are actually building: the recipe in layers and width, the parameter count it produces, and the corpus it will read. The count is the sum of the tensors the engine will make, not a formula on a poster, so if the two ever disagree the poster is wrong. The seed is there because two students with the same seed get the same machine, and two without it get a lesson in why the corpus decides. Lane B says the checkpoint's shape, because it cannot be anything else.",
  train:
    "One click, and the tab does everything a training cluster does, only smaller and with worse coffee. It builds the machine, reads the corpus, guesses, scores, nudges, and repeats until the steps run out. You can stop it at any point, but a stopped run is abandoned rather than paused. The button becomes run again once a run has finished.",
  stop:
    "This stops the loop where it stands and keeps the weights it has reached, which you can then download. There is no resume: the next run begins from the checkpoint or from noise, according to the lane. Think of it as stopping the clock rather than pausing it. If you wanted to keep the run, this is the moment to press model.bin.",
  reset:
    "Reset throws the trained weights away and rebuilds the machine from its starting point: noise in Lane A, the published checkpoint in Lane B. The readings and the samples go with it. It is the button for trying the same recipe twice, which is the beginning of all science.",
  weights:
    "The weights, in the bundle's own byte layout, as a file you can keep. The inference page and the parity script can read it, which is the difference between a model and a screenshot of one. It is about 1.4 megabytes, or a fifth of a holiday photo. Nothing about it is secret, and nothing about it is a record either.",
  receipt:
    "A small JSON that says what this run was: the lane, the recipe, the corpus, the seed, the readings, and a plain note about what it is not. It is not a ledger receipt and it proves nothing to a stranger. It is the beginning of the habit, which is the whole point of the place.",
  p1:
    "The first act, and only Lane A performs it: the machine reads a corpus and learns to guess the next piece. Nothing here is being taught about news, tools or clocks. This is where language gets in, and where memorisation gets in with it.",
  p2:
    "Before post-training, the bench asks the model eight held-out questions and counts what it does. A base model mostly declines, because declining is the safest guess it can make. This number is the floor the next act is trying to move. It is taken after pretraining in Lane A, and immediately in Lane B.",
  p3:
    "The second act: a few hundred marked turns, each one a question and the move that should follow. The model learns the shape of an answer, a call with hours in it or a refusal, long before it learns which answer is right. Watch the loss, then watch the reading. The gap between the two is the lesson.",
  p4:
    "The same eight questions again, and this time the interesting comparison is between calls and correct. The calls usually jump; the correct count usually does not. The gap between them is the most honest thing the bench shows, and the reason the two are never collapsed into one score.",
  step:
    "How many steps this stage has run, against how many you asked for. A step is one batch read, one loss, one nudge. The count resets at each act, because pretraining and post-training are different jobs with different corpora.",
  loss:
    "The average surprise the model felt at the true next piece, in nats per piece. It starts near 7.6 for a machine that knows nothing, which is the logarithm of the vocabulary, and falls as the guessing improves. Lower is better, and a loss that stops falling is a model that has learned all the corpus can teach it. A loss that falls too far on a small page is a model that has learned the page.",
  bpb:
    "The same surprise divided by the number of bytes the pieces came from, which makes two models with different vocabularies comparable. It is the number the factory's leaderboard uses, so it is the one to quote. Nats per piece is for watching; bits per byte is for arguing. If two people disagree about a model size, this is usually the number in the middle.",
  fall:
    "The distance between the first loss of the run and the last, as a percentage. It is a rough measure of how much the run changed the machine, not of how good the machine is. A big fall on a small page means memorisation. A modest fall on a shelf means learning, and the two look identical on a graph.",
  ms:
    "How long one step took, in milliseconds, and how long the run has been going. Sixty-odd milliseconds is a browser doing a 362,598-parameter forward and backward pass in JavaScript, which is either impressive or alarming depending on your decade of birth. On a phone it will be slower, and on a cold laptop it will be slower still. Nothing here is optimised for a benchmark; it is optimised for being readable.",
  judge:
    "Five held-out asks, judged every twenty-five steps by scoring the six possible moves and taking the lowest. This is the panel to watch: the line can fall while these stay wrong, and the day they start turning right is the day the tool was learned. One tool only, news with an hours argument, or the bare end that declines — there is no second tool hiding in the corpus. The ask, what it wants, and what the model said, in that order.",
  curve:
    "Two lines, and the gap between them is the post-training lesson. Gold and teal are the training loss, over whole turns, question boilerplate included; blue is the loss on the answer’s pieces alone, on four held-out asks the model never trained on. A model can drive the first down by learning \"place: Australia/Sydney\" and never move the second; the second is the one that has to fall for the tool to be learned. The line is not the model — the sample below is.",
  say:
    "Every fifty steps the bench asks the model to continue a prompt it has never seen, and shows you the result without editing. This is the part that stops a curve from lying. A model can improve its loss and still say nothing at all, and a model can say something useful with a loss nobody would frame.",
  reading:
    "Eight held-out asks, generated, parsed for the move, counted. The left box is before post-training, the right after. Chance is one in six, the keyword heuristic reads seventy per cent and never looks at the clock, and the factory's own model reads ten per cent, which is below chance. All three numbers belong on the same page, or none of them means anything.",
  before:
    "The reading taken before the post-training act. In Lane A this happens after pretraining, when the model has language but no task; in Lane B it happens against the untrained checkpoint. Either way it is the floor, and floors are only interesting when you have something to compare them to.",
  after:
    "The reading taken after the post-training act, on the same eight asks. Compare the calls first and the correct count second, because that is the order in which a model learns them. A jump in calls with no jump in correct is not a failure of the bench; it is the bench telling you the truth.",
};

interface Point {
  step: number;
  loss: number;
  phase: 'pre' | 'post';
}

export interface BrowserTrainerProps {
  preferredLane?: Lane;
  onLaneChange?: (lane: Lane) => void;
}

export default function BrowserTrainer({ preferredLane, onLaneChange }: BrowserTrainerProps = {}) {
  const [lane, setLane] = useState<Lane>(preferredLane ?? 'own');
  useEffect(() => {
    if (preferredLane && preferredLane !== lane) {
      setLane(preferredLane);
    }
  }, [preferredLane]);
  const [text, setText] = useState(SAMPLE);
  const [context, setContext] = useState(64);
  const [target, setTarget] = useState(200);
  const [lr, setLr] = useState(5e-4);
  const [layers, setLayers] = useState(6);
  const [width, setWidth] = useState(48);
  const [built, setBuilt] = useState(false);
  const [phase, setPhase] = useState<Phase>('idle');
  const [error, setError] = useState<string | null>(null);
  const [points, setPoints] = useState<Point[]>([]);
  const [moves, setMoves] = useState<Array<{ step: number; loss: number }>>([]);
  const [judged, setJudged] = useState<Judgement[]>([]);
  const [turns, setTurns] = useState(0);
  const [turnSample, setTurnSample] = useState('');
  const [turnPieces, setTurnPieces] = useState(0);
  const [latest, setLatest] = useState<StepReading | null>(null);
  const [stageStep, setStageStep] = useState(0);
  const [corpus, setCorpus] = useState<{ pieces: number; turns: number } | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [say, setSay] = useState<{ text: string; step: number; phase: 'pre' | 'post' } | null>(null);
  const [before, setBefore] = useState<Reading | null>(null);
  const [after, setAfter] = useState<Reading | null>(null);

  const trainer = useRef<Engine | null>(null);
  const tokenizer = useRef<Tokenizer | null>(null);
  const bundle = useRef<Bundle | null>(null);
  const checkpoint = useRef<Float32Array | null>(null);
  const lessons = useRef<string | null>(null);
  const reading = useRef<Array<{ prompt: string; hours: number }>>([]);
  const proseIds = useRef<Int32Array | null>(null);
  const lessonIds = useRef<Int32Array | null>(null);
  const builtKey = useRef<string | null>(null);
  const running = useRef(false);
  const mounted = useRef(true);
  const startedAt = useRef(0);
  const buffer = useRef<Point[]>([]);
  const movesRef = useRef<Array<{ step: number; loss: number }>>([]);
  const judgedRef = useRef<Judgement[]>([]);
  const live = useRef<StepReading | null>(null);
  const spoke = useRef<{ text: string; step: number; phase: 'pre' | 'post' } | null>(null);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      running.current = false;
    };
  }, []);

  // the factory's checkpoint has one shape; a student's own weights may be any recipe
  const eff = useMemo(() => (lane === 'factory' ? { layers: 6, width: 48 } : { layers, width }), [lane, layers, width]);
  const shape = useMemo(() => recipeShape(eff), [eff]);

  const ensure = useCallback(async (): Promise<{ engine: Engine; tok: Tokenizer }> => {
    const key = `${lane}:${eff.layers}x${eff.width}`;
    if (trainer.current && tokenizer.current && builtKey.current === key) {
      return { engine: trainer.current, tok: tokenizer.current };
    }
    if (!bundle.current) {
      const b: Bundle = await fetch('/models/300k/model.json').then((r) => {
        if (!r.ok) throw new Error('no bundle at /models/300k/model.json');
        return r.json();
      });
      const raw = await fetch('/models/300k/model.bin').then((r) => {
        if (!r.ok) throw new Error('no weights at /models/300k/model.bin');
        return r.arrayBuffer();
      });
      const lessonsText = await fetch('/models/300k/lessons.txt').then((r) => {
        if (!r.ok) throw new Error('no lessons at /models/300k/lessons.txt');
        return r.text();
      });
      const held: { items: Array<{ prompt: string; hours: number }> } = await fetch('/models/300k/reading.json').then((r) => {
        if (!r.ok) throw new Error('no reading at /models/300k/reading.json');
        return r.json();
      });
      bundle.current = b;
      checkpoint.current = new Float32Array(raw);
      tokenizer.current = new Tokenizer(b.tokenizer);
      lessons.current = lessonsText;
      const parts = lessonsText.split('<question>').filter(Boolean);
      setTurns(parts.length);
      setTurnSample('<question>' + (parts[0] ?? '').trim());
      reading.current = held.items;
    }
    const settings = { ...DEFAULT_SETTINGS, lr, seed: SEED };
    const source = lane === 'own' ? workshopBundle(bundle.current, eff) : bundle.current;
    const engine = lane === 'own' ? Engine.fromScratch(source, settings) : new Engine(source, checkpoint.current!.slice(), settings);
    trainer.current = engine;
    builtKey.current = key;
    setBuilt(true);
    return { engine, tok: tokenizer.current! };
  }, [eff, lane, lr]);

  const clearRun = useCallback(() => {
    buffer.current = [];
    movesRef.current = [];
    setMoves([]);
    judgedRef.current = [];
    setJudged([]);
    live.current = null;
    spoke.current = null;
    setPoints([]);
    setLatest(null);
    setSay(null);
    setBefore(null);
    setAfter(null);
    setStageStep(0);
    setElapsed(0);
    startedAt.current = 0;
  }, []);

  const reset = useCallback(() => {
    running.current = false;
    trainer.current = null;
    builtKey.current = null;
    setBuilt(false);
    clearRun();
    setPhase('idle');
  }, [clearRun]);

  /** One stage: N steps on one corpus, a spoken sample every fifty, then the reading if it is due. */
  const runStage = useCallback(
    async (engine: Engine, tok: Tokenizer, body: Int32Array, steps: number, stage: 'pre' | 'post') => {
      const from = engine.steps;
      const T = Math.max(2, Math.min(context, body.length - 2));
      setPhase(stage === 'pre' ? 'pretrain' : 'posttrain');
      setStageStep(0);
      if (stage === 'post') {
        movesRef.current = [{ step: from, loss: engine.moveLoss(reading.current.slice(0, MOVE_ITEMS), tok) }];
        setMoves(movesRef.current.slice());
        judgedRef.current = engine.judge(reading.current.slice(0, READ_ITEMS), tok);
        setJudged(judgedRef.current.slice());
      }

      while (running.current && mounted.current && engine.steps - from < steps) {
        const frame = performance.now();
        do {
          const { window } = engine.sample(body, T);
          const r = engine.trainStep(window, T);
          live.current = r;
          buffer.current.push({ step: r.step, loss: r.loss, phase: stage });
          if (buffer.current.length > 600) buffer.current.splice(0, buffer.current.length - 600);

          if (stage === 'post' && r.step % MOVE_EVERY === 0) {
            movesRef.current.push({ step: r.step, loss: engine.moveLoss(reading.current.slice(0, MOVE_ITEMS), tok) });
          }
          if (stage === 'post' && r.step % JUDGE_EVERY === 0) {
            judgedRef.current = engine.judge(reading.current.slice(0, READ_ITEMS), tok);
          }

          if (r.step % SAMPLE_EVERY === 0) {
            const prompt =
              stage === 'pre' ? body.slice(0, Math.min(24, body.length - 1)) : Int32Array.from(tok.encode(reading.current[0].prompt));
            const out = engine.generate(prompt, 40);
            spoke.current = { text: tok.decode(Array.from(out.slice(prompt.length))).replace(/\s+/g, ' ').trim(), step: r.step, phase: stage };
          }
        } while (running.current && engine.steps - from < steps && performance.now() - frame < 30);

        setLatest(live.current);
        setPoints(buffer.current.slice());
        setMoves(movesRef.current.slice());
        setJudged(judgedRef.current.slice());
        setSay(spoke.current);
        setStageStep(engine.steps - from);
        setElapsed(Date.now() - startedAt.current);
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
      return engine.steps - from >= steps;
    },
    [context],
  );

  /** One run: the stages in order, the readings around the post-training stage, then the bench stops. */
  const startWith = useCallback(
    async (engine: Engine, tok: Tokenizer) => {
      const prose = Int32Array.from(tok.encode(text));
      if (prose.length < 16) throw new Error('give the bench a little more text: at least a few sentences');
      const lessonsBody = Int32Array.from(tok.encode(lessons.current ?? ''));
      if (lessonsBody.length < 32) throw new Error('the marked turns did not load');
      proseIds.current = prose;
      lessonIds.current = lessonsBody;
      setTurnPieces(lessonsBody.length);
      setCorpus({ pieces: prose.length, turns: (lessons.current ?? '').split('<question>').length - 1 });

      running.current = true;
      if (startedAt.current === 0) startedAt.current = Date.now();
      let completed = false;

      if (lane === 'own' && running.current && mounted.current) {
        await runStage(engine, tok, prose, target, 'pre');
      }

      if (running.current && mounted.current) {
        setPhase('reading');
        setBefore(engine.read(reading.current.slice(0, READ_ITEMS), tok, 40));
        await new Promise((resolve) => setTimeout(resolve, 0));
      }

      if (running.current && mounted.current) {
        await runStage(engine, tok, lessonsBody, target, 'post');
      }

      if (running.current && mounted.current) {
        setPhase('reading');
        setAfter(engine.read(reading.current.slice(0, READ_ITEMS), tok, 40));
        completed = true;
      }

      if (!mounted.current) return;
      running.current = false;
      setPhase(completed ? 'stopped' : 'idle');
      setElapsed(startedAt.current ? Date.now() - startedAt.current : 0);
    },
    [lane, runStage, target, text],
  );

  const start = useCallback(async () => {
    setError(null);
    try {
      // a new run starts clean; there is no half-run to resume, so stop means stop
      if (phase !== 'idle') {
        trainer.current = null;
        builtKey.current = null;
        setBuilt(false);
        clearRun();
      }
      // the bundle is 1.4 MB and the lesson shelf another 45 KB: say so while it arrives
      setPhase('loading');
      const { engine, tok } = await ensure();
      if (!mounted.current) return;
      await startWith(engine, tok);
    } catch (err) {
      if (!mounted.current) return;
      setError(err instanceof Error ? err.message : String(err));
      setPhase('error');
    }
  }, [clearRun, ensure, phase, startWith]);

  const pause = useCallback(() => {
    running.current = false;
    setPhase('stopped');
  }, []);

  const download = useCallback(
    (kind: 'weights' | 'receipt') => {
      const t = trainer.current;
      if (!t) return;
      const save = (blob: Blob, name: string) => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = name;
        a.click();
        URL.revokeObjectURL(a.href);
      };
      if (kind === 'weights') {
        const data = t.save();
        save(new Blob([new Uint8Array(data.buffer as ArrayBuffer)], { type: 'application/octet-stream' }), 'model.bin');
        return;
      }
      const receipt = t.receipt({
        lane,
        corpus: { pieces: corpus?.pieces ?? 0, turns: corpus?.turns ?? 0, hash: 'not computed in the tab' },
        bench: { context, steps: target, seed: SEED },
        reading: { before, after },
        points: buffer.current.slice(-12),
      });
      save(new Blob([JSON.stringify(receipt, null, 2)], { type: 'application/json' }), 'workshop-receipt.json');
    },
    [after, before, context, corpus, lane, target],
  );

  const busy = phase === 'loading' || phase === 'pretrain' || phase === 'posttrain' || phase === 'reading';
  const fall = points.length > 1 ? (1 - points[points.length - 1].loss / points[0].loss) * 100 : 0;

  return (
    <section className="trainer" id="the-bench">
      <div className="trainer-head">
        <h2>
          The sixth watch <span className="note">build your own 300k, or teach the factory&apos;s; watch both train</span>
        </h2>
        <span className={busy ? 'trainer-pill on' : 'trainer-pill'}>{phase}</span>
      </div>

      <div className="trainer-lanes" role="radiogroup" aria-label="which lane">
        <Tip block text={HELP.laneA}>
          <button
            type="button"
            role="radio"
            aria-checked={lane === 'own'}
            className={lane === 'own' ? 'trainer-lane on' : 'trainer-lane'}
            onClick={() => { if (!busy) { setLane('own'); onLaneChange?.('own'); reset(); } }}
            disabled={busy}
          >
            <b>Lane A · your own weights</b>
            <span>
              A seeded random init, pretrained on your page, then taught the marked turns. Watch it learn to spell, then
              to answer. Two stages, about a minute. The reading will be poor — that is the honest result of a page.
            </span>
          </button>
        </Tip>
        <Tip block text={HELP.laneB}>
          <button
            type="button"
            role="radio"
            aria-checked={lane === 'factory'}
            className={lane === 'factory' ? 'trainer-lane on' : 'trainer-lane'}
            onClick={() => { if (!busy) { setLane('factory'); onLaneChange?.('factory'); reset(); } }}
          >
            <b>Lane B · the factory&apos;s checkpoint</b>
            <span>
              Skip pretraining: take the published 300k and teach it the tool move on the marked turns. Watch the
              reading move off its baseline (0 of 8 when this was written). One stage, about twenty seconds.
            </span>
          </button>
        </Tip>
      </div>

      <div className="trainer-grid">
        <label className="trainer-field trainer-wide">
          <span>
            <Tip text={HELP.corpus}>
              the corpus{' '}
              <i>
                {lane === 'factory'
                  ? 'the news(hours) turns: the library shelf Lane B post-trains on'
                  : 'Lane A pretrains on this page; both lanes post-train on the marked turns'}
              </i>
            </Tip>
          </span>
          {lane === 'factory' ? (
            <div className="trainer-turns">
              <div className="turnshead">
                <b>news(hours)</b> — one tool, the five windows, or a decline. That is the whole task.
              </div>
              <div className="turnsmeta">
                {turns || 240} turns · {turnPieces ? `${turnPieces.toLocaleString()} pieces` : 'tokenised at the start'} · the library&apos;s tool shelf
              </div>
              <code>{turnSample || 'the turns load with the bundle'}</code>
              <a href="/library">the shelf in the library →</a>
            </div>
          ) : (
            <textarea value={text} onChange={(e) => setText(e.target.value)} rows={5} spellCheck={false} disabled={busy} />
          )}
        </label>

        <label className="trainer-field">
          <span>
            <Tip text={HELP.layers}>
              layers <i>the recipe</i>
            </Tip>
          </span>
          <Select
            value={eff.layers}
            onChange={(e) => {
              setLayers(Number(e.target.value));
              reset();
            }}
            disabled={busy || lane === 'factory'}
          >
            {[3, 6, 9, 12].map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </Select>
        </label>

        <label className="trainer-field">
          <span>
            <Tip text={HELP.width}>
              width <i>the other dial</i>
            </Tip>
          </span>
          <Select
            value={eff.width}
            onChange={(e) => {
              setWidth(Number(e.target.value));
              reset();
            }}
            disabled={busy || lane === 'factory'}
          >
            {[32, 48, 64, 96].map((n) => (
              <option key={n} value={n}>{n}</option>
            ))}
          </Select>
        </label>

        <label className="trainer-field">
          <span>
            <Tip text={HELP.context}>
              context <i>pieces a step</i>
            </Tip>
          </span>
          <Select value={context} onChange={(e) => setContext(Number(e.target.value))} disabled={busy}>
            {CONTEXTS.map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </Select>
        </label>

        <label className="trainer-field">
          <span>
            <Tip text={HELP.steps}>steps a stage</Tip>
          </span>
          <Select value={target} onChange={(e) => setTarget(Number(e.target.value))} disabled={busy}>
            {STEPS.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </Select>
        </label>

        <label className="trainer-field">
          <span>
            <Tip text={HELP.lr}>learning rate</Tip>
          </span>
          <Select value={lr} onChange={(e) => setLr(Number(e.target.value))} disabled={busy}>
            {RATES.map((v) => (
              <option key={v} value={v}>{v.toExponential(0)}</option>
            ))}
          </Select>
        </label>

        <div className="trainer-field">
          <span>
            <Tip text={HELP.machine}>the machine</Tip>
          </span>
          <div className="trainer-stat">
            {`${eff.layers} × ${eff.width} · ${shape.params.toLocaleString()} parameters · seed ${SEED}`}
            {lane === 'factory' ? ' · the checkpoint’s shape' : ''}
            {corpus ? ` · ${corpus.pieces.toLocaleString()} pieces · ${corpus.turns} turns` : ''}
          </div>
        </div>
      </div>

      <div className="trainer-acts">
        <Tip text={HELP.train}>
          <button type="button" onClick={() => void start()} disabled={busy} aria-busy={phase === 'loading'}>
            {phase === 'loading' ? (
              <>
                <span className="trainer-spinner" aria-hidden="true" /> loading the 300k…
              </>
            ) : phase === 'reading' ? (
              'reading…'
            ) : phase === 'stopped' ? (
              'run again'
            ) : (
              'train'
            )}
          </button>
        </Tip>
        <Tip text={HELP.stop}>
          <button type="button" onClick={pause} disabled={!busy} className="trainer-ghost">stop</button>
        </Tip>
        <Tip text={HELP.reset}>
          <button type="button" onClick={reset} disabled={busy} className="trainer-ghost">reset</button>
        </Tip>
        <Tip text={HELP.weights}>
          <button type="button" onClick={() => download('weights')} disabled={!built} className="trainer-ghost">model.bin</button>
        </Tip>
        <Tip text={HELP.receipt}>
          <button type="button" onClick={() => download('receipt')} disabled={!built} className="trainer-ghost">the receipt</button>
        </Tip>
      </div>

      {phase === 'loading' ? (
        <p className="trainer-loading">
          <span className="trainer-spinner" aria-hidden="true" /> opening the bundle — 1.4 MB of weights, the tokeniser, the lesson shelf and the
          reading. It arrives once a visit; after that the bench starts at once.
        </p>
      ) : null}

      {error ? <p className="trainer-error">{error}</p> : null}

      <div className="trainer-phasebar" aria-hidden={phase === 'idle'}>
        <span className={phase === 'pretrain' ? 'on' : ''}>
          <Tip text={HELP.p1}>1 · pretrain</Tip>
        </span>
        <span className={phase === 'reading' ? 'on' : ''}>
          <Tip text={HELP.p2}>2 · read it</Tip>
        </span>
        <span className={phase === 'posttrain' ? 'on' : ''}>
          <Tip text={HELP.p3}>3 · post-train</Tip>
        </span>
        <span className={phase === 'stopped' ? 'on' : ''}>
          <Tip text={HELP.p4}>4 · read it</Tip>
        </span>
      </div>

      <div className="trainer-readout">
        <div className="trainer-numbers">
          <div>
            <span><Tip text={HELP.step}>stage step</Tip></span>
            <b>{stageStep}</b>
            <i>of {target}</i>
          </div>
          <div>
            <span><Tip text={HELP.loss}>loss</Tip></span>
            <b>{latest ? latest.loss.toFixed(4) : '—'}</b>
            <i>nats a piece</i>
          </div>
          <div>
            <span><Tip text={HELP.bpb}>bits a byte</Tip></span>
            <b>{latest ? latest.bpb.toFixed(4) : '—'}</b>
            <i>the trainer&apos;s reading</i>
          </div>
          <div>
            <span><Tip text={HELP.fall}>the fall</Tip></span>
            <b>{points.length > 1 ? `${fall.toFixed(0)}%` : '—'}</b>
            <i>{points.length > 1 ? `${points[0].loss.toFixed(2)} → ${points[points.length - 1].loss.toFixed(2)}` : 'not started'}</i>
          </div>
          <div>
            <span><Tip text={HELP.ms} align="right">a step</Tip></span>
            <b>{latest ? `${latest.ms.toFixed(0)} ms` : '—'}</b>
            <i>{elapsed > 0 ? `${(elapsed / 1000).toFixed(1)} s elapsed` : 'float32, one thread'}</i>
          </div>
        </div>

        <Tip block text={HELP.curve}>
          <Curve points={points} moves={moves} />
        </Tip>
      </div>

      <div className="trainer-say">
        <span className="trainer-saylabel"><Tip text={HELP.say}>what it says</Tip></span>
        {say ? (
          <>
            <code>{say.text || '(nothing)'}</code>
            <i>step {say.step} · {say.phase === 'pre' ? 'pretraining' : 'post-training'}</i>
          </>
        ) : (
          <i>a greedy sample every {SAMPLE_EVERY} steps, from the same held-out prompt</i>
        )}
      </div>

      <div className="trainer-reading">
        <span className="trainer-readlabel">
          <Tip text={HELP.reading}>the reading · {READ_ITEMS} held-out asks, generated, parsed for the move</Tip>
        </span>
        <div className="trainer-readgrid">
          <div>
            <span><Tip text={HELP.before}>before</Tip></span>
            <b>{before ? `${before.correct}/${before.items}` : '—'}</b>
            <i>{before ? `${before.calls} calls made` : 'not taken'}</i>
          </div>
          <div>
            <span><Tip text={HELP.after}>after</Tip></span>
            <b>{after ? `${after.correct}/${after.items}` : '—'}</b>
            <i>{after ? `${after.calls} calls made` : 'not taken'}</i>
          </div>
          <div className="trainer-readnote">
            chance is <b>1/6</b> (16.7%); the keyword heuristic reads <b>70.8%</b> and never looks at the clock. A
            decline is scored as correct when the ask should decline. Calls and correct are counted apart on
            purpose: post-training usually teaches the <b>shape</b> of an answer before the answer, and a model that
            calls every time and gets one hour every time is the clearest example.
          </div>
        </div>
      </div>

      <div className="trainer-judge">
        <span className="trainer-readlabel">
          <Tip text={HELP.judge}>the five questions · held out, judged every {JUDGE_EVERY} steps</Tip>
          {judged.length ? ` · right ${judged.filter((j) => j.right).length} of ${judged.length}` : ''}
        </span>
        <div className="judgegrid">
          {judged.length ? (
            judged.map((j, i) => (
              <div key={i} className={j.right ? 'judgeitem right' : 'judgeitem'}>
                <span className="judgeask">{j.ask}</span>
                <span className="judgewant">want {j.want === 0 ? 'decline' : `${j.want}h`}</span>
                <b className="judgegot">{j.got < 0 ? '—' : j.got === 0 ? 'decline' : `${j.got}h`}</b>
              </div>
            ))
          ) : (
            <i className="judgewait">the judge runs once post-training begins, and changes as the model does</i>
          )}
        </div>
      </div>

      <div className="trainer-honest">
        <b>What this run is not.</b> Not a record: float32, one seed, and not bit-reproducible across machines. Lane
        A&apos;s 300k reads a page, not a corpus, so it memorises the page and its reading is poor by construction —
        the trainer&apos;s real 300k read <b>843,126,374</b> pieces. Lane B&apos;s post-training moves a published
        checkpoint on a few hundred turns; it is the honest way to watch a model learn a task, and it is not the
        factory. The engine&apos;s own verification is <code>node scripts/nedkelly-train-check.mjs</code>: the
        recurrence against the chunked forward pass, every gradient against finite differences, and both lanes
        against the shelf.
      </div>
    </section>
  );
}

/** A hover card: four sentences on a thing, because a number nobody can explain is a number to distrust. */
function Tip({ text, children, block = false, align = 'left' }: { text: string; children: ReactNode; block?: boolean; align?: 'left' | 'right' | 'center' }) {
  return (
    <span className={`tip tip-${align}${block ? ' tipblock' : ''}`} tabIndex={0}>
      {children}
      <span className="tipbody" role="tooltip">{text}</span>
    </span>
  );
}

/** The loss, split by stage: pretraining in gold, post-training in teal. */
function Curve({ points, moves }: { points: Point[]; moves: Array<{ step: number; loss: number }> }) {
  const width = 520;
  const height = 110;
  if (points.length < 2) return <div className="trainer-curve-empty">the line appears with the second step</div>;

  let min = Infinity;
  let max = -Infinity;
  for (const p of points) {
    if (p.loss < min) min = p.loss;
    if (p.loss > max) max = p.loss;
  }
  for (const m of moves) {
    if (m.loss < min) min = m.loss;
    if (m.loss > max) max = m.loss;
  }
  const span = Math.max(max - min, 1e-9);
  const firstStep = points[0].step;
  const lastStep = points[points.length - 1].step;
  const xOf = (step: number) => ((step - firstStep) / Math.max(1, lastStep - firstStep)) * (width - 8) + 4;
  const yOf = (value: number) => height - 6 - ((value - min) / span) * (height - 12);
  const path = (list: Array<{ step: number; loss: number }>) =>
    list.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.step).toFixed(1)},${yOf(p.loss).toFixed(1)}`).join(' ');

  const pre = points.filter((p) => p.phase === 'pre');
  const post = points.filter((p) => p.phase === 'post');
  const joined = pre.length && post.length ? [pre[pre.length - 1], ...post] : post;

  return (
    <div className="trainer-curvebox">
      <svg
        className="trainer-curve"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`training loss from ${max.toFixed(2)} to ${min.toFixed(2)} nats, and the held-out move's loss`}
      >
        {pre.length > 1 ? <path d={path(pre)} fill="none" stroke="var(--brass)" strokeWidth="1.6" /> : null}
        {joined.length > 1 ? <path d={path(joined)} fill="none" stroke="var(--verdigris)" strokeWidth="1.6" /> : null}
        {moves.length > 1 ? (
          <path d={path(moves)} fill="none" stroke="var(--sky-6)" strokeWidth="1.4" strokeDasharray="3 3" />
        ) : null}
        <text x="4" y="10" className="trainer-curve-label">{max.toFixed(2)}</text>
        <text x="4" y={height - 2} className="trainer-curve-label">{min.toFixed(2)}</text>
      </svg>
      <div className="trainer-legend">
        <span><i className="lg lg-gold" /> training loss</span>
        <span><i className="lg lg-teal" /> after post-training begins</span>
        {moves.length > 1 ? <span><i className="lg lg-blue" /> the move, held out ({MOVE_ITEMS} asks)</span> : null}
      </div>
    </div>
  );
}
