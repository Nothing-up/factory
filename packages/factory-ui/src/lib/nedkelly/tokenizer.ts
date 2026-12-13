/**
 * The SentencePiece BPE reader, in TypeScript, for the browser (16 November).
 *
 * It is the same tokeniser thorp/tokeniser.py loads from spm.model, not an approximation: pieces,
 * scores, byte fallback, the declared marks, the newline rule (a line at a time, the newline as its
 * own piece), identity normalisation, no dummy prefix. The bundle carries the vocabulary, so this
 * file has nothing to fetch of its own.
 *
 * Why not sentencepiece's wasm: it is 1.2 MB to do arithmetic this vocabulary (2,048 pieces) makes
 * cheap, and the model it feeds is 1.4 MB.
 */

export interface TokenizerSpec {
  kind: string;
  pieces: string[];
  scores: number[];
  types: string[];
  byte_fallback: boolean;
  add_dummy_prefix: boolean;
  newline: number;
  eos: number;
  bos: number;
  unk: number;
}

const UNDERLINE = "\u2581"; // SentencePiece's escaped space

export class Tokenizer {
  readonly spec: TokenizerSpec;
  private readonly ids = new Map<string, number>();
  /** Pieces matched whole before the BPE runs: the declared marks (<question>, <call>, ...). */
  private readonly marks: Array<[string, number]> = [];

  constructor(spec: TokenizerSpec) {
    this.spec = spec;
    for (let i = 0; i < spec.pieces.length; i++) {
      if (!this.ids.has(spec.pieces[i])) this.ids.set(spec.pieces[i], i);
      if (spec.types[i] === "user") this.marks.push([spec.pieces[i], i]);
    }
    this.marks.sort((a, b) => b[0].length - a[0].length);
  }

  get vocabSize(): number {
    return this.spec.pieces.length;
  }

  /** The tokeniser's own rule (thorp/tokeniser.py encode): a line at a time, the newline between. */
  encode(text: string): number[] {
    const out: number[] = [];
    const lines = text.split("\n");
    for (let i = 0; i < lines.length; i++) {
      if (i) out.push(this.spec.newline);
      if (lines[i].length) out.push(...this.encodeLine(lines[i]));
    }
    return out;
  }

  decode(pieces: number[]): string {
    let text = "";
    for (const id of pieces) {
      const piece = this.spec.pieces[id];
      if (piece === undefined) continue;
      const type = this.spec.types[id];
      if (type === "control" || type === "unknown") continue;
      if (type === "byte") {
        text += String.fromCharCode(parseInt(piece.slice(3, 5), 16));
      } else {
        text += piece;
      }
    }
    return text.replace(/\u2581/g, " ");
  }

  private encodeLine(line: string): number[] {
    const out: number[] = [];
    let rest = line;
    while (rest.length) {
      const hit = this.firstMark(rest);
      if (hit === null) {
        out.push(...this.bpe(rest.replace(/ /g, UNDERLINE)));
        break;
      }
      if (hit.at > 0) out.push(...this.bpe(rest.slice(0, hit.at).replace(/ /g, UNDERLINE)));
      out.push(hit.id);
      rest = rest.slice(hit.at + hit.text.length);
    }
    return out;
  }

  /** The earliest declared mark in the text, if any (a mark is never split by the BPE). */
  private firstMark(text: string): { at: number; text: string; id: number } | null {
    let best: { at: number; text: string; id: number } | null = null;
    for (const [mark, id] of this.marks) {
      const at = text.indexOf(mark);
      if (at >= 0 && (best === null || at < best.at)) best = { at, text: mark, id };
    }
    return best;
  }

  /**
   * One "word": the escaped text split before every underline, each run merged by score. SentencePiece
   * splits at whitespace the same way, which is why a merge never crosses a space.
   */
  private bpe(escaped: string): number[] {
    const out: number[] = [];
    for (const word of splitWords(escaped)) out.push(...this.merge(Array.from(word)));
    return out;
  }

  private merge(chars: string[]): number[] {
    const symbols = chars.slice();
    for (;;) {
      let bestScore = -Infinity;
      let bestAt = -1;
      for (let i = 0; i + 1 < symbols.length; i++) {
        const id = this.ids.get(symbols[i] + symbols[i + 1]);
        if (id === undefined) continue;
        const score = this.spec.scores[id];
        if (score > bestScore) {
          bestScore = score;
          bestAt = i;
        }
      }
      if (bestAt < 0) break;
      symbols.splice(bestAt, 2, symbols[bestAt] + symbols[bestAt + 1]);
    }
    const ids: number[] = [];
    for (const symbol of symbols) {
      const id = this.ids.get(symbol);
      if (id !== undefined) {
        ids.push(id);
        continue;
      }
      ids.push(...this.bytesOf(symbol));
    }
    return ids;
  }

  /** A symbol the vocabulary does not hold becomes its UTF-8 bytes, one piece a byte (byte fallback). */
  private bytesOf(symbol: string): number[] {
    const ids: number[] = [];
    for (const byte of new TextEncoder().encode(symbol)) {
      const id = this.ids.get(`<0x${byte.toString(16).toUpperCase().padStart(2, "0")}>`);
      ids.push(id === undefined ? this.spec.unk : id);
    }
    return ids;
  }
}

/** Split escaped text before each underline: "▁what▁happ" -> ["▁what", "▁happ"]. */
function splitWords(escaped: string): string[] {
  const words: string[] = [];
  let start = 0;
  for (let i = 1; i < escaped.length; i++) {
    if (escaped[i] === UNDERLINE) {
      words.push(escaped.slice(start, i));
      start = i;
    }
  }
  words.push(escaped.slice(start));
  return words.filter((w) => w.length > 0);
}
