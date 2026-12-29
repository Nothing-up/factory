/**
 * The 100M flagship's tokeniser, in the browser: the Hugging Face `tokenizers` byte-level BPE that
 * nothingup-engine's `tokeniser_bpe.py` loads (`tokenizer.json`, vocab 32,768, Qwen-style pre-tokenisation).
 *
 * The site's old hull tokeniser (lib/runtime/hull.ts `Tokenizer`) is the SentencePiece BPE of the 7m/70m;
 * this one is a different format, so the 100M bundle brings its own `tokenizer.json` and this reader.
 *
 * The steps follow tokenizers' Rust pipeline:
 *   added tokens are cut out of the text first (longest match, never normalised);
 *   the rest is split by the Qwen-style regex (`Split`, behaviour Isolated);
 *   each piece is mapped to the GPT-2 byte-level alphabet, merged by the ranked `merges`, then read as ids.
 * Decoding is the reverse: ids → added token text or byte-level chars → the original UTF-8 bytes.
 */

/** The fields of tokenizer.json this reader needs. */
export interface ByteBpeJson {
  added_tokens?: { id: number; content: string }[];
  pre_tokenizer?: {
    type?: string;
    pretokenizers?: {
      type?: string;
      pattern?: { Regex?: string };
      behavior?: string;
    }[];
  };
  model?: {
    type?: string;
    vocab?: Record<string, number>;
    merges?: (string | [string, string])[];
  };
}

/** GPT-2 / tokenizers ByteLevel's bijection between the 256 bytes and printable unicode code points. */
function byteAlphabet(): { toChar: string[]; toByte: Map<string, number> } {
  const bytes: number[] = [];
  for (let i = 33; i <= 126; i++) bytes.push(i);
  for (let i = 161; i <= 172; i++) bytes.push(i);
  for (let i = 174; i <= 255; i++) bytes.push(i);
  const chars = bytes.map((b) => String.fromCodePoint(b));
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (bytes.includes(b)) continue;
    bytes.push(b);
    chars.push(String.fromCodePoint(256 + n));
    n += 1;
  }
  const toChar: string[] = new Array(256);
  for (let i = 0; i < 256; i++) toChar[bytes[i]] = chars[i];
  const toByte = new Map<string, number>();
  for (let i = 0; i < 256; i++) toByte.set(chars[i], bytes[i]);
  return { toChar, toByte };
}

/** JS has no inline `(?i:…)`: rewrite the Qwen contraction alternative in its Unicode-safe form. */
function jsPattern(pattern: string): string {
  const inline = "(?i:'s|'t|'re|'ve|'m|'ll|'d)";
  const i = pattern.indexOf(inline);
  if (i < 0) return pattern;
  const out = "(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])";
  return pattern.slice(0, i) + out + pattern.slice(i + inline.length);
}

const UNK = 0;

export class ByteBpe {
  readonly vocab: Map<string, number>;
  private readonly idTo: string[];
  private readonly ranks: Map<string, number>;
  private readonly added: { id: number; content: string }[];
  private readonly addedIds: Set<number>;
  private readonly byFirst: Map<string, { id: number; content: string }[]>;
  private readonly firstRe: RegExp;
  private readonly enc = new TextEncoder();
  private readonly dec = new TextDecoder();
  private readonly toChar: string[];
  private readonly toByte: Map<string, number>;

  constructor(json: ByteBpeJson) {
    const model = json.model ?? {};
    if (model.type !== 'BPE') throw new Error(`bytebpe: expected a BPE tokenizer.json, got ${String(model.type)}`);
    this.vocab = new Map(Object.entries(model.vocab ?? {}));
    let maxId = 0;
    for (const id of this.vocab.values()) {
      if (id > maxId) maxId = id;
    }
    this.idTo = new Array(maxId + 1).fill('');
    for (const [piece, id] of this.vocab) this.idTo[id] = piece;

    this.ranks = new Map();
    (model.merges ?? []).forEach((m, i) => {
      const [a, b] = Array.isArray(m) ? m : (m.split(' ') as [string, string]);
      if (a === undefined || b === undefined) return;
      this.ranks.set(`${a}\u0000${b}`, i);
    });

    this.added = (json.added_tokens ?? []).map((t) => ({ id: t.id, content: t.content }));
    this.addedIds = new Set(this.added.map((t) => t.id));
    this.byFirst = new Map();
    for (const t of this.added) {
      const first = t.content[0];
      if (!this.byFirst.has(first)) this.byFirst.set(first, []);
      this.byFirst.get(first)!.push(t);
    }
    for (const list of this.byFirst.values()) list.sort((a, b) => b.content.length - a.content.length);

    const pat = json.pre_tokenizer?.pretokenizers?.find((p) => p.type === 'Split')?.pattern?.Regex;
    if (!pat) throw new Error('bytebpe: tokenizer.json has no Split pre-tokeniser pattern');
    this.firstRe = new RegExp(jsPattern(pat), 'gu');
    const alpha = byteAlphabet();
    this.toChar = alpha.toChar;
    this.toByte = alpha.toByte;
  }

  /** `piece_to_id`: a control mark's id, or undefined when the vocabulary has never seen the string. */
  pieceId(piece: string): number | undefined {
    const added = this.added.find((t) => t.content === piece);
    if (added) return added.id;
    return this.vocab.get(piece);
  }

  private bpe(piece: string): number[] {
    if (!piece) return [];
    // ByteLevel: every UTF-8 byte becomes one alphabet character, so the symbols are single code points.
    const symbols: string[] = [];
    for (const b of this.enc.encode(piece)) symbols.push(this.toChar[b]);

    // Ranked BPE: always merge the pair whose rank is lowest; leftmost wins on a tie.
    for (;;) {
      let bestRank = Infinity;
      for (let i = 0; i + 1 < symbols.length; i++) {
        const r = this.ranks.get(`${symbols[i]}\u0000${symbols[i + 1]}`);
        if (r !== undefined && r < bestRank) bestRank = r;
      }
      if (bestRank === Infinity) break;
      const out: string[] = [];
      for (let i = 0; i < symbols.length; i++) {
        if (
          i + 1 < symbols.length &&
          this.ranks.get(`${symbols[i]}\u0000${symbols[i + 1]}`) === bestRank
        ) {
          out.push(symbols[i] + symbols[i + 1]);
          i += 1;
        } else {
          out.push(symbols[i]);
        }
      }
      symbols.length = 0;
      symbols.push(...out);
    }

    return symbols.map((s) => this.vocab.get(s) ?? UNK);
  }

  private plain(text: string): number[] {
    const out: number[] = [];
    const re = this.firstRe;
    re.lastIndex = 0;
    let last = 0;
    for (let m = re.exec(text); m; m = re.exec(text)) {
      if (m[0].length === 0) {
        re.lastIndex += 1;
        continue;
      }
      if (m.index > last) out.push(...this.bpe(text.slice(last, m.index)));
      out.push(...this.bpe(m[0]));
      last = m.index + m[0].length;
    }
    if (last < text.length) out.push(...this.bpe(text.slice(last)));
    return out;
  }

  encode(text: string): number[] {
    if (!text) return [];
    const out: number[] = [];
    let i = 0;
    while (i < text.length) {
      // An added (special) token starts here?
      const here = this.byFirst.get(text[i])?.find((t) => text.startsWith(t.content, i));
      if (here) {
        out.push(here.id);
        i += here.content.length;
        continue;
      }
      // Otherwise find the next added token, or take the rest plainly.
      let next = text.length;
      for (let j = i + 1; j < text.length; j++) {
        if (this.byFirst.get(text[j])?.some((t) => text.startsWith(t.content, j))) {
          next = j;
          break;
        }
      }
      out.push(...this.plain(text.slice(i, next)));
      i = next;
    }
    return out;
  }

  decode(ids: number[]): string {
    const parts: string[] = [];
    let bytes: number[] = [];
    const flush = (): void => {
      if (!bytes.length) return;
      parts.push(this.dec.decode(Uint8Array.from(bytes)));
      bytes = [];
    };
    for (const id of ids) {
      if (this.addedIds.has(id)) {
        const t = this.added.find((a) => a.id === id);
        flush();
        parts.push(t ? t.content : '');
        continue;
      }
      const piece = this.idTo[id] ?? '';
      for (const ch of piece) {
        const b = this.toByte.get(ch);
        if (b === undefined) bytes.push(...this.enc.encode(ch)); // a token outside the byte alphabet: its bytes
        else bytes.push(b);
      }
    }
    flush();
    return parts.join('');
  }

  /** The ids of the marks that end a reply (serve_flagship.py's STOP, read from the vocabulary). */
  stopIds(marks: string[]): number[] {
    return marks.flatMap((m) => {
      const id = this.pieceId(m);
      return id === undefined ? [] : [id];
    });
  }
}
