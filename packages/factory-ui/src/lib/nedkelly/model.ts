/**
 * Domain facade for the Ned Kelly browser hull (delegates to `../runtime/hull.ts`).
 */
import {
  FullSequenceHull,
  type Bundle as HullBundle,
  type Hull,
  type MambaHull,
  type Reading,
  type TensorRef,
} from "../runtime/hull.ts";

export type { Hull, MambaHull, Reading, TensorRef };

export interface Bundle extends Omit<HullBundle, "tokenizer"> {
  tokenizer: import("./tokenizer").TokenizerSpec;
}

export class NedKelly extends FullSequenceHull {
  declare readonly bundle: Bundle;

  constructor(bundle: Bundle, weights: Float32Array) {
    super(bundle, weights);
  }
}
