export interface GDNTensorEntry {
  dtype: 'q4_0' | 'f32';
  shape: number[];
  offset: number;
  bytes: number;
  group_size?: number;
  scales_offset?: number;
  scales_bytes?: number;
}

export interface GDNModelConfig {
  vocab_size: number;
  hidden_size: number;
  intermediate_size: number;
  num_hidden_layers: number;
  layer_types: Array<'linear_attention' | 'full_attention' | 'deltanet' | 'attention'>;
  num_attention_heads: number;
  num_key_value_heads: number;
  head_dim: number;
  max_position_embeddings: number;
  rms_norm_eps: number;
  positions: 'nope' | 'rope';
  rope_theta: number;
  qk_norm: boolean;
  value_residual: boolean;
  attn_gate: 'softplus' | 'sigmoid' | null;
  feed_forward: 'swiglu' | 'gelu';
  tie_word_embeddings: boolean;
  deltanet_heads: number;
  deltanet_head_dim: number;
  deltanet_conv: number;
  allow_neg_eigval: boolean;
}

export interface GDNBundleManifest {
  format: 'nothingup-gdn-q4-v1';
  group_size: number;
  total_bytes: number;
  model: GDNModelConfig;
  tensors: Record<string, GDNTensorEntry>;
}

export interface GDNStepOptions {
  /** Advance all DeltaNet + KV layers, skipping the heavy 32k-row LM-head matvec. */
  skipLogits?: boolean;
}
