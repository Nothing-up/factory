// @nothingup/factory-ui — single source of truth for Nothing Up Factory across Web, macOS, Windows, and Linux.

export { default as FactoryShell, type FactoryShellProps, type ShellTab } from './src/components/FactoryShell';
export { default as LocalFactory } from './src/components/islands/LocalFactory';
export { default as InferenceStudio } from './src/components/islands/InferenceStudio';
export { default as TrainFromScratch } from './src/components/islands/TrainFromScratch';
export { default as Factory } from './src/components/islands/Factory';
export { default as FineTuneStudio } from './src/components/islands/FineTuneStudio';
export { default as ExperimentsStudio } from './src/components/islands/ExperimentsStudio';
export { default as ScreenFirst } from './src/components/islands/ScreenFirst';
export { default as PipelinesStudio, type ContentPipelineRecord } from './src/components/islands/PipelinesStudio';
export { default as IntermediateFactory } from './src/components/islands/IntermediateFactory';
export { default as TrainingPipeline } from './src/components/islands/TrainingPipeline';
export { default as TeacherStudio } from './src/components/islands/TeacherStudio';
export { default as HfModelCatalogue } from './src/components/islands/HfModelCatalogue';
export { default as LibraryPicker, type LibrarySelection } from './src/components/islands/LibraryPicker';
export { default as BrowserTrainer } from './src/components/islands/BrowserTrainer';
export { default as BeginnerBench, computeTokeniserStats } from './src/components/islands/BeginnerBench';
export { default as SimpleScratchBench } from './src/components/islands/SimpleScratchBench';
export {
  allocateLibrary,
  buildSimpleScratchSpec,
  CAPABILITY_PURPOSES,
  competitiveTokenBudgets,
  computeContinuousScratchQuotes,
  CONTROL_TOKEN_STANDARDS,
  controlTokensFor,
  detectControlTokenStandard,
  DOMAIN_TAGS,
  synthesizeHull,
} from './src/lib/scratchPlannerModel';

export { factoryModes, type FactoryMode, type FactoryModeInfo } from './src/lib/factoryModes';
export {
  computePhaseWingShares,
  computeRunIdClient,
  estimateHullMetrics,
  expandLayers,
  NOT_HASHED,
  type LayerToken,
} from './src/lib/factoryMath';
export { readFactoryDraft, writeFactoryDraft, type FactoryDraft, type SurfaceMode } from './src/lib/factoryDraft';
export { api, ApiError, desktopBridge, desktopAuthHeaders, publicUrl, type DesktopBridge } from './src/lib/api';
export { useApi, useRoute } from './src/lib/useApi';
export { fetchLogin, useLogin, LOGIN_EVENT, type LoginState } from './src/lib/login';
export type { JsonSchema, Problem } from './src/lib/runSchema';
export type { HintKind } from './src/lib/specYaml';
export { default as defaultRunSchema } from './src/data/run.schema.json';
export {
  GDN_KERNELS,
  NothingUpGDNCPU,
  NothingUpGDNWebGPU,
  createNothingUpGDNRuntime,
  matvecQ4_0,
  softplusGateScalar,
  unpackQ4_0,
  type GDNBundleManifest,
  type GDNModelConfig,
  type GDNTensorEntry,
  type LoadedQ4Tensor,
  type NothingUpGDNRuntime,
} from './src/lib/nedkelly/gpu/gdn_runtime';
