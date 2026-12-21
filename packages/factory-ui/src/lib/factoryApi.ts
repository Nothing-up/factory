// Unified API wrapper for Nothing Up Factory endpoints, built on @nothingup/web-core/lib/api.
// Every Factory request flows through `api.get` / `api.post` / `api.postForm` so desktop bridge
// auth headers (`X-NothingUp-Token`), `publicUrl()` rewriting, and `ApiError` normalization apply uniformly.

import { api, ApiError, multipartPost } from '@nothingup/web-core/lib/api';

export interface ApiEnvelopeResult<T> {
  ok: boolean;
  status: number;
  data: T | null;
  error?: string;
}

/** Extract a structured `{ ok, status, data, error }` envelope even when `api.*` throws an `ApiError`. */
export function envelopeFromError<T = Record<string, unknown>>(err: unknown): ApiEnvelopeResult<T> {
  if (err instanceof ApiError) {
    const data = err.data && typeof err.data === 'object' ? (err.data as T) : null;
    return {
      ok: false,
      status: err.status,
      data,
      error: err.message,
    };
  }
  return {
    ok: false,
    status: 0,
    data: null,
    error: err instanceof Error ? err.message : String(err),
  };
}

async function getEnvelope<T>(url: string, opt?: { credentials?: RequestCredentials; cache?: RequestCache; signal?: AbortSignal }): Promise<ApiEnvelopeResult<T>> {
  try {
    const data = await api.get<T>(url, opt);
    return { ok: true, status: 200, data };
  } catch (err) {
    return envelopeFromError<T>(err);
  }
}

async function postEnvelope<T>(
  url: string,
  body?: unknown,
  opt?: { credentials?: RequestCredentials; cache?: RequestCache; signal?: AbortSignal },
): Promise<ApiEnvelopeResult<T>> {
  try {
    const data = await api.post<T>(url, body, opt);
    return { ok: true, status: 200, data };
  } catch (err) {
    return envelopeFromError<T>(err);
  }
}

export const factoryApi = {
  // Library & eligibility
  getLibraryTree: <T = unknown>() => api.get<T>('/api/library/tree'),
  getLibraryEligibility: <T = unknown>(params: { model_class: string; licence: string }) => {
    const qs = new URLSearchParams(params);
    return api.get<T>(`/api/factory/library-eligibility?${qs.toString()}`);
  },

  // Quota & templates
  getTrainingQuota: <T = unknown>() => api.get<T>('/api/settings/training_quota'),
  getTemplates: <T = unknown>() =>
    api.get<T>('/api/factory/templates', { credentials: 'same-origin', cache: 'no-store' }),

  // Hull screens
  getHullScreenStatus: <T = unknown>() =>
    api.get<T>('/api/factory/hull-screen/status', { credentials: 'same-origin', cache: 'no-store' }),
  launchHullScreen: <T = unknown>(body: Record<string, unknown>) =>
    postEnvelope<T>('/api/factory/hull-screen/launch', body, { credentials: 'same-origin' }),

  // Composer / preflight / registration
  inspectSpec: <T = unknown>(spec: Record<string, unknown>) =>
    api.post<T>('/api/factory/inspect', { spec }),
  composeSpec: <T = unknown>(payload: Record<string, unknown>) =>
    api.post<T>('/api/factory/compose', payload),
  registerRun: <T = unknown>(payload: Record<string, unknown>, opt?: { credentials?: RequestCredentials }) =>
    postEnvelope<T>('/api/factory/register', payload, opt),

  // Jobs & lanes
  getJobs: <T = unknown>(opt?: { credentials?: RequestCredentials; cache?: RequestCache }) =>
    getEnvelope<T>('/api/factory/jobs', opt),
  cancelJob: <T = unknown>(jobId: string, opt?: { credentials?: RequestCredentials }) =>
    postEnvelope<T>('/api/factory/jobs/cancel', { job_id: jobId }, opt),
  retryJob: <T = unknown>(payload: { run_id?: string; text: string; lane?: string }) =>
    postEnvelope<T>('/api/factory/jobs/retry', payload, { credentials: 'same-origin' }),
  reopenLane: <T = unknown>(laneName: string, why: string) =>
    postEnvelope<T>(`/api/factory/lanes/${encodeURIComponent(laneName)}/open`, { why }, { credentials: 'same-origin' }),

  // Experiments dynamic launch endpoint
  postExperiment: <T = unknown>(endpoint: string, body: Record<string, unknown>) =>
    postEnvelope<T>(endpoint, body, { credentials: 'same-origin' }),

  // Pipelines
  getPipelinesCatalogue: <T = unknown>() => api.get<T>('/api/factory/pipelines/catalogue'),
  getPipelines: <T = unknown>() => getEnvelope<T>('/api/factory/pipelines'),
  savePipeline: <T = unknown>(payload: Record<string, unknown>) =>
    postEnvelope<T>('/api/factory/pipelines/save', payload),
  uploadPipelineFile: <T = unknown>(payload: Record<string, unknown>) =>
    postEnvelope<T>('/api/factory/pipelines/upload', payload),
  uploadPipelineForm: <T = unknown>(formData: FormData) =>
    multipartPost<T>('/api/factory/pipelines/upload', formData),
  runPipeline: <T = unknown>(payload: Record<string, unknown>) =>
    postEnvelope<T>('/api/factory/pipelines/run', payload),
  deletePipeline: <T = unknown>(pipelineId: string) =>
    postEnvelope<T>('/api/factory/pipelines/delete', { pipeline_id: pipelineId }),
  parsePipelineYaml: <T = unknown>(yaml: string) =>
    api.post<T>('/api/factory/pipelines/yaml', { action: 'parse', yaml }),

  // Hugging Face preflight & support ticket
  getHfPreflight: <T = unknown>(repo: string) =>
    api.get<T>(`/api/factory/hf/preflight?repo=${encodeURIComponent(repo)}`),
  requestHfSupport: <T = unknown>(payload: Record<string, unknown>) =>
    api.post<T>('/api/factory/hf/request-support', payload),

  // Teaching Studio
  getTeachingOptions: <T = unknown>(queryString: string) =>
    getEnvelope<T>(`/api/factory/teaching/options?${queryString}`),
  getTeachingJobs: <T = unknown>() => api.get<T>('/api/factory/teaching/jobs'),
  cancelTeachingJob: <T = unknown>(jobId: string) =>
    postEnvelope<T>('/api/factory/teaching/jobs/cancel', { job_id: jobId }),
  submitTeachingAction: <T = unknown>(mode: 'preview' | 'launch', body: Record<string, unknown>) =>
    postEnvelope<T>(`/api/factory/teaching/${mode}`, body),
};
