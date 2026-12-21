// Shared React workflow hooks for Nothing Up Factory studios (quota, jobs, pipelines, library eligibility).

import { useCallback, useEffect, useState } from 'react';
import { factoryApi } from '../factoryApi';
import type { CatalogueReply, ContentPipelineRecord, ListPipelinesReply } from '../pipelinesModel';

export interface UseTrainingQuotaResult<T> {
  quota: T | null;
  reload: () => Promise<void>;
}

/** Load and refresh the signed-in builder's training credit quota (`/api/settings/training_quota`). */
export function useTrainingQuota<T extends { username?: string | null } = { username?: string | null }>(): UseTrainingQuotaResult<T> {
  const [quota, setQuota] = useState<T | null>(null);

  const reload = useCallback(async () => {
    try {
      const data = await factoryApi.getTrainingQuota<T>();
      if (data?.username) setQuota(data);
    } catch {
      /* visitor / offline */
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { quota, reload };
}

export interface UseFactoryJobsOptions {
  credentials?: RequestCredentials;
  cache?: RequestCache;
  pollMs?: number;
}

/** Poll and cancel Factory queue jobs (`/api/factory/jobs`). */
export function useFactoryJobs<T = unknown>(options: UseFactoryJobsOptions = {}) {
  const { credentials, cache, pollMs } = options;
  const [data, setData] = useState<T | null>(null);
  const [status, setStatus] = useState<number>(0);
  const [loading, setLoading] = useState(false);

  const reload = useCallback(async (showSpinner = false) => {
    if (showSpinner) setLoading(true);
    const res = await factoryApi.getJobs<T>({ credentials, cache });
    setStatus(res.status);
    if (res.ok && res.data) {
      setData(res.data);
    } else if (!res.ok) {
      setData(null);
    }
    if (showSpinner) setLoading(false);
    return res;
  }, [credentials, cache]);

  useEffect(() => {
    void reload(true);
    if (!pollMs || pollMs <= 0) return;
    const id = window.setInterval(() => {
      void reload(false);
    }, pollMs);
    return () => window.clearInterval(id);
  }, [pollMs, reload]);

  const cancel = useCallback(
    async (jobId: string) => {
      const res = await factoryApi.cancelJob<{ cancelled?: boolean; error?: string }>(jobId, { credentials });
      return res;
    },
    [credentials],
  );

  return { data, status, loading, reload, cancel };
}

/** Load Factory pipeline catalogue + user/shared pipelines (`/api/factory/pipelines`). */
export function useFactoryPipelines(options: { pollMs?: number } = {}) {
  const { pollMs = 2500 } = options;
  const [catalogue, setCatalogue] = useState<CatalogueReply | null>(null);
  const [mine, setMine] = useState<ContentPipelineRecord[]>([]);
  const [shared, setShared] = useState<ContentPipelineRecord[]>([]);
  const [needsLogin, setNeedsLogin] = useState(false);
  const [username, setUsername] = useState<string | null>(null);

  const reload = useCallback(async () => {
    try {
      const [catRes, listRes] = await Promise.allSettled([
        factoryApi.getPipelinesCatalogue<CatalogueReply>(),
        factoryApi.getPipelines<ListPipelinesReply>(),
      ]);
      if (catRes.status === 'fulfilled' && catRes.value) {
        setCatalogue(catRes.value);
      }
      if (listRes.status === 'fulfilled') {
        const res = listRes.value;
        if (res.ok && res.data) {
          setNeedsLogin(Boolean(res.data.login));
          setUsername(res.data.username ?? null);
          setMine(res.data.mine ?? []);
          setShared(res.data.shared ?? []);
        } else if (res.status === 401) {
          setNeedsLogin(true);
        }
      }
    } catch {
      /* offline / dev fallback */
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  const hasRunning = mine.some((p) => p.status === 'running');
  useEffect(() => {
    if (!hasRunning || pollMs <= 0) return;
    const timer = window.setInterval(() => {
      void reload();
    }, pollMs);
    return () => window.clearInterval(timer);
  }, [hasRunning, pollMs, reload]);

  return { catalogue, mine, shared, needsLogin, username, reload };
}

/** Query Library eligibility matrix for a given model class & licence posture. */
export function useLibraryEligibility<T extends { error?: string } = { error?: string }>(
  modelClass: string,
  licence: string,
) {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let active = true;
    setLoading(true);
    factoryApi
      .getLibraryEligibility<T>({ model_class: modelClass, licence })
      .then((res) => {
        if (!active) return;
        setData(res && !res.error ? res : null);
      })
      .catch(() => {
        if (active) setData(null);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [modelClass, licence]);

  return { data, loading };
}
