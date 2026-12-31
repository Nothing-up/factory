// Shared React workflow hooks for Nothing Up Factory studios (quota, jobs, pipelines, library eligibility).

import { useCallback, useEffect, useState } from 'react';
import { desktopBridge } from '../api';
import { factoryApi, type ApiEnvelopeResult } from '../factoryApi';
import { useLogin } from '../login';
import type { CatalogueReply, ContentPipelineRecord, ListPipelinesReply } from '../pipelinesModel';

function useFactoryAuthState(): { ready: boolean; allowed: boolean } {
  const isDesktop = Boolean(desktopBridge());
  const login = useLogin();
  if (isDesktop) return { ready: true, allowed: true };
  if (login === null) return { ready: false, allowed: false };
  return { ready: true, allowed: Boolean(login.logged_in) };
}

export interface UseTrainingQuotaResult<T> {
  quota: T | null;
  reload: () => Promise<void>;
}

/** Load and refresh the signed-in builder's training credit quota (`/api/settings/training_quota`). */
export function useTrainingQuota<T extends { username?: string | null } = { username?: string | null }>(): UseTrainingQuotaResult<T> {
  const { ready, allowed } = useFactoryAuthState();
  const [quota, setQuota] = useState<T | null>(null);

  const reload = useCallback(async () => {
    if (!allowed) {
      if (ready) setQuota(null);
      return;
    }
    try {
      const data = await factoryApi.getTrainingQuota<T>();
      if (data?.username) setQuota(data);
    } catch {
      /* visitor / offline */
    }
  }, [allowed, ready]);

  useEffect(() => {
    if (!ready) return;
    if (!allowed) {
      setQuota(null);
      return;
    }
    void reload();
  }, [allowed, ready, reload]);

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
  const { ready, allowed } = useFactoryAuthState();
  const [data, setData] = useState<T | null>(null);
  const [status, setStatus] = useState<number>(0);
  const [loading, setLoading] = useState(false);

  const reload = useCallback(async (showSpinner = false): Promise<ApiEnvelopeResult<T>> => {
    if (!allowed) {
      setData(null);
      if (ready) setStatus(401);
      return { ok: false, status: 401, data: null };
    }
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
  }, [allowed, ready, credentials, cache]);

  useEffect(() => {
    if (!ready) return;
    if (!allowed) {
      setData(null);
      setStatus(401);
      setLoading(false);
      return;
    }
    void reload(true);
    if (!pollMs || pollMs <= 0) return;
    const id = window.setInterval(() => {
      void reload(false);
    }, pollMs);
    return () => window.clearInterval(id);
  }, [allowed, ready, pollMs, reload]);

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
  const { ready, allowed } = useFactoryAuthState();
  const [catalogue, setCatalogue] = useState<CatalogueReply | null>(null);
  const [mine, setMine] = useState<ContentPipelineRecord[]>([]);
  const [shared, setShared] = useState<ContentPipelineRecord[]>([]);
  const [needsLogin, setNeedsLogin] = useState(false);
  const [username, setUsername] = useState<string | null>(null);

  const reloadCatalogue = useCallback(async () => {
    try {
      const cat = await factoryApi.getPipelinesCatalogue<CatalogueReply>();
      if (cat) setCatalogue(cat);
    } catch {
      /* offline / dev fallback */
    }
  }, []);

  const reload = useCallback(async () => {
    const tasks: Array<Promise<unknown>> = [reloadCatalogue()];
    if (allowed) {
      tasks.push(
        factoryApi.getPipelines<ListPipelinesReply>().then((res) => {
          if (res.ok && res.data) {
            setNeedsLogin(Boolean(res.data.login));
            setUsername(res.data.username ?? null);
            setMine(res.data.mine ?? []);
            setShared(res.data.shared ?? []);
          } else if (res.status === 401) {
            setNeedsLogin(true);
          }
        }).catch(() => {
          /* offline / dev fallback */
        }),
      );
    } else if (ready) {
      setNeedsLogin(true);
      setUsername(null);
      setMine([]);
      setShared([]);
    }
    await Promise.allSettled(tasks);
  }, [allowed, ready, reloadCatalogue]);

  useEffect(() => {
    void reloadCatalogue();
  }, [reloadCatalogue]);

  useEffect(() => {
    if (!ready) return;
    if (!allowed) {
      setNeedsLogin(true);
      setUsername(null);
      setMine([]);
      setShared([]);
      return;
    }
    void reload();
  }, [allowed, ready, reload]);

  const hasRunning = mine.some((p) => p.status === 'running');
  useEffect(() => {
    if (!allowed || !hasRunning || pollMs <= 0) return;
    const timer = window.setInterval(() => {
      void reload();
    }, pollMs);
    return () => window.clearInterval(timer);
  }, [allowed, hasRunning, pollMs, reload]);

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
