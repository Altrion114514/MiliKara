import type { MutableRefObject } from 'react';
import { api, ApiError } from '@/lib/api';
import { ingestRuntimeNotices, interruptRuntimeNoticesForOwner } from '@/lib/runtimeNotices';
import type { Job } from '@/lib/types';

export const isLiveJob = (j: Job): boolean => j.status === 'queued' || j.status === 'running';

export interface PollJobOptions {
  aliveRef: MutableRefObject<boolean>;
  terminalJobsRef: MutableRefObject<Map<string, Job>>;
  onUpdate: (j: Job) => void;
  intervalMs?: number;
  maxErrors?: number;
}

/** Poll ``GET /api/jobs/<id>`` until terminal, tolerating up to ``maxErrors`` consecutive transient failures. */
export async function pollJobWithRetry(initial: Job, opts: PollJobOptions): Promise<Job | null> {
  const {
    aliveRef,
    terminalJobsRef,
    onUpdate,
    intervalMs = 400,
    maxErrors = 3,
  } = opts;
  let cur = initial;
  ingestRuntimeNotices('job', cur.id, cur.notices, cur.status);
  onUpdate(cur);
  let errCount = 0;

  while (aliveRef.current && isLiveJob(cur)) {
    const delay = errCount > 0 ? intervalMs * (errCount + 1) : intervalMs;
    await new Promise((r) => setTimeout(r, delay));
    if (!aliveRef.current) return null;

    const doneEarly = terminalJobsRef.current.get(cur.id);
    if (doneEarly) {
      ingestRuntimeNotices('job', doneEarly.id, doneEarly.notices, doneEarly.status);
      cur = doneEarly;
      break;
    }

    let next: Job;
    try {
      next = await api.get<Job>(`/api/jobs/${cur.id}`);
      ingestRuntimeNotices('job', next.id, next.notices, next.status);
      errCount = 0;
    } catch (err) {
      if (!aliveRef.current) return null;
      if (err instanceof ApiError && err.status === 404) {
        interruptRuntimeNoticesForOwner('job', cur.id);
        throw err;
      }
      errCount += 1;
      if (errCount >= maxErrors) {
        throw err;
      }
      continue;
    }

    if (!aliveRef.current) return null;
    const doneWhileFetching = terminalJobsRef.current.get(cur.id);
    if (doneWhileFetching && isLiveJob(next)) {
      ingestRuntimeNotices('job', doneWhileFetching.id, doneWhileFetching.notices, doneWhileFetching.status);
      cur = doneWhileFetching;
      break;
    }
    cur = next;
    onUpdate(cur);
  }

  return aliveRef.current ? cur : null;
}
