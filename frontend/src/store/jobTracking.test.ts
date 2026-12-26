import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { resetRuntimeNotices, useRuntimeNotices } from '@/lib/runtimeNotices';
import type { Job, RuntimeNotice } from '@/lib/types';
import { mockApi, seedStore } from '@/test/helpers';
import { cancelJob, observeJobSnapshot, trackJob, useApp } from './app';

function job(overrides: Partial<Job> = {}): Job {
  return {
    id: 'dedupe-a',
    kind: 'audio-readings',
    project_id: 'p1',
    status: 'running',
    progress: 0.2,
    message: '听音识别中',
    error: null,
    created: 'z',
    finished: null,
    output: null,
    ...overrides,
  };
}

function notice(overrides: Partial<RuntimeNotice> = {}): RuntimeNotice {
  return {
    id: 'rocm-1',
    kind: 'rocm_cpu_fallback',
    stage: 'gpu_load',
    reason: 'rocm_load_failed',
    message: 'ROCm 加载失败，回退到 CPU。',
    state: 'active',
    meta: {},
    created_at: 1798167600000,
    updated_at: 1798167600000,
    ...overrides,
  };
}

const flush = async () => {
  for (let i = 0; i < 12; i += 1) await Promise.resolve();
};

describe('global job tracking', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    resetRuntimeNotices();
    seedStore();
    useApp.setState({ jobs: {}, jobHistory: {}, toasts: [] });
  });

  afterEach(() => {
    vi.clearAllTimers();
    vi.useRealTimers();
    resetRuntimeNotices();
  });

  it('joins duplicate subscriptions to one poller and settles, notifies and cleans up once', async () => {
    const resolvers: Array<(value: unknown) => void> = [];
    let gets = 0;
    mockApi({
      'GET /api/jobs/dedupe-a': () => {
        gets += 1;
        return new Promise((resolve) => { resolvers.push(resolve); });
      },
    });
    const first = vi.fn();
    const duplicate = vi.fn();
    const later = vi.fn();
    const initial = job({ notices: [notice()] });

    trackJob(initial, { label: '听音注音', onDone: first });
    trackJob({ ...initial, progress: 0.6 }, { label: '重复订阅', onDone: duplicate });
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
    expect(gets).toBe(0);

    await vi.advanceTimersByTimeAsync(300);
    expect(gets).toBe(1);
    expect(resolvers).toHaveLength(1);
    resolvers[0](job({ progress: 0.7, notices: [notice({ state: 'running', message: 'CPU 推理中' })] }));
    await flush();
    expect(useApp.getState().jobs['dedupe-a'].progress).toBe(0.7);
    expect(first).not.toHaveBeenCalled();
    expect(duplicate).not.toHaveBeenCalled();

    await vi.advanceTimersByTimeAsync(500);
    expect(gets).toBe(2);
    resolvers[1](job({
      status: 'succeeded',
      progress: 1,
      message: '完成',
      finished: 'z2',
      notices: [notice({ state: 'succeeded', message: 'CPU 回退后完成' })],
    }));
    await flush();

    expect(first).toHaveBeenCalledTimes(1);
    expect(first.mock.calls[0][0]).toMatchObject({ id: 'dedupe-a', status: 'succeeded' });
    expect(duplicate).not.toHaveBeenCalled();
    expect(useApp.getState().jobs['dedupe-a'].status).toBe('succeeded');
    expect(useApp.getState().jobHistory['dedupe-a'].status).toBe('succeeded');
    expect(useApp.getState().toasts.filter((t) => t.kind === 'ok' && t.title.includes('听音注音'))).toHaveLength(1);

    // A late subscriber only sees terminal history; no new timer, callback or toast.
    trackJob(job({ status: 'succeeded', progress: 1, finished: 'z2' }), { label: '重复订阅', onDone: later });
    // Nor can a conflicting late snapshot reopen or replace a terminal job.
    observeJobSnapshot(job({ status: 'cancelled', progress: 1, finished: 'z3' }));
    expect(useApp.getState().jobs['dedupe-a'].status).toBe('succeeded');
    expect(useApp.getState().jobHistory['dedupe-a'].status).toBe('succeeded');
    await vi.advanceTimersByTimeAsync(2000);
    expect(later).not.toHaveBeenCalled();
    expect(gets).toBe(2);
    expect(resolvers).toHaveLength(2);
    expect(useApp.getState().toasts.filter((t) => t.title.includes('听音注音'))).toHaveLength(1);
  });

  it('settles from a terminal cancel snapshot once and ignores a stale in-flight running response', async () => {
    const resolvers: Array<(value: unknown) => void> = [];
    let gets = 0;
    mockApi({
      'GET /api/jobs/race-a': () => {
        gets += 1;
        return new Promise((resolve) => { resolvers.push(resolve); });
      },
      'POST /api/jobs/race-a/cancel': () => job({
        id: 'race-a',
        status: 'cancelled',
        message: '已取消',
        finished: 'z2',
        notices: [notice({ state: 'cancelled', message: '取消时已回退到 CPU' })],
      }),
    });
    const done = vi.fn();
    trackJob(job({ id: 'race-a' }), { label: '听音注音', onDone: done });

    await vi.advanceTimersByTimeAsync(300);
    expect(gets).toBe(1);
    const cancelled = await cancelJob('race-a');
    expect(cancelled.status).toBe('cancelled');
    expect(done).toHaveBeenCalledTimes(1);
    expect(useApp.getState().jobs['race-a'].status).toBe('cancelled');
    expect(useApp.getState().toasts.filter((t) => t.title.includes('听音注音'))).toHaveLength(1);

    // The older GET now answers with a running snapshot: it must not revive or re-notify.
    resolvers[0](job({ id: 'race-a', status: 'running', progress: 0.5, notices: [notice({ message: '旧轮询快照' })] }));
    await flush();
    expect(useApp.getState().jobs['race-a'].status).toBe('cancelled');
    expect(useApp.getState().jobHistory['race-a'].status).toBe('cancelled');
    expect(done).toHaveBeenCalledTimes(1);
    expect(useApp.getState().toasts.filter((t) => t.title.includes('听音注音'))).toHaveLength(1);

    await vi.advanceTimersByTimeAsync(2000);
    expect(gets).toBe(1);
    expect(resolvers).toHaveLength(1);
  });

  it('retires an orphaned poller when its workspace is reset and ignores the late response', async () => {
    const resolvers: Array<(value: unknown) => void> = [];
    let gets = 0;
    mockApi({
      'GET /api/jobs/switch-a': () => {
        gets += 1;
        return new Promise((resolve) => { resolvers.push(resolve); });
      },
    });
    const done = vi.fn();
    trackJob(job({ id: 'switch-a', project_id: 'p-old' }), { label: '旧项目听音注音', onDone: done });
    await vi.advanceTimersByTimeAsync(300);
    expect(gets).toBe(1);

    // Closing/switching a workspace clears its store; this old GET is still in flight.
    useApp.setState({ pid: 'p-new', jobs: {}, jobHistory: {} });
    resolvers[0](job({
      id: 'switch-a',
      project_id: 'p-old',
      progress: 0.8,
      notices: [notice()],
    }));
    await flush();

    expect(useApp.getState().jobs['switch-a']).toBeUndefined();
    expect(useApp.getState().jobHistory['switch-a']).toBeUndefined();
    expect(done).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(5000);
    expect(gets).toBe(1);
    expect(resolvers).toHaveLength(1);
  });
});
