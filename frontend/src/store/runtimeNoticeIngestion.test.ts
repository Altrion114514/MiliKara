import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '@/lib/api';
import { pollJobWithRetry } from '@/lib/jobPoll';
import {
  acknowledgeRuntimeNotice,
  resetRuntimeNotices,
  runtimeNoticeKey,
  useRuntimeNotices,
} from '@/lib/runtimeNotices';
import type { Job, PipelineTask, RuntimeNotice } from '@/lib/types';
import { mockApi, seedStore } from '@/test/helpers';
import { cancelJob, resumeJobs, trackJob, useApp } from './app';
import { addTask, loadTasks, useSimple } from './simple';

function notice(overrides: Partial<RuntimeNotice> = {}): RuntimeNotice {
  return {
    id: 'rocm-1',
    kind: 'rocm_cpu_fallback',
    stage: 'gpu_load',
    reason: 'rocm_load_failed',
    message: 'ROCm 加载失败，CPU 已接管。',
    state: 'active',
    meta: {},
    created_at: 1798167600000,
    updated_at: 1798167600000,
    ...overrides,
  };
}

function job(overrides: Partial<Job> = {}): Job {
  return {
    id: 'job-1',
    kind: 'align',
    project_id: 'p1',
    status: 'running',
    progress: 0.4,
    message: '',
    error: null,
    created: 'z',
    finished: null,
    output: null,
    ...overrides,
  };
}

function task(overrides: Partial<PipelineTask> = {}): PipelineTask {
  return {
    id: 'task-1',
    created: 'z',
    finished: null,
    name: '示例任务',
    mode: 'lrc',
    media_filename: 'song.mp4',
    lyrics_kind: 'link',
    lyrics_input: 'x',
    status: 'running',
    project_id: null,
    stages: [],
    progress: 0.5,
    message: '',
    error: null,
    detail: null,
    warnings: [],
    outputs: {},
    ...overrides,
  };
}

const pending = () => [...useRuntimeNotices.getState().pending.values()];
const pendingKeys = () => pending().map((entry) => entry.key);

beforeEach(() => {
  vi.useFakeTimers();
  resetRuntimeNotices();
  localStorage.clear();
  seedStore();
  useSimple.setState({ tasks: [] });
});

afterEach(() => {
  vi.clearAllTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  resetRuntimeNotices();
});

describe('task polling ingestion', () => {
  it('feeds every raw task snapshot, coalesces repeats, honors local dismissal, and isolates task ids', async () => {
    const firstNotice = notice({ message: '任务一的回退说明' });
    let snapshots = [
      task({ id: 'task-1', status: 'succeeded', notices: [firstNotice] }),
      task({ id: 'task-2', status: 'failed', error: 'failed elsewhere', notices: [notice({ message: '任务二的独立说明' })] }),
    ];
    mockApi({ 'GET /api/tasks': () => structuredClone(snapshots) });

    await loadTasks();
    const key1 = runtimeNoticeKey('task', 'task-1', 'rocm-1');
    const key2 = runtimeNoticeKey('task', 'task-2', 'rocm-1');
    expect(pendingKeys()).toEqual([key1, key2]);
    // A terminal task status never rewrites the notice's own wire state; the
    // overall lifecycle is retained separately for the alert's owner summary.
    expect(pending().map((entry) => entry.notice.state)).toEqual(['active', 'active']);
    expect(pending().map((entry) => entry.ownerStatus)).toEqual(['succeeded', 'failed']);
    const inbox = useRuntimeNotices.getState().pending;

    // Exactly the same poll result (even with a different local status mapping
    // or old task already terminal) must not churn the inbox.
    await loadTasks();
    expect(useRuntimeNotices.getState().pending).toBe(inbox);
    expect(useSimple.getState().tasks.map((x) => x.status)).toEqual(['succeeded', 'failed']);

    acknowledgeRuntimeNotice(key1);
    await loadTasks();
    expect(pendingKeys()).toEqual([key2]);

    // A genuinely new notice id on task-1 opens a new entry; the old id stays dismissed.
    snapshots = [task({
      id: 'task-1',
      status: 'waiting',
      notices: [firstNotice, notice({ id: 'rocm-2', message: '任务一的新回退事件', state: 'running' })],
    })];
    await loadTasks();
    expect(pendingKeys()).toEqual([key2, runtimeNoticeKey('task', 'task-1', 'rocm-2')]);
  });

  it('captures a notice returned by the direct task-creation request', async () => {
    const created = task({ status: 'queued', notices: [notice({ message: '新任务回退到 CPU' })] });
    mockApi({ 'POST /api/tasks': () => structuredClone(created) });
    await addTask(new File(['x'], 'song.mp4', { type: 'video/mp4' }), 'https://music.163.com/song?id=1', 'lrc', '示例任务');
    expect(pendingKeys()).toEqual([runtimeNoticeKey('task', 'task-1', 'rocm-1')]);
    expect(pending()[0].notice.message).toBe('新任务回退到 CPU');
  });
});

describe('job polling ingestion', () => {
  it('ingests the tracked snapshot immediately, then merges updated and new notices from the timed poll', async () => {
    const initialNotice = notice({ message: '正在回退到 CPU', state: 'active', stage: 'gpu_load' });
    const failedNotice = notice({ message: '回退后处理失败', state: 'failed', stage: 'align' });
    const extraNotice = notice({ id: 'rocm-2', message: '取消说明', state: 'cancelled', stage: 'align' });
    const initial = job({ id: 'track-1', notices: [initialNotice] });
    const failed = job({ id: 'track-1', status: 'failed', error: 'boom', notices: [failedNotice, extraNotice] });
    mockApi({ 'GET /api/jobs/track-1': () => structuredClone(failed) });

    trackJob(initial, { label: '对齐' });
    expect(pendingKeys()).toEqual([runtimeNoticeKey('job', 'track-1', 'rocm-1')]);
    expect(useRuntimeNotices.getState().pending.get(runtimeNoticeKey('job', 'track-1', 'rocm-1'))?.notice.message)
      .toBe('正在回退到 CPU');

    await vi.advanceTimersByTimeAsync(300);
    await Promise.resolve();
    expect(pendingKeys()).toEqual([
      runtimeNoticeKey('job', 'track-1', 'rocm-1'),
      runtimeNoticeKey('job', 'track-1', 'rocm-2'),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'failed', message: '回退后处理失败' });
    // Notice states stay authoritative for their own attempts even when the
    // whole job failed; the merged owner status is displayed separately.
    expect(pending()[1].notice).toMatchObject({ state: 'cancelled', message: '取消说明' });
    expect(pending().map((entry) => entry.ownerStatus)).toEqual(['failed', 'failed']);
    expect(useApp.getState().jobs['track-1'].status).toBe('failed');
  });

  it('ingests terminal history jobs and live jobs when resuming, before branching on status', async () => {
    const done = job({ id: 'done-1', status: 'succeeded', notices: [notice({ message: '历史任务回退成功', state: 'succeeded' })] });
    const live = job({ id: 'live-1', notices: [notice({ message: '恢复中的实时任务' })] });
    mockApi({ 'GET /api/projects/p1/jobs': () => structuredClone([done, live]) });

    await resumeJobs('p1');
    expect(pendingKeys()).toEqual([
      runtimeNoticeKey('job', 'done-1', 'rocm-1'),
      runtimeNoticeKey('job', 'live-1', 'rocm-1'),
    ]);
    expect(useApp.getState().jobHistory['done-1'].status).toBe('succeeded');
    expect(useApp.getState().jobs['live-1'].status).toBe('running');
  });

  it('ingests the authoritative snapshot returned by cancellation', async () => {
    mockApi({
      'POST /api/jobs/cancel-1/cancel': () => job({
        id: 'cancel-1',
        status: 'cancelled',
        notices: [notice({ message: '取消时已回退到 CPU', state: 'cancelled' })],
      }),
    });
    await cancelJob('cancel-1');
    expect(pendingKeys()).toEqual([runtimeNoticeKey('job', 'cancel-1', 'rocm-1')]);
    expect(pending()[0].notice.state).toBe('cancelled');
    expect(useApp.getState().jobs['cancel-1'].status).toBe('cancelled');
  });

  it('ingests the initial, intermediate, and terminal snapshots in the retrying poller', async () => {
    const initial = job({ id: 'poll-1', status: 'queued', notices: [notice({ message: '排队时已回退' })] });
    const running = job({
      id: 'poll-1',
      status: 'running',
      notices: [notice({ message: 'CPU 推理中', state: 'running', stage: 'gpu_forward' })],
    });
    const succeeded = job({
      id: 'poll-1',
      status: 'succeeded',
      notices: [
        // The later job status is terminal, but these wire notices do not
        // report attempt completion: active stays active and resolved has no
        // explicit successful outcome.
        notice({ message: 'CPU 推理完成', state: 'active', stage: 'gpu_forward' }),
        notice({ id: 'rocm-2', message: '第二条完成说明', state: 'resolved', stage: 'forward' }),
      ],
    });
    let calls = 0;
    mockApi({ 'GET /api/jobs/poll-1': () => structuredClone(calls++ === 0 ? running : succeeded) });
    const onUpdate = vi.fn();
    const request = pollJobWithRetry(initial, {
      aliveRef: { current: true },
      terminalJobsRef: { current: new Map() },
      onUpdate,
      intervalMs: 1,
    });
    await vi.runAllTimersAsync();
    const final = await request;

    expect(final?.status).toBe('succeeded');
    expect(onUpdate).toHaveBeenCalledTimes(3);
    expect(pendingKeys()).toEqual([
      runtimeNoticeKey('job', 'poll-1', 'rocm-1'),
      runtimeNoticeKey('job', 'poll-1', 'rocm-2'),
    ]);
    expect(pending()[0].notice.message).toBe('CPU 推理完成');
    expect(pending()[1].notice.message).toBe('第二条完成说明');
    expect(pending().map((entry) => entry.notice.state)).toEqual(['active', 'resolved']);
    expect(pending().map((entry) => entry.ownerStatus)).toEqual(['succeeded', 'succeeded']);
    expect(pending()[0].notice.stage).toBe('gpu_forward');
    expect(pending()[1].notice.stage).toBe('forward');
  });

  it('feeds notices from successful direct API responses into the same isolated inbox', async () => {
    mockApi({
      'GET /api/status-sample': () => job({
        id: 'direct-1',
        notices: [notice({ message: '后台状态接口返回的回退' })],
      }),
    });
    const response = await api.get<Job>('/api/status-sample');
    expect(response.id).toBe('direct-1');
    expect(pendingKeys()).toEqual([runtimeNoticeKey('job', 'direct-1', 'rocm-1')]);
  });

  it('keeps an active observer notice active and records the failed owner separately', async () => {
    mockApi({
      'GET /api/status-terminal': () => job({
        id: 'direct-failed',
        status: 'failed',
        notices: [notice({ message: 'ROCm 不可用，CPU 也未能完成。', state: 'active', stage: 'gpu_forward' })],
      }),
    });
    await api.get<Job>('/api/status-terminal');
    expect(pendingKeys()).toEqual([runtimeNoticeKey('job', 'direct-failed', 'rocm-1')]);
    expect(pending()[0]).toMatchObject({
      notice: { state: 'active', stage: 'gpu_forward' },
      ownerStatus: 'failed',
    });
  });
});
