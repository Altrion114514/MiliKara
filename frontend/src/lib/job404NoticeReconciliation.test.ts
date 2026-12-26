import { createElement } from 'react';
import { act, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RuntimeNoticeHost } from '@/components/shell/RuntimeNoticeHost';
import {
  acknowledgeRuntimeNotice,
  ingestRuntimeNotices,
  interruptRuntimeNoticesForOwner,
  resetRuntimeNotices,
  runtimeNoticeAckStorageKey,
  runtimeNoticeDescription,
  runtimeNoticeKey,
  runtimeNoticeOwnerStatusLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  useRuntimeNotices,
  type PendingRuntimeNotice,
} from '@/lib/runtimeNotices';
import type { Job, RuntimeNotice } from '@/lib/types';
import { trackJob, useApp } from '@/store/app';
import { mockApi, renderUI, seedStore } from '@/test/helpers';

function job(id: string, overrides: Partial<Job> = {}): Job {
  return {
    id,
    kind: 'audio-readings',
    project_id: 'p1',
    status: 'running',
    progress: 0.2,
    message: '听音识别中',
    error: null,
    created: 'job-created',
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
    message: 'ROCm 加载失败，已切换到 CPU 继续处理。',
    state: 'active',
    meta: {},
    created_at: 1798167600000,
    updated_at: 1798167600000,
    ...overrides,
  };
}

function entries(): PendingRuntimeNotice[] {
  return [...useRuntimeNotices.getState().pending.values()];
}

async function flushMicrotasks() {
  for (let i = 0; i < 16; i += 1) await Promise.resolve();
}

async function advance(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms);
    await flushMicrotasks();
  });
}

const notFound = () => new Response(JSON.stringify({ detail: 'job not found' }), {
  status: 404,
  headers: { 'Content-Type': 'application/json' },
});

beforeEach(() => {
  vi.useFakeTimers();
  resetRuntimeNotices();
  localStorage.clear();
  seedStore();
});

afterEach(() => {
  vi.clearAllTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  resetRuntimeNotices();
  localStorage.clear();
});

describe('job GET 404 runtime notice reconciliation', () => {
  it('settles an unacknowledged active notice as interrupted in the visible alert and keeps stale snapshots out', async () => {
    let gets = 0;
    mockApi({
      'GET /api/jobs/job-404': () => {
        gets += 1;
        return notFound();
      },
    });
    renderUI(createElement(RuntimeNoticeHost));
    const key = runtimeNoticeKey('job', 'job-404', 'rocm-1');
    const onDone = vi.fn();
    const active = notice();

    act(() => {
      trackJob(job('job-404', { notices: [active] }), { label: '听音识别', onDone });
    });

    const beforeEntry = useRuntimeNotices.getState().pending.get(key)!;
    expect(beforeEntry.ownerStatus).toBe('running');
    expect(entries().map((entry) => entry.key)).toEqual([key]);
    const dialog = screen.getByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(dialog).getByText('运行中')).toBeInTheDocument();
    expect(within(dialog).getByText('回退进行中')).toBeInTheDocument();
    expect(runtimeNoticeDescription('active', 'running')).toContain('任务会自动继续');

    // The next detailed-mode poll receives an explicit server 404.
    await advance(300);
    expect(gets).toBe(1);

    const failed = useApp.getState().jobs['job-404'];
    expect(failed.status).toBe('failed');
    expect(failed.error).toContain('本地服务已重启');
    expect(onDone).toHaveBeenCalledTimes(1);

    // Only the local owner lifecycle changed: no new notice, success or resolved state was invented.
    expect(entries().map((entry) => entry.key)).toEqual([key]);
    const settled = useRuntimeNotices.getState().pending.get(key)!;
    expect(settled).not.toBe(beforeEntry);
    expect(settled.notice).toBe(beforeEntry.notice);
    expect(settled.notice.state).toBe('active');
    expect(settled.notice.message).toBe(active.message);
    expect(settled.ownerStatus).toBe('interrupted');

    expect(dialog).toHaveAccessibleName('任务已中断，CPU 回退结果未确认');
    expect(dialog).toHaveAccessibleDescription(runtimeNoticeDescription('active', 'interrupted'));
    expect(within(dialog).getByText('结果未知（任务已中断）')).toBeInTheDocument();
    expect(within(dialog).getByText('已中断')).toBeInTheDocument();
    // The wire message stays queued for audit, but the interrupted alert
    // replaces its stale continuation copy with explicitly historical copy.
    expect(within(dialog).queryByText(active.message)).toBeNull();
    expect(within(dialog).getByText(/^后端中断前的最后一次上报仅代表中断前最后状态\/进度/)).toBeInTheDocument();
    expect(within(dialog).getByText('中断前最后阶段')).toBeInTheDocument();
    expect(within(dialog).queryByText('运行中')).toBeNull();
    expect(within(dialog).queryByText('回退进行中')).toBeNull();
    expect(within(dialog).queryByText('CPU 正在继续处理')).toBeNull();
    expect(dialog.textContent).not.toContain('任务会自动继续');

    // The 404 failed snapshot is terminal: polling stops and its completion callback is not repeated.
    await advance(5_000);
    expect(gets).toBe(1);
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(useApp.getState().jobs['job-404'].status).toBe('failed');

    // A successful snapshot from before the disappearance arriving late cannot revive or upgrade the alert.
    act(() => {
      ingestRuntimeNotices('job', 'job-404', [{
        ...notice(),
        state: 'running',
        message: '延迟到达的 CPU 推理中',
        updated_at: 1798167605000,
        revision: 99,
        sequence: 99,
      }], 'running');
      ingestRuntimeNotices('job', 'job-404', [{
        ...notice(),
        state: 'resolved',
        meta: { outcome: 'succeeded' },
        updated_at: 1798167606000,
        revision: 100,
        sequence: 100,
      }], 'succeeded');
    });
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(settled);
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
    expect(settled.ownerStatus).toBe('interrupted');
    expect(settled.notice.state).toBe('active');
    expect(dialog).toHaveAccessibleName('任务已中断，CPU 回退结果未确认');
    expect(within(dialog).queryByText('延迟到达的 CPU 推理中')).toBeNull();
    expect(within(dialog).queryByText('运行中')).toBeNull();
    expect(useApp.getState().jobs['job-404'].status).toBe('failed');
  });

  it('keeps other owners/projects and already-terminal success untouched', async () => {
    ingestRuntimeNotices('job', 'job-target', [notice()], 'running');
    ingestRuntimeNotices('job', 'job-other', [notice({ message: '其他任务自己的提醒。' })], 'running');
    ingestRuntimeNotices('job', 'job-other-project', [notice({ message: '另一个项目的提醒。' })], 'waiting');
    ingestRuntimeNotices('task', 'job-target', [notice({ message: '同名 task 的独立提醒。' })], 'running');
    ingestRuntimeNotices('job', 'job-succeeded', [notice({ message: '已经成功的任务。' })], 'succeeded');
    ingestRuntimeNotices('job', 'job-closed-notice', [notice({ state: 'failed', message: '后端已失败的提醒。' })], 'running');

    const before = useRuntimeNotices.getState().pending;
    const keys = [...before.keys()];
    const others = keys
      .filter((key) => key !== runtimeNoticeKey('job', 'job-target', 'rocm-1'))
      .map((key) => [key, before.get(key)!] as const);
    expect(keys).toHaveLength(6);

    interruptRuntimeNoticesForOwner('job', 'job-target');

    const after = useRuntimeNotices.getState().pending;
    expect([...after.keys()]).toEqual(keys);
    expect(after.size).toBe(6);
    expect(after.get(runtimeNoticeKey('job', 'job-target', 'rocm-1'))?.ownerStatus).toBe('interrupted');
    for (const [key, entry] of others) expect(after.get(key)).toBe(entry);

    expect(runtimeNoticeOwnerStatusLabel(after.get(runtimeNoticeKey('job', 'job-other', 'rocm-1'))?.ownerStatus)).toBe('运行中');
    expect(runtimeNoticeTitle('active', after.get(runtimeNoticeKey('job', 'job-other-project', 'rocm-1'))?.ownerStatus)).toBe('已切换到 CPU 继续处理');
    expect(after.get(runtimeNoticeKey('task', 'job-target', 'rocm-1'))?.ownerStatus).toBe('running');
    expect(runtimeNoticeOwnerStatusLabel(after.get(runtimeNoticeKey('job', 'job-succeeded', 'rocm-1'))?.ownerStatus)).toBe('已完成');
    expect(after.get(runtimeNoticeKey('job', 'job-closed-notice', 'rocm-1'))?.ownerStatus).toBe('running');
    expect(after.get(runtimeNoticeKey('job', 'job-closed-notice', 'rocm-1'))?.notice.state).toBe('failed');

    // Even when called directly for a terminal owner, terminal owner evidence is not overwritten;
    // for a non-terminal owner whose notice itself is closed (failed), ownerStatus still settles to interrupted
    // while keeping the notice object (state/message) unchanged.
    interruptRuntimeNoticesForOwner('job', 'job-succeeded');
    interruptRuntimeNoticesForOwner('job', 'job-closed-notice');
    const terminalAfter = useRuntimeNotices.getState().pending;
    expect(terminalAfter.get(runtimeNoticeKey('job', 'job-succeeded', 'rocm-1'))).toBe(before.get(runtimeNoticeKey('job', 'job-succeeded', 'rocm-1')));
    const closedEntry = terminalAfter.get(runtimeNoticeKey('job', 'job-closed-notice', 'rocm-1'));
    expect(closedEntry?.ownerStatus).toBe('interrupted');
    expect(closedEntry?.notice).toBe(before.get(runtimeNoticeKey('job', 'job-closed-notice', 'rocm-1'))?.notice);
    expect(runtimeNoticeStateLabel('failed', 'running')).toBe('任务失败');
  });

  it('does not reopen an acknowledged notice after 404 and still accepts a cross-tab acknowledgement', async () => {
    mockApi({
      'GET /api/jobs/job-ack': notFound,
      'GET /api/jobs/job-cross-tab': notFound,
    });
    const key = runtimeNoticeKey('job', 'job-ack', 'rocm-1');
    const active = notice();
    const done = vi.fn();
    trackJob(job('job-ack', { notices: [active] }), { label: '已确认的任务', onDone: done });
    expect(useRuntimeNotices.getState().pending.has(key)).toBe(true);
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(localStorage.getItem(runtimeNoticeAckStorageKey(key))).toBe('1');
    expect(useRuntimeNotices.getState().pending.has(key)).toBe(false);

    await advance(300);
    expect(useApp.getState().jobs['job-ack'].status).toBe('failed');
    expect(useRuntimeNotices.getState().pending.size).toBe(0);
    expect(done).toHaveBeenCalledTimes(1);

    // Neither the acknowledged nor a newly numbered snapshot for the vanished owner can recreate a popup.
    act(() => {
      ingestRuntimeNotices('job', 'job-ack', [active, notice({ id: 'rocm-late', message: '迟到的提醒' })], 'succeeded');
      ingestRuntimeNotices('job', 'job-ack', [{ ...active, revision: 200, sequence: 200 }], 'running');
    });
    expect(useRuntimeNotices.getState().pending.size).toBe(0);
    expect(localStorage.getItem(runtimeNoticeAckStorageKey(key))).toBe('1');

    // A different owner is unaffected by the first owner's local terminal marker.
    const crossKey = runtimeNoticeKey('job', 'job-cross-tab', 'rocm-1');
    trackJob(job('job-cross-tab', { notices: [notice({ message: '跨标签提醒。' })] }), { label: '跨标签任务' });
    expect(useRuntimeNotices.getState().pending.get(crossKey)?.ownerStatus).toBe('running');
    interruptRuntimeNoticesForOwner('job', 'job-cross-tab');
    expect(useRuntimeNotices.getState().pending.get(crossKey)?.ownerStatus).toBe('interrupted');

    // Acknowledgement in another tab removes the locally settled alert and prevents later resurrection.
    localStorage.setItem(runtimeNoticeAckStorageKey(crossKey), '1');
    window.dispatchEvent(new StorageEvent('storage', {
      key: runtimeNoticeAckStorageKey(crossKey),
      newValue: '1',
    }));
    expect(useRuntimeNotices.getState().pending.has(crossKey)).toBe(false);
    expect(useRuntimeNotices.getState().acked.has(crossKey)).toBe(true);
    ingestRuntimeNotices('job', 'job-cross-tab', [{ ...notice(), revision: 300, sequence: 300 }], 'running');
    expect(useRuntimeNotices.getState().pending.size).toBe(0);
  });
});
