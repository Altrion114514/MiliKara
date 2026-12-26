import { createElement } from 'react';
import { act, fireEvent, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { RuntimeNoticeHost } from '@/components/shell/RuntimeNoticeHost';
import {
  ingestRuntimeNotices,
  interruptRuntimeNoticesForOwner,
  resetRuntimeNotices,
  runtimeNoticeBody,
  runtimeNoticeDescription,
  runtimeNoticeKey,
  runtimeNoticeShowsInterruptedUnknown,
  runtimeNoticeStageFieldLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  runtimeNoticeTone,
  useRuntimeNotices,
  type PendingRuntimeNotice,
} from '@/lib/runtimeNotices';
import type { Job, RuntimeNotice, RuntimeNoticeState } from '@/lib/types';
import { trackJob, useApp } from '@/store/app';
import { mockApi, renderUI, seedStore } from '@/test/helpers';

// Exact active wire message emitted by kara_align/reading/asr_cpu_worker.py
// while the independent CPU process is inferencing.  It promises automatic
// continuation and no user action, which is false once the job owner has 404ed.
const ASR_ACTIVE_MESSAGE =
  'ROCm GPU 语音识别失败，正在独立 CPU 进程中使用真实模型完整重新识别；任务将自动继续，无需用户操作';

function notice(overrides: Partial<RuntimeNotice> = {}): RuntimeNotice {
  return {
    id: 'rocm-asr-1',
    kind: 'rocm_cpu_fallback',
    stage: 'cpu_inferencing',
    reason: 'rocm_infer_failed',
    message: ASR_ACTIVE_MESSAGE,
    state: 'active',
    meta: {},
    created_at: 1798167600000,
    updated_at: 1798167600000,
    ...overrides,
  };
}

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

const IN_PROGRESS_STATES: readonly RuntimeNoticeState[] = ['pending', 'active', 'fallback', 'running'];
const EXPLICIT_TERMINAL_STATES: readonly RuntimeNoticeState[] = ['succeeded', 'failed', 'cancelled', 'dismissed', 'superseded'];
const OWNER_STATUSES: readonly unknown[] = [
  undefined, 'preparing', 'queued', 'running', 'waiting', 'succeeded', 'failed', 'cancelled',
];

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

describe('runtime notice body under interrupted owners', () => {
  it('replaces the ASR continuation promise only for interrupted unknown presentation', () => {
    for (const state of [...IN_PROGRESS_STATES, 'resolved'] as const) {
      const entry = notice({ state });
      expect(runtimeNoticeShowsInterruptedUnknown(state, 'interrupted')).toBe(true);
      const body = runtimeNoticeBody(entry, 'interrupted');
      expect(body.historical).toBe(true);
      expect(body.text).toContain('中断前最后状态/进度');
      expect(body.text).not.toContain('自动继续');
      expect(body.text).not.toContain('无需用户操作');
      expect(body.text).not.toContain(ASR_ACTIVE_MESSAGE);
      expect(entry.message).toBe(ASR_ACTIVE_MESSAGE);

      expect(runtimeNoticeTitle(state, 'interrupted')).toBe('任务已中断，CPU 回退结果未确认');
      expect(runtimeNoticeStateLabel(state, 'interrupted')).toBe('结果未知（任务已中断）');
      expect(runtimeNoticeTone(state, 'interrupted')).toBe('danger');
      expect(runtimeNoticeStageFieldLabel(state, 'interrupted')).toBe('中断前最后阶段');
      const description = runtimeNoticeDescription(state, 'interrupted');
      expect(description).toContain('不会自动继续');
      expect(description).toContain('中断前最后状态/进度');
      expect(description).toContain('「结果未知（任务已中断）」');
    }

    // Explicit attempt outcomes stay authoritative even when their owner was
    // later marked interrupted: their own wire copy is not hidden or rewritten.
    const terminalCopy: Array<[RuntimeNoticeState, string, string]> = [
      ['succeeded', '已切换到 CPU 并完成当前处理', 'CPU 处理已完成'],
      ['failed', '任务处理失败，CPU 未完成当前处理', '任务失败'],
      ['cancelled', '任务已取消，CPU 未完成当前处理', '任务已取消'],
      ['dismissed', 'CPU 回退提醒已撤回', '后端已撤回提醒'],
      ['superseded', 'CPU 回退提醒已更新', '已由后续提醒替代'],
    ];
    for (const [state, title, stateLabel] of terminalCopy) {
      const entry = notice({ state });
      expect(runtimeNoticeShowsInterruptedUnknown(state, 'interrupted')).toBe(false);
      expect(runtimeNoticeBody(entry, 'interrupted')).toEqual({ historical: false, text: ASR_ACTIVE_MESSAGE });
      expect(runtimeNoticeTitle(state, 'interrupted')).toBe(title);
      expect(runtimeNoticeStateLabel(state, 'interrupted')).toBe(stateLabel);
      expect(runtimeNoticeStageFieldLabel(state, 'interrupted')).toBe('当前处理阶段');
      const description = runtimeNoticeDescription(state, 'interrupted');
      expect(description).not.toContain('中断前最后状态/进度');
      expect(description).toContain(`「${stateLabel}」`);
    }

    // Non-interrupted owners keep ordinary wire copy untouched except
    // failed/cancelled owners with open/resolved attempts, which must never
    // promise automatic continuation.
    for (const state of [...IN_PROGRESS_STATES, ...EXPLICIT_TERMINAL_STATES, 'resolved'] as const) {
      for (const ownerStatus of OWNER_STATUSES) {
        const entry = notice({ state });
        expect(runtimeNoticeShowsInterruptedUnknown(state, ownerStatus)).toBe(false);
        const isClosedOpen = (
          (ownerStatus === 'failed' || ownerStatus === 'cancelled')
          && (state === 'pending' || state === 'active' || state === 'fallback' || state === 'running' || state === 'resolved')
        ) || (
          ownerStatus === 'succeeded'
          && (state === 'pending' || state === 'active' || state === 'fallback' || state === 'running')
        );
        if (isClosedOpen) {
          expect(runtimeNoticeBody(entry, ownerStatus).historical).toBe(true);
          expect(runtimeNoticeBody(entry, ownerStatus).text).not.toContain('任务将自动继续');
          expect(runtimeNoticeStageFieldLabel(state, ownerStatus)).toBe('结束前最后阶段');
        } else {
          expect(runtimeNoticeBody(entry, ownerStatus)).toEqual({ historical: false, text: ASR_ACTIVE_MESSAGE });
          expect(runtimeNoticeStageFieldLabel(state, ownerStatus)).toBe('当前处理阶段');
        }
      }
    }
    expect(runtimeNoticeBody(notice({ message: '' }), 'interrupted')).toMatchObject({ historical: true });
    expect(runtimeNoticeBody(notice({ message: '' }), 'running')).toEqual({
      historical: false,
      text: '后端未提供更详细的说明。',
    });
  });

  it('never shows the real ASR active promise in the alert after the owning job GET returns 404', async () => {
    let gets = 0;
    mockApi({
      'GET /api/jobs/job-asr-404': () => {
        gets += 1;
        return notFound();
      },
    });
    renderUI(createElement(RuntimeNoticeHost));
    const active = notice();
    const key = runtimeNoticeKey('job', 'job-asr-404', active.id);
    act(() => {
      trackJob(job('job-asr-404', { notices: [active] }), { label: '听音识别' });
    });

    const beforeEntry = useRuntimeNotices.getState().pending.get(key)!;
    expect(beforeEntry.ownerStatus).toBe('running');
    expect(entries().map((entry) => entry.key)).toEqual([key]);
    // While the owner is genuinely running, the wire message is truthful and shown.
    const dialog = screen.getByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(dialog).toHaveAccessibleDescription(runtimeNoticeDescription('active', 'running'));
    expect(within(dialog).getByText(ASR_ACTIVE_MESSAGE)).toBeInTheDocument();
    expect(dialog.textContent).toContain('任务将自动继续，无需用户操作');
    expect(within(dialog).getByText('当前处理阶段')).toBeInTheDocument();

    await advance(300);
    expect(gets).toBe(1);
    const failedJob = useApp.getState().jobs['job-asr-404'];
    expect(failedJob.status).toBe('failed');
    expect(failedJob.error).toContain('本地服务已重启');

    // The queue gained no notice and the same immutable notice object stays intact.
    expect(entries().map((entry) => entry.key)).toEqual([key]);
    const settled = useRuntimeNotices.getState().pending.get(key)!;
    expect(settled).not.toBe(beforeEntry);
    expect(settled.notice).toBe(beforeEntry.notice);
    expect(settled.notice.state).toBe('active');
    expect(settled.notice.message).toBe(ASR_ACTIVE_MESSAGE);
    expect(JSON.parse(JSON.stringify(settled)).notice.message).toBe(ASR_ACTIVE_MESSAGE);
    expect(settled.ownerStatus).toBe('interrupted');

    // Same dialog updated in place, with interrupted title/description/body aligned.
    expect(dialog).toBeInTheDocument();
    expect(dialog).toHaveAccessibleName('任务已中断，CPU 回退结果未确认');
    const interruptedDescription = runtimeNoticeDescription('active', 'interrupted');
    expect(dialog).toHaveAccessibleDescription(interruptedDescription);
    expect(interruptedDescription).toContain('不会自动继续');
    expect(interruptedDescription).toContain('中断前最后状态/进度');

    expect(within(dialog).getByText('结果未知（任务已中断）')).toBeInTheDocument();
    const historyBody = within(dialog).getByText(/^后端中断前的最后一次上报仅代表中断前最后状态\/进度/);
    expect(historyBody.textContent).toContain('不代表任务仍在运行或已经完成');
    expect(historyBody.textContent).not.toContain('自动继续');
    expect(historyBody.textContent).not.toContain('无需用户操作');
    expect(within(dialog).getByText('已中断')).toBeInTheDocument();
    expect(within(dialog).getByText('中断前最后阶段')).toBeInTheDocument();
    expect(within(dialog).getByText('CPU 回退推理')).toBeInTheDocument();
    expect(within(dialog).queryByText('当前处理阶段')).toBeNull();
    expect(within(dialog).getAllByText(/不会自动继续，未确认成功/)).toHaveLength(2);
    expect(within(dialog).queryByText(ASR_ACTIVE_MESSAGE)).toBeNull();
    expect(within(dialog).queryByText('运行中')).toBeNull();
    expect(within(dialog).queryByText('回退进行中')).toBeNull();

    // Visible copy carries no continuation promise, only the historical label
    // and the explicit negation that the interrupted task will not continue.
    expect(dialog.textContent).not.toContain(ASR_ACTIVE_MESSAGE);
    expect(dialog.textContent).not.toContain('任务将自动继续');
    expect(dialog.textContent).not.toContain('任务会自动继续');
    expect(dialog.textContent).not.toContain('无需用户操作');
    expect(dialog.textContent).not.toContain('完整重新识别');
    expect(dialog.textContent).toContain('不会自动继续');

    // Nothing was fabricated as a terminal notice outcome or a new notification.
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
    expect(settled.notice.state).toBe('active');
    expect(useRuntimeNotices.getState().locallyInterruptedOwners.has('job:job-asr-404')).toBe(true);
  });

  it('does not mask other owners, normal running copy, or explicit terminal notices in the queue', () => {
    renderUI(createElement(RuntimeNoticeHost));
    const asr = notice();
    const failedCopy = '独立 CPU 进程推理也失败，本次回退未完成当前处理。';
    act(() => {
      ingestRuntimeNotices('job', 'job-gone', [structuredClone(asr)], 'running');
      ingestRuntimeNotices('job', 'job-live', [structuredClone(asr)], 'running');
      ingestRuntimeNotices('job', 'job-failed', [
        notice({ id: 'rocm-failed', state: 'failed', stage: 'cpu_failed', message: failedCopy }),
      ], 'interrupted');
      interruptRuntimeNoticesForOwner('job', 'job-gone');
    });

    const interrupted = screen.getByRole('alertdialog', { name: '任务已中断，CPU 回退结果未确认' });
    expect(within(interrupted).queryByText(ASR_ACTIVE_MESSAGE)).toBeNull();
    expect(interrupted.textContent).not.toContain('无需用户操作');

    // Next queued owner is still genuinely running: its wire copy stays visible.
    fireEvent.click(within(interrupted).getByRole('button', { name: '知道了' }));
    const live = screen.getByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(live).getByText(ASR_ACTIVE_MESSAGE)).toBeInTheDocument();
    expect(within(live).getByText('当前处理阶段')).toBeInTheDocument();
    expect(live).toHaveAccessibleDescription(runtimeNoticeDescription('active', 'running'));
    expect(live.textContent).toContain('任务将自动继续，无需用户操作');

    // An explicit failed attempt under an interrupted owner is already terminal:
    // no historical masking is applied and its own wire message remains.
    fireEvent.click(within(live).getByRole('button', { name: '知道了' }));
    const failed = screen.getByRole('alertdialog', { name: '任务处理失败，CPU 未完成当前处理' });
    expect(within(failed).getByText(failedCopy)).toBeInTheDocument();
    expect(within(failed).getByText('任务失败')).toBeInTheDocument();
    expect(within(failed).getByText('当前处理阶段')).toBeInTheDocument();
    expect(within(failed).queryByText(/中断前最后状态\/进度/)).toBeNull();
    expect(failed).toHaveAccessibleDescription(runtimeNoticeDescription('failed', 'interrupted'));
  });
});
