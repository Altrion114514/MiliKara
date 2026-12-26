import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  ingestRuntimeNotices,
  interruptRuntimeNoticesForOwner,
  resetRuntimeNotices,
  runtimeNoticeBody,
  runtimeNoticeDescription,
  runtimeNoticeKey,
  runtimeNoticeOwnerSummary,
  runtimeNoticeStageFieldLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  runtimeNoticeTone,
  useRuntimeNotices,
} from './runtimeNotices';

beforeEach(() => {
  resetRuntimeNotices();
});

afterEach(() => {
  resetRuntimeNotices();
});

describe('runtimeNotices R9 audit fixes', () => {
  it('settles failed and cancelled notices to ownerStatus=interrupted on 404 without mutating notice state', () => {
    const failed = {
      id: 'n-failed',
      kind: 'rocm_cpu_fallback',
      state: 'failed' as const,
      stage: 'cpu_worker',
      message: 'CPU 回退失败',
      revision: 2,
    };
    const cancelled = {
      id: 'n-cancelled',
      kind: 'rocm_cpu_fallback',
      state: 'cancelled' as const,
      stage: 'cpu_worker',
      message: 'CPU 回退取消',
      revision: 3,
    };
    ingestRuntimeNotices('job', 'j-404-f', [failed], 'running');
    ingestRuntimeNotices('job', 'j-404-c', [cancelled], 'running');

    interruptRuntimeNoticesForOwner('job', 'j-404-f');
    interruptRuntimeNoticesForOwner('job', 'j-404-c');

    const map = useRuntimeNotices.getState().pending;
    const fEntry = map.get(runtimeNoticeKey('job', 'j-404-f', 'n-failed'));
    const cEntry = map.get(runtimeNoticeKey('job', 'j-404-c', 'n-cancelled'));
    expect(fEntry?.ownerStatus).toBe('interrupted');
    expect(fEntry?.notice.state).toBe('failed');
    expect(fEntry?.notice.message).toBe('CPU 回退失败');
    expect(cEntry?.ownerStatus).toBe('interrupted');
    expect(cEntry?.notice.state).toBe('cancelled');
    expect(cEntry?.notice.message).toBe('CPU 回退取消');

    // Late higher-revision snapshot for a locally interrupted owner must not restore running.
    ingestRuntimeNotices('job', 'j-404-f', [{ ...failed, revision: 9 }], 'succeeded');
    expect(useRuntimeNotices.getState().pending.get(runtimeNoticeKey('job', 'j-404-f', 'n-failed'))?.ownerStatus).toBe('interrupted');
  });

  it('replaces continuation wording on open notices when ownerStatus is succeeded while keeping resolved unchanged', () => {
    const active = {
      state: 'active' as const,
      message: 'ROCm GPU 加速失败，正在启动独立 CPU 回退进程；任务将自动继续，无需用户操作',
    };
    expect(runtimeNoticeTitle('active', 'succeeded')).toBe('任务已结束，CPU 回退不会继续');
    expect(runtimeNoticeStageFieldLabel('active', 'succeeded')).toBe('结束前最后阶段');
    for (const st of ['pending', 'active', 'fallback', 'running'] as const) {
      expect(runtimeNoticeStateLabel(st, 'succeeded')).toBe('结果未确认（任务已结束）');
      expect(runtimeNoticeOwnerSummary(st, 'succeeded')).toContain('「结果未确认（任务已结束）」');
      expect(runtimeNoticeDescription(st, 'succeeded')).toContain('「结果未确认（任务已结束）」');
    }
    const body = runtimeNoticeBody(active, 'succeeded');
    expect(body.historical).toBe(true);
    expect(body.text).not.toContain('任务将自动继续');

    expect(runtimeNoticeTitle('resolved', 'succeeded')).toBe('CPU 回退提醒已结束');
    expect(runtimeNoticeBody({ state: 'resolved', message: 'CPU 已完成后续推理。' }, 'succeeded')).toEqual({
      historical: false,
      text: 'CPU 已完成后续推理。',
    });
  });

  it('preserves terminal_reason and distinguishes unconfirmed closure from real step failure (R10 P3-5)', () => {
    ingestRuntimeNotices('job', 'j-unconf', [{
      id: 'n-unconf',
      kind: 'rocm_cpu_fallback',
      state: 'failed',
      stage: 'cpu_worker',
      terminal_reason: 'job_completed_unconfirmed',
      message: '作业已结束，但未收到该运行时步骤的完成确认',
      revision: 2,
    }], 'succeeded');
    const stored = useRuntimeNotices.getState().pending.get(runtimeNoticeKey('job', 'j-unconf', 'n-unconf'));
    expect(stored?.notice.terminal_reason).toBe('job_completed_unconfirmed');

    for (const reason of ['job_completed_unconfirmed', 'task_completed_unconfirmed']) {
      expect(runtimeNoticeStateLabel('failed', 'succeeded', reason)).toBe('回退结果未确认');
      expect(runtimeNoticeTitle('failed', 'succeeded', reason)).toBe('任务已结束，本次回退结果未确认');
      expect(runtimeNoticeTone('failed', 'succeeded', reason)).toBe('warn');
      expect(runtimeNoticeStageFieldLabel('failed', 'succeeded', reason)).toBe('结束前最后阶段');
      expect(runtimeNoticeOwnerSummary('failed', 'succeeded', reason)).toContain('「回退结果未确认」');
      expect(runtimeNoticeDescription('failed', 'succeeded', reason)).toContain('「回退结果未确认」');
    }

    // Continuation promises inside a wire message for unconfirmed closure are suppressed.
    const sanitized = runtimeNoticeBody({
      state: 'failed',
      terminal_reason: 'task_completed_unconfirmed',
      message: '任务将自动继续',
    }, 'succeeded');
    expect(sanitized.historical).toBe(true);
    expect(sanitized.text).not.toContain('任务将自动继续');
    expect(sanitized.text).toContain('不会自动继续');

    // Negative control: genuine cleanup/step failure stays danger and never softens to unconfirmed.
    expect(runtimeNoticeStateLabel('failed', 'succeeded', 'worker_cleanup_unconfirmed')).toBe('该步骤失败');
    expect(runtimeNoticeTitle('failed', 'succeeded', 'worker_cleanup_unconfirmed')).toBe('该步骤处理失败，CPU 未完成本次回退');
    expect(runtimeNoticeTone('failed', 'succeeded', 'worker_cleanup_unconfirmed')).toBe('danger');
    expect(runtimeNoticeStateLabel('failed', 'failed', 'worker_cleanup_unconfirmed')).toBe('任务失败');
    expect(runtimeNoticeTone('failed', 'failed', 'worker_cleanup_unconfirmed')).toBe('danger');
  });
});
