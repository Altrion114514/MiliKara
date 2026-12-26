import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  ingestRuntimeNotices,
  interruptRuntimeNoticesForOwner,
  resetRuntimeNotices,
  runtimeNoticeBody,
  runtimeNoticeDisplayState,
  runtimeNoticeKey,
  runtimeNoticeStageLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  useRuntimeNotices,
} from './runtimeNotices';

beforeEach(() => {
  resetRuntimeNotices();
});

afterEach(() => {
  resetRuntimeNotices();
});

describe('runtimeNotices round8 contract fixes', () => {
  it('maps separation outcome=fallback_succeeded to succeeded/ok', () => {
    const state = runtimeNoticeDisplayState('resolved', 'running', {
      outcome: 'fallback_succeeded',
      result_validated: true,
    });
    expect(state).toBe('succeeded');
    expect(runtimeNoticeStateLabel(state, 'running')).toBe('CPU 处理已完成');
  });

  it('prevents continuation wording contradiction for open notices when owner failed/cancelled', () => {
    for (const ownerStatus of ['failed', 'cancelled'] as const) {
      const title = runtimeNoticeTitle('active', ownerStatus);
      expect(title).not.toContain('继续处理');
      const body = runtimeNoticeBody({ state: 'active', message: '任务会自动继续，无需用户操作' }, ownerStatus);
      expect(body.historical).toBe(true);
      expect(body.text).not.toContain('任务会自动继续');
    }
  });

  it('settles completed-stage succeeded notices to ownerStatus=interrupted on 404', () => {
    ingestRuntimeNotices('job', 'job-stage2-404', [{
      id: 'n1',
      kind: 'rocm_cpu_fallback',
      stage: 'cpu_completed',
      reason: 'rocm_hip_runtime_failure',
      message: 'ROCm 失败，已完成本段识别',
      state: 'resolved',
      meta: { outcome: 'fallback_succeeded' },
      created_at: 1,
      updated_at: 2,
    }], 'running');
    const key = runtimeNoticeKey('job', 'job-stage2-404', 'n1');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('running');
    interruptRuntimeNoticesForOwner('job', 'job-stage2-404');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('interrupted');
  });

  it('maps all 10 previously unmapped backend stages', () => {
    const stages = [
      'gpu_availability',
      'gpu_device_select',
      'gpu_model_load',
      'cpu_worker',
      'cpu_validating',
      'cpu_verifying',
      'cpu_cleanup_failed',
      'cpu_cancelled',
      'cpu_setup',
      'cpu_job_failed',
    ];
    for (const stage of stages) {
      expect(runtimeNoticeStageLabel(stage)).not.toBe('当前处理阶段');
    }
  });
});
