import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  acknowledgeRuntimeNotice,
  ingestRuntimeNotices,
  normalizeRuntimeNoticeState,
  observeRuntimeNoticesSnapshot,
  resetRuntimeNotices,
  runtimeNoticeAckStorageKey,
  runtimeNoticeDescription,
  runtimeNoticeDisplayState,
  runtimeNoticeKey,
  runtimeNoticeOperationLabel,
  runtimeNoticeOwnerStatusLabel,
  runtimeNoticeOwnerStatusTone,
  runtimeNoticeOwnerSummary,
  runtimeNoticeSafetyContext,
  runtimeNoticeStageLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  runtimeNoticeTone,
  safeRuntimeNoticeLabel,
  useRuntimeNotices,
} from './runtimeNotices';
import type { RuntimeNotice, RuntimeNoticeState } from './types';

function notice(overrides: Partial<RuntimeNotice> = {}): RuntimeNotice {
  return {
    id: 'rocm-1',
    kind: 'rocm_cpu_fallback',
    stage: 'gpu_load',
    reason: 'rocm_load_failed',
    message: 'ROCm 模型加载失败，已改用 CPU 继续处理。',
    state: 'active',
    meta: {},
    created_at: '2026-12-25T03:00:00.000Z',
    updated_at: '2026-12-25T03:00:00.000Z',
    ...overrides,
  };
}

const pending = () => [...useRuntimeNotices.getState().pending.values()];

beforeEach(() => {
  resetRuntimeNotices();
  localStorage.clear();
});

afterEach(() => {
  resetRuntimeNotices();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('runtime notice inbox', () => {
  it('coalesces repeated polls, merges updates in place, and never requeues a dismissed id', () => {
    const first = notice({ meta: { attempt: 1, nested: { phase: 'load' }, tag: 'keep' } });
    const second = notice({ id: 'rocm-2', message: '第二条提醒' });
    ingestRuntimeNotices('task', 'task-1', [first, second]);

    const key1 = runtimeNoticeKey('task', 'task-1', 'rocm-1');
    const key2 = runtimeNoticeKey('task', 'task-1', 'rocm-2');
    const mapAfterFirstPoll = useRuntimeNotices.getState().pending;
    const firstEntry = mapAfterFirstPoll.get(key1)!;
    const secondEntry = mapAfterFirstPoll.get(key2)!;
    expect([...mapAfterFirstPoll.keys()]).toEqual([key1, key2]);

    // A fresh JSON object with the same content must be a true no-op.
    ingestRuntimeNotices('task', 'task-1', [structuredClone(first), structuredClone(second)]);
    expect(useRuntimeNotices.getState().pending).toBe(mapAfterFirstPoll);
    expect(useRuntimeNotices.getState().pending.get(key1)).toBe(firstEntry);

    const updated = notice({
      state: 'running',
      stage: 'gpu_forward',
      message: 'CPU 正在继续执行推理。',
      meta: { attempt: 2, nested: { phase: 'infer' } },
      updated_at: '2026-12-25T03:00:01.000Z',
    });
    ingestRuntimeNotices('task', 'task-1', [updated]);
    const afterUpdate = pending();
    expect(afterUpdate).toHaveLength(2);
    expect(afterUpdate[0].key).toBe(key1);
    expect(afterUpdate[0].notice).toMatchObject({
      state: 'running',
      stage: 'gpu_forward',
      message: 'CPU 正在继续执行推理。',
      created_at: first.created_at,
      updated_at: updated.updated_at,
      meta: { attempt: 2, nested: { phase: 'infer' }, tag: 'keep' },
    });
    expect(afterUpdate[1]).toBe(secondEntry);

    expect(acknowledgeRuntimeNotice(key1)).toBe(true);
    expect(acknowledgeRuntimeNotice(key1)).toBe(false);
    expect(localStorage.getItem(runtimeNoticeAckStorageKey(key1))).toBe('1');
    const afterAck = useRuntimeNotices.getState().pending;
    expect([...afterAck.keys()]).toEqual([key2]);

    // Old in-flight snapshots cannot bring the dismissed reminder back.
    ingestRuntimeNotices('task', 'task-1', [structuredClone(first), structuredClone(second)]);
    ingestRuntimeNotices('task', 'task-1', [updated, second]);
    expect(useRuntimeNotices.getState().pending).toBe(afterAck);
    expect(pending().map((x) => x.notice.id)).toEqual(['rocm-2']);

    // Only a genuinely new backend id opens a reminder again.
    ingestRuntimeNotices('task', 'task-1', [notice({ id: 'rocm-3', message: '新的回退事件' })]);
    expect(pending().map((x) => x.notice.id)).toEqual(['rocm-2', 'rocm-3']);
  });

  it('isolates the same notice id by owner kind and task/job id', () => {
    const shared = notice({ message: '身份 A' });
    ingestRuntimeNotices('job', 'job-1', [shared]);
    ingestRuntimeNotices('task', 'task-1', [notice({ message: '身份 B' })]);
    ingestRuntimeNotices('task', 'task-2', [notice({ message: '身份 C' })]);
    expect(pending().map((x) => [x.key, x.notice.message])).toEqual([
      [runtimeNoticeKey('job', 'job-1', 'rocm-1'), '身份 A'],
      [runtimeNoticeKey('task', 'task-1', 'rocm-1'), '身份 B'],
      [runtimeNoticeKey('task', 'task-2', 'rocm-1'), '身份 C'],
    ]);

    const taskOne = runtimeNoticeKey('task', 'task-1', 'rocm-1');
    acknowledgeRuntimeNotice(taskOne);
    expect(pending().map((x) => x.ownerKind)).toEqual(['job', 'task']);
    expect(pending().map((x) => x.ownerId)).toEqual(['job-1', 'task-2']);

    // A reload loses memory but not the local acknowledgement; other owners remain.
    resetRuntimeNotices();
    ingestRuntimeNotices('job', 'job-1', [shared]);
    ingestRuntimeNotices('task', 'task-1', [notice({ message: '身份 B' })]);
    ingestRuntimeNotices('task', 'task-2', [notice({ message: '身份 C' })]);
    expect(pending().map((x) => x.key)).not.toContain(taskOne);
    expect(pending().map((x) => x.key)).toEqual([
      runtimeNoticeKey('job', 'job-1', 'rocm-1'),
      runtimeNoticeKey('task', 'task-2', 'rocm-1'),
    ]);
  });

  it('keeps local acknowledgement working when storage is unavailable', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('storage disabled');
    });
    ingestRuntimeNotices('task', 'task-1', [notice()]);
    const key = runtimeNoticeKey('task', 'task-1', 'rocm-1');
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(pending()).toEqual([]);
    ingestRuntimeNotices('task', 'task-1', [notice()]);
    expect(pending()).toEqual([]);
  });

  it('accepts acknowledgements persisted before a reload and from another tab', () => {
    const key1 = runtimeNoticeKey('task', 'task-1', 'rocm-1');
    localStorage.setItem(runtimeNoticeAckStorageKey(key1), '1');
    ingestRuntimeNotices('task', 'task-1', [notice()]);
    expect(pending()).toEqual([]);

    localStorage.clear();
    ingestRuntimeNotices('task', 'task-1', [notice(), notice({ id: 'rocm-2' })]);
    const otherTabKey = runtimeNoticeKey('task', 'task-1', 'rocm-2');
    window.dispatchEvent(new StorageEvent('storage', {
      key: runtimeNoticeAckStorageKey(otherTabKey),
      newValue: '1',
    }));
    expect(pending().map((x) => x.key)).toEqual([key1]);
  });

  it('ignores unrelated/malformed notices, accepts generic states, and maps unknown states to active', () => {
    ingestRuntimeNotices('task', 'task-1', [
      null,
      'not an object',
      { id: 'foreign', kind: 'other_event', state: 'failed', message: '不要弹' },
      notice({ id: ' ' }),
      notice({ id: 'unknown-state', state: 'state_from_future' as unknown as RuntimeNoticeState, stage: 'future_stage' }),
      notice({ id: 'resolved-state', state: 'resolved', stage: 'model_load', kind: 'rocm_fallback' }),
      notice({ id: 'pending-state', state: 'pending' }),
      notice({ id: 'dismissed-state', state: 'dismissed' }),
      notice({ id: 'superseded-state', state: 'superseded' }),
    ]);
    expect(pending().map((x) => [x.notice.id, x.notice.state, x.notice.kind])).toEqual([
      ['unknown-state', 'active', 'rocm_cpu_fallback'],
      ['resolved-state', 'resolved', 'rocm_fallback'],
      ['pending-state', 'pending', 'rocm_cpu_fallback'],
      ['dismissed-state', 'dismissed', 'rocm_cpu_fallback'],
      ['superseded-state', 'superseded', 'rocm_cpu_fallback'],
    ]);
    expect(pending()[0].notice.stage).toBe('future_stage');
    expect(normalizeRuntimeNoticeState('SOMETHING_NEW')).toBe('active');
    expect(normalizeRuntimeNoticeState('FAILED')).toBe('failed');
    expect(normalizeRuntimeNoticeState('CANCELED')).toBe('cancelled');
    expect(normalizeRuntimeNoticeState('pending')).toBe('pending');
    expect(runtimeNoticeTitle(pending()[0].notice.state)).toBe('已切换到 CPU 继续处理');
    expect(runtimeNoticeStageLabel(pending()[0].notice.stage)).toBe('当前处理阶段');
  });

  it('keeps the notice itself authoritative while tracking owning status separately', () => {
    const entryFor = (kind: 'job' | 'task', id: string, noticeId = 'rocm-1') => (
      useRuntimeNotices.getState().pending.get(runtimeNoticeKey(kind, id, noticeId))
    );
    const wire = notice({ id: 'rocm-1', state: 'active', message: 'CPU 正在重试推理。' });

    // The task can finish while the fallback notice is still only active.
    ingestRuntimeNotices('task', 'task-live', [wire], 'running');
    expect(entryFor('task', 'task-live')).toMatchObject({
      notice: { state: 'active' },
      ownerStatus: 'running',
    });
    ingestRuntimeNotices('task', 'task-live', [structuredClone(wire)], 'succeeded');
    expect(entryFor('task', 'task-live')).toMatchObject({
      notice: { state: 'active', message: 'CPU 正在重试推理。' },
      ownerStatus: 'succeeded',
    });
    expect(runtimeNoticeTitle(entryFor('task', 'task-live')!.notice.state)).toBe('已切换到 CPU 继续处理');
    expect(runtimeNoticeOwnerSummary(
      entryFor('task', 'task-live')!.notice.state,
      entryFor('task', 'task-live')!.ownerStatus,
    )).toContain('本条回退提醒仍为「结果未确认（任务已结束）」');

    // A stale owner poll cannot downgrade the separately merged overall status.
    ingestRuntimeNotices('task', 'task-live', [structuredClone(wire)], 'running');
    expect(entryFor('task', 'task-live')?.ownerStatus).toBe('succeeded');
    expect(entryFor('task', 'task-live')?.notice.state).toBe('active');

    // Pending is never promoted to success just because the task has finished.
    const pendingWire = notice({ id: 'rocm-1', state: 'pending', message: '尚未确认切换。' });
    ingestRuntimeNotices('task', 'task-pending', [pendingWire], 'running');
    ingestRuntimeNotices('task', 'task-pending', [structuredClone(pendingWire)], 'succeeded');
    expect(entryFor('task', 'task-pending')).toMatchObject({
      notice: { state: 'pending' },
      ownerStatus: 'succeeded',
    });
    expect(runtimeNoticeTitle(entryFor('task', 'task-pending')!.notice.state)).toBe('AMD 显卡运行提醒：正在检查运行状态');
    expect(runtimeNoticeStateLabel(entryFor('task', 'task-pending')!.notice.state)).toBe('等待确认（尚未切换）');

    // A real notice-level failure remains failed even when its owner succeeded.
    ingestRuntimeNotices('task', 'task-live', [
      { ...wire, state: 'failed', message: 'CPU 推理最终失败。' },
    ], 'succeeded');
    expect(entryFor('task', 'task-live')).toMatchObject({
      notice: { state: 'failed', message: 'CPU 推理最终失败。' },
      ownerStatus: 'succeeded',
    });
    expect(runtimeNoticeTitle(entryFor('task', 'task-live')!.notice.state)).toBe('任务处理失败，CPU 未完成当前处理');
    expect(runtimeNoticeOwnerStatusLabel(entryFor('task', 'task-live')?.ownerStatus)).toBe('已完成');

    // An old successful-looking active snapshot cannot replace that failure.
    ingestRuntimeNotices('task', 'task-live', [structuredClone(wire)], 'succeeded');
    expect(entryFor('task', 'task-live')?.notice.state).toBe('failed');

    // Conversely, notice-level success does not hide an overall owner failure.
    ingestRuntimeNotices('job', 'job-owner-failed', [{ ...wire, state: 'succeeded' }], 'failed');
    expect(entryFor('job', 'job-owner-failed')).toMatchObject({
      notice: { state: 'succeeded' },
      ownerStatus: 'failed',
    });
    expect(runtimeNoticeTitle(entryFor('job', 'job-owner-failed')!.notice.state)).toBe('已切换到 CPU 并完成当前处理');
    expect(runtimeNoticeDescription(
      entryFor('job', 'job-owner-failed')!.notice.state,
      entryFor('job', 'job-owner-failed')!.ownerStatus,
    )).toContain('所属任务整体失败，不会自动继续');

    // Cancellation and resolved outcomes also remain honest and deduplicated.
    ingestRuntimeNotices('job', 'job-cancel', [wire], 'cancelled');
    ingestRuntimeNotices('job', 'job-cancel', [{ ...wire, state: 'cancelled' }], 'cancelled');
    expect(entryFor('job', 'job-cancel')).toMatchObject({
      notice: { state: 'cancelled' },
      ownerStatus: 'cancelled',
    });
    ingestRuntimeNotices('job', 'job-resolved', [
      { ...wire, state: 'resolved', meta: { outcome: 'failed' }, updated_at: 100 },
    ], 'running');
    expect(entryFor('job', 'job-resolved')?.notice.state).toBe('failed');
    ingestRuntimeNotices('job', 'job-resolved', [
      {
        ...wire,
        state: 'resolved',
        meta: { outcome: 'succeeded', detail: 'cpu_done' },
        updated_at: 200,
      },
    ], 'running');
    expect(entryFor('job', 'job-resolved')?.notice).toMatchObject({
      state: 'succeeded',
      meta: { outcome: 'succeeded', detail: 'cpu_done' },
    });
    expect(entryFor('job', 'job-resolved')?.ownerStatus).toBe('running');
    expect(pending()).toHaveLength(5);
  });

  it('reads legacy aliases without losing cumulative metadata', () => {
    const legacy = {
      id: 'legacy-1',
      kind: 'rocm_cpu_fallback',
      stage_key: 'align',
      reason: 'gpu_load_failed',
      error_summary: '旧后端安全说明',
      occurrence_count: 1,
    };
    ingestRuntimeNotices('job', 'job-legacy', [legacy]);
    expect(pending()[0].notice).toMatchObject({
      stage: 'align',
      message: '旧后端安全说明',
      state: 'active',
      meta: { occurrence_count: 1 },
    });
    ingestRuntimeNotices('job', 'job-legacy', [{ ...legacy, occurrence_count: 2 }]);
    expect(pending()).toHaveLength(1);
    expect(pending()[0].notice.meta).toEqual({ occurrence_count: 2 });
    expect(pending()[0].notice.message).toBe('旧后端安全说明');
  });

  it('recognizes only the controlled fallback_succeeded outcome on resolved notices', () => {
    expect(runtimeNoticeDisplayState('resolved', 'running', { outcome: 'fallback_succeeded' })).toBe('succeeded');
    expect(runtimeNoticeDisplayState('resolved', undefined, {
      outcome: ' FALLBACK_SUCCEEDED ',
    })).toBe('succeeded');
    // Unknown or merely similar outcome strings remain neutral.
    expect(runtimeNoticeDisplayState('resolved', 'running', { outcome: 'fallback_succeeded?' })).toBe('resolved');
    expect(runtimeNoticeDisplayState('resolved', 'running', { outcome: 'fallback_succeeded_later' })).toBe('resolved');
    expect(runtimeNoticeDisplayState('resolved', 'running', { outcome: 'fallback_unknown' })).toBe('resolved');
    // Failures arrive through state=failed; a successful meta token must not hide it.
    expect(runtimeNoticeDisplayState('failed', 'running', { outcome: 'fallback_succeeded' })).toBe('failed');
  });

  it('keeps multiple fallback IDs independent for one owner across stale snapshots and dismissals', () => {
    const oldStart = notice({
      id: 'fallback-1',
      message: '第一次回退到 CPU',
      created_at: 100,
      updated_at: 100,
    });
    const newStart = notice({
      id: 'fallback-2',
      message: '第二次回退到 CPU',
      state: 'pending',
      stage: 'gpu_forward',
      created_at: 200,
      updated_at: 200,
    });
    const oldKey = runtimeNoticeKey('task', 'task-repeat', 'fallback-1');
    const newKey = runtimeNoticeKey('task', 'task-repeat', 'fallback-2');

    ingestRuntimeNotices('task', 'task-repeat', [oldStart], 'running');
    ingestRuntimeNotices('task', 'task-repeat', [newStart], 'running');
    expect(pending().map((entry) => [entry.key, entry.notice.state])).toEqual([
      [oldKey, 'active'],
      [newKey, 'pending'],
    ]);

    // A late snapshot for the old event neither changes nor removes the new one.
    const newEntry = useRuntimeNotices.getState().pending.get(newKey);
    ingestRuntimeNotices('task', 'task-repeat', [structuredClone(oldStart)], 'running');
    expect(pending().map((entry) => entry.key)).toEqual([oldKey, newKey]);
    expect(useRuntimeNotices.getState().pending.get(newKey)).toBe(newEntry);

    // Dismissing only the old ID must not swallow the new fallback ID.
    expect(acknowledgeRuntimeNotice(oldKey)).toBe(true);
    expect(pending().map((entry) => entry.key)).toEqual([newKey]);
    ingestRuntimeNotices('task', 'task-repeat', [structuredClone(oldStart), newStart], 'running');
    expect(pending().map((entry) => entry.key)).toEqual([newKey]);
    expect(pending()[0].notice.state).toBe('pending');

    // The new ID completes with the backend's controlled resolved outcome.
    const newDone = {
      ...newStart,
      state: 'resolved',
      message: '第二次回退已完成',
      meta: { outcome: 'fallback_succeeded', completed_units: 2 },
      updated_at: 300,
    };
    ingestRuntimeNotices('task', 'task-repeat', [structuredClone(oldStart), newDone], 'running');
    expect(pending().map((entry) => entry.key)).toEqual([newKey]);
    expect(pending()[0].notice).toMatchObject({
      id: 'fallback-2',
      state: 'succeeded',
      message: '第二次回退已完成',
    });

    // A delayed older snapshot for the new ID cannot downgrade completion or
    // restore the acknowledged old ID.
    const completedEntry = useRuntimeNotices.getState().pending.get(newKey);
    ingestRuntimeNotices('task', 'task-repeat', [structuredClone(oldStart), structuredClone(newStart)], 'running');
    expect(pending().map((entry) => entry.key)).toEqual([newKey]);
    expect(useRuntimeNotices.getState().pending.get(newKey)).toBe(completedEntry);
    expect(useRuntimeNotices.getState().pending.get(newKey)?.notice.state).toBe('succeeded');

    // Acknowledging the second ID also only suppresses that exact key.
    expect(acknowledgeRuntimeNotice(newKey)).toBe(true);
    const thirdStart = notice({
      id: 'fallback-3',
      message: '第三次回退到 CPU',
      state: 'pending',
      created_at: 400,
      updated_at: 400,
    });
    ingestRuntimeNotices('task', 'task-repeat', [structuredClone(oldStart), newDone, thirdStart], 'running');
    expect(pending().map((entry) => entry.key)).toEqual([
      runtimeNoticeKey('task', 'task-repeat', 'fallback-3'),
    ]);
    expect(pending()[0].notice.message).toBe('第三次回退到 CPU');
  });

  it('enforces explicit revision/sequence ordering monotonically and rejects mixed or equal-version rewrites', () => {
    const ordered = {
      ...notice({ id: 'ordered', state: 'active', message: 'v1', updated_at: 100 }),
      revision: 1,
      sequence: 10,
    };
    const key = runtimeNoticeKey('task', 'task-ordered', 'ordered');
    ingestRuntimeNotices('task', 'task-ordered', [ordered], 'running');
    const first = useRuntimeNotices.getState().pending.get(key);
    expect(first?.order).toEqual({ revision: 1, sequence: 10 });

    // One counter regressing while the other advances is mixed evidence.
    ingestRuntimeNotices('task', 'task-ordered', [
      { ...ordered, revision: 2, sequence: 9, state: 'failed', message: 'mixed' },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(first);

    // Equal versions may refresh safe owner metadata, never replace content.
    ingestRuntimeNotices('task', 'task-ordered', [{ ...ordered, message: 'equal-version rewrite' }], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(first);

    const newer = {
      ...ordered,
      revision: 2,
      sequence: 11,
      state: 'resolved',
      meta: { outcome: 'fallback_succeeded' },
      message: 'v2',
      updated_at: 50,
    };
    ingestRuntimeNotices('task', 'task-ordered', [newer], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toMatchObject({
      notice: { state: 'succeeded', message: 'v2' },
      order: { revision: 2, sequence: 11 },
    });
    expect(pending()[0].order).toEqual({ revision: 2, sequence: 11 });

    // Neither an old version nor the other direction of mixed counters wins.
    ingestRuntimeNotices('task', 'task-ordered', [ordered], 'running');
    ingestRuntimeNotices('task', 'task-ordered', [
      { ...newer, revision: 1, sequence: 12, message: 'mixed-2' },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)?.notice).toMatchObject({
      state: 'succeeded',
      message: 'v2',
    });

    // A late unversioned snapshot cannot reopen or reshape versioned content.
    ingestRuntimeNotices('task', 'task-ordered', [
      { ...ordered, revision: undefined, sequence: undefined, state: 'active', message: 'unversioned replay', updated_at: 999 },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)?.notice).toMatchObject({
      state: 'succeeded',
      message: 'v2',
    });

    // Ordering may live in structured meta too, without being lost to merges.
    const metaKey = runtimeNoticeKey('task', 'task-ordered-meta', 'meta-order');
    ingestRuntimeNotices('task', 'task-ordered-meta', [
      notice({ id: 'meta-order', state: 'active', meta: { sequence: 5, revision: 2 }, updated_at: 100 }),
    ], 'running');
    ingestRuntimeNotices('task', 'task-ordered-meta', [
      notice({ id: 'meta-order', state: 'failed', meta: { sequence: 4, revision: 3 }, updated_at: 200 }),
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(metaKey)?.notice.state).toBe('active');
    ingestRuntimeNotices('task', 'task-ordered-meta', [
      notice({
        id: 'meta-order',
        state: 'resolved',
        meta: { sequence: 6, revision: 2, outcome: 'fallback_succeeded' },
        updated_at: 300,
      }),
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(metaKey)?.notice.state).toBe('succeeded');
  });

  it('merges partial revision/sequence updates and compares only shared counters', () => {
    const owner = 'task-partial-order';
    const key = runtimeNoticeKey('task', owner, 'partial');
    const base = notice({ id: 'partial', state: 'active', message: 'v1', updated_at: 100 });
    ingestRuntimeNotices('task', owner, [{ ...base, revision: 2 }], 'running');
    const first = useRuntimeNotices.getState().pending.get(key);
    expect(first?.order).toEqual({ revision: 2 });

    // A sequence-only snapshot is not numerically comparable to revision;
    // lifecycle progress is accepted and both counters are retained.
    ingestRuntimeNotices('task', owner, [
      { ...base, sequence: 1, state: 'failed', message: 'v2', updated_at: 200 },
    ], 'running');
    const failed = useRuntimeNotices.getState().pending.get(key);
    expect(failed).toMatchObject({
      notice: { state: 'failed', message: 'v2' },
      order: { revision: 2, sequence: 1 },
    });

    // Once a counter has been observed, a lower value in that same counter
    // is stale even if the other counter is omitted and the timestamp is new.
    ingestRuntimeNotices('task', owner, [
      { ...base, sequence: 0, state: 'resolved', meta: { outcome: 'fallback_succeeded' }, updated_at: 999 },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(failed);
    ingestRuntimeNotices('task', owner, [
      { ...base, revision: 1, state: 'resolved', meta: { outcome: 'fallback_succeeded' }, updated_at: 999 },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(failed);

    // An advancing shared counter is authoritative even with an older legacy
    // timestamp, while the untouched counter is preserved in the merge.
    ingestRuntimeNotices('task', owner, [
      { ...base, sequence: 2, state: 'resolved', meta: { outcome: 'fallback_succeeded' }, updated_at: 50 },
    ], 'running');
    expect(useRuntimeNotices.getState().pending.get(key)).toMatchObject({
      notice: { state: 'succeeded' },
      order: { revision: 2, sequence: 2 },
    });
  });

  it('falls back to timestamp and monotonic lifecycle without explicit revisions', () => {
    const id = 'mono';
    const key = runtimeNoticeKey('task', 'task-mono', id);
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'active', message: 'v1', updated_at: 200 }),
    ]);
    const first = useRuntimeNotices.getState().pending.get(key);

    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'pending', message: 'older-lower', updated_at: 300 }),
    ]);
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'active', message: 'stale-same-rank', updated_at: 100 }),
    ]);
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(first);

    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'running', message: 'v2', updated_at: 300 }),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'running', message: 'v2' });

    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'failed', message: 'v3', updated_at: 400 }),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'failed', message: 'v3' });

    // A lower-rank or older snapshot cannot downgrade a terminal failure.
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'resolved', message: 'v4', updated_at: 500 }),
    ]);
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'succeeded', message: 'same-rank-same-time', updated_at: 400 }),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'failed', message: 'v3' });

    // A newer timestamp can report a genuinely later terminal outcome.
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'succeeded', message: 'v5', updated_at: 600 }),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'succeeded', message: 'v5' });
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'failed', message: 'old-failure', updated_at: 400 }),
    ]);
    expect(pending()[0].notice).toMatchObject({ state: 'succeeded', message: 'v5' });

    // Backend withdrawal is terminal; a later replay cannot revive the notice.
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'dismissed', message: 'withdrawn', updated_at: 700 }),
    ]);
    const withdrawn = useRuntimeNotices.getState().pending.get(key);
    ingestRuntimeNotices('task', 'task-mono', [
      notice({ id, state: 'active', message: 'revived', updated_at: 800 }),
    ]);
    expect(useRuntimeNotices.getState().pending.get(key)).toBe(withdrawn);
    expect(pending()[0].notice.state).toBe('dismissed');
  });

  it('never reopens terminal notices with a higher explicit revision or sequence', () => {
    const owner = 'task-terminal-reopen';
    const keyFor = (id: string) => runtimeNoticeKey('task', owner, id);
    const ingest = (raw: unknown, ownerStatus = 'running') => {
      ingestRuntimeNotices('task', owner, [raw], ownerStatus);
    };

    const terminalCases: Array<{
      id: string;
      terminal: Partial<RuntimeNotice>;
      expectedState: RuntimeNoticeState;
      lateStates: RuntimeNoticeState[];
    }> = [
      {
        id: 'failed',
        terminal: { state: 'failed', message: 'CPU 推理最终失败。' },
        expectedState: 'failed',
        lateStates: ['active', 'pending', 'running', 'fallback'],
      },
      {
        id: 'resolved',
        terminal: { state: 'resolved', message: '回退提醒已结束。' },
        expectedState: 'resolved',
        lateStates: ['active', 'pending'],
      },
      {
        id: 'resolved-outcome',
        terminal: { state: 'resolved', meta: { outcome: 'fallback_succeeded' }, message: 'CPU 回退完成。' },
        expectedState: 'succeeded',
        lateStates: ['active', 'pending'],
      },
      {
        id: 'cancelled',
        terminal: { state: 'cancelled', message: '任务已取消。' },
        expectedState: 'cancelled',
        lateStates: ['active', 'pending'],
      },
      {
        id: 'succeeded',
        terminal: { state: 'succeeded', message: 'CPU 回退完成。' },
        expectedState: 'succeeded',
        lateStates: ['active', 'pending'],
      },
      {
        id: 'dismissed',
        terminal: { state: 'dismissed', message: '后端已撤回。' },
        expectedState: 'dismissed',
        lateStates: ['active', 'pending'],
      },
      {
        id: 'superseded',
        terminal: { state: 'superseded', message: '已由后续提醒替代。' },
        expectedState: 'superseded',
        lateStates: ['active', 'pending'],
      },
    ];

    for (const [index, testCase] of terminalCases.entries()) {
      const base = notice({
        id: testCase.id,
        state: 'active',
        message: 'CPU 回退进行中。',
        updated_at: 100,
      });
      ingest({ ...base, revision: 1, sequence: 10 });
      ingest({
        ...base,
        ...testCase.terminal,
        updated_at: 200,
        revision: 2,
        sequence: 20,
      });
      const terminalEntry = useRuntimeNotices.getState().pending.get(keyFor(testCase.id));
      expect(terminalEntry).toMatchObject({
        notice: { state: testCase.expectedState, message: testCase.terminal.message },
        order: { revision: 2, sequence: 20 },
      });

      testCase.lateStates.forEach((state, lateIndex) => {
        const lateVersion = 100 + index * 10 + lateIndex * 3;
        const latePayload = {
          ...base,
          state,
          message: `迟到的高版本 ${state}`,
          updated_at: 900 + lateVersion,
        };
        // Full and partial higher counters all outrank revision 2/sequence 20,
        // yet none may reopen the terminal lifecycle.
        for (const order of [
          { revision: lateVersion, sequence: lateVersion + 30 },
          { revision: lateVersion },
          { sequence: lateVersion + 30 },
        ]) {
          ingest({ ...latePayload, ...order });
          const stored = useRuntimeNotices.getState().pending.get(keyFor(testCase.id));
          expect(stored).toBe(terminalEntry);
          expect(stored?.notice.state).toBe(testCase.expectedState);
          expect(stored?.notice.message).toBe(testCase.terminal.message);
          expect(stored?.order).toEqual({ revision: 2, sequence: 20 });
        }
      });
    }

    // The opportunistic snapshot observer goes through the same guarded merge.
    const snapshotId = 'snapshot-terminal';
    observeRuntimeNoticesSnapshot({
      id: 'job-snapshot-terminal',
      kind: 'rocm',
      status: 'failed',
      notices: [{ ...notice({ id: snapshotId, state: 'failed', message: '快照终态失败。' }), revision: 1, sequence: 1 }],
    });
    observeRuntimeNoticesSnapshot({
      id: 'job-snapshot-terminal',
      kind: 'rocm',
      status: 'running',
      notices: [{ ...notice({ id: snapshotId, state: 'active', message: '快照迟到 active。' }), revision: 9, sequence: 9 }],
    });
    expect(useRuntimeNotices.getState().pending.get(
      runtimeNoticeKey('job', 'job-snapshot-terminal', snapshotId),
    )?.notice).toMatchObject({
      state: 'failed',
      message: '快照终态失败。',
    });
  });

  it('keeps legal lifecycle advances and same-terminal version updates while rejecting stale or mixed orders', () => {
    const owner = 'task-terminal-refine';
    const keyFor = (id: string) => runtimeNoticeKey('task', owner, id);
    const ingest = (raw: unknown, ownerStatus = 'running') => {
      ingestRuntimeNotices('task', owner, [raw], ownerStatus);
    };

    // pending -> active with higher revision/sequence stays legal.
    const pendingNotice = notice({
      id: 'pending-to-active',
      state: 'pending',
      message: 'waiting',
      updated_at: 100,
    });
    ingest({ ...pendingNotice, revision: 1, sequence: 1 });
    ingest({ ...pendingNotice, state: 'active', message: 'switched', updated_at: 200, revision: 2, sequence: 2 });
    expect(useRuntimeNotices.getState().pending.get(keyFor('pending-to-active'))).toMatchObject({
      notice: { state: 'active', message: 'switched' },
      order: { revision: 2, sequence: 2 },
    });

    // active -> resolved (including a controlled outcome) remains legal.
    const activeNotice = notice({
      id: 'active-to-resolved',
      state: 'active',
      message: 'running',
      updated_at: 100,
    });
    ingest({ ...activeNotice, revision: 1, sequence: 1 });
    ingest({
      ...activeNotice,
      state: 'resolved',
      meta: { outcome: 'fallback_succeeded' },
      message: 'done',
      updated_at: 200,
      revision: 2,
      sequence: 2,
    });
    expect(useRuntimeNotices.getState().pending.get(keyFor('active-to-resolved'))).toMatchObject({
      notice: { state: 'succeeded', message: 'done' },
      order: { revision: 2, sequence: 2 },
    });

    // A newer version of the same terminal state may still refresh content/meta.
    ingest({
      ...activeNotice,
      state: 'resolved',
      meta: { outcome: 'fallback_succeeded', detail: 'refined' },
      message: 'done (refined)',
      updated_at: 300,
      revision: 3,
      sequence: 3,
    });
    expect(useRuntimeNotices.getState().pending.get(keyFor('active-to-resolved'))).toMatchObject({
      notice: {
        state: 'succeeded',
        message: 'done (refined)',
        meta: { outcome: 'fallback_succeeded', detail: 'refined' },
      },
      order: { revision: 3, sequence: 3 },
    });

    // A failed terminal notice also accepts same-state content updates.
    const failedNotice = notice({
      id: 'same-terminal',
      state: 'failed',
      message: 'failed v1',
      updated_at: 100,
    });
    ingest({ ...failedNotice, revision: 1, sequence: 1 }, 'failed');
    ingest({
      ...failedNotice,
      message: 'failed v2',
      meta: { detail: 'cpu' },
      updated_at: 200,
      revision: 2,
      sequence: 2,
    }, 'failed');
    expect(useRuntimeNotices.getState().pending.get(keyFor('same-terminal'))).toMatchObject({
      notice: { state: 'failed', message: 'failed v2', meta: { detail: 'cpu' } },
      order: { revision: 2, sequence: 2 },
    });

    // A genuinely newer terminal refinement is accepted, while older or mixed
    // explicit orders keep being ignored.
    ingest({
      ...failedNotice,
      state: 'resolved',
      meta: { outcome: 'failed' },
      message: 'corrected',
      updated_at: 300,
      revision: 3,
      sequence: 3,
    }, 'failed');
    const refined = useRuntimeNotices.getState().pending.get(keyFor('same-terminal'));
    expect(refined).toMatchObject({
      notice: { state: 'failed', message: 'corrected' },
      order: { revision: 3, sequence: 3 },
    });
    ingest({
      ...failedNotice,
      message: 'old replay',
      updated_at: 999,
      revision: 2,
      sequence: 2,
    }, 'failed');
    ingest({
      ...failedNotice,
      state: 'resolved',
      meta: { outcome: 'fallback_succeeded' },
      message: 'mixed',
      updated_at: 999,
      revision: 4,
      sequence: 2,
    }, 'failed');
    expect(useRuntimeNotices.getState().pending.get(keyFor('same-terminal'))).toBe(refined);

    // A higher-version replay with identical content only advances ordering
    // bookkeeping and never duplicates or reorders queue entries.
    ingest({
      ...failedNotice,
      state: 'resolved',
      meta: { outcome: 'failed' },
      message: 'corrected',
      updated_at: 300,
      revision: 4,
      sequence: 4,
    }, 'failed');
    expect(useRuntimeNotices.getState().pending.get(keyFor('same-terminal'))).toMatchObject({
      notice: { state: 'failed', message: 'corrected' },
      order: { revision: 4, sequence: 4 },
    });
    expect(pending().map((entry) => entry.key)).toEqual([
      keyFor('pending-to-active'),
      keyFor('active-to-resolved'),
      keyFor('same-terminal'),
    ]);
  });

  it('keeps memory, persisted, and cross-tab acknowledgements closed to a late high-version active notice', () => {
    const owner = 'task-late-active-ack';
    const id = 'rocm-1';
    const key = runtimeNoticeKey('task', owner, id);
    const terminal = {
      ...notice({ id, state: 'failed', message: 'CPU 推理失败。', updated_at: 100 }),
      revision: 1,
      sequence: 10,
    };
    const lateActive = {
      ...notice({ id, state: 'active', message: '迟到的高版本 active。', updated_at: 999 }),
      revision: 99,
      sequence: 99,
    };

    // The late active is rejected before acknowledgement; the failed notice
    // remains visible and can be acknowledged exactly once.
    ingestRuntimeNotices('task', owner, [terminal], 'failed');
    ingestRuntimeNotices('task', owner, [lateActive], 'failed');
    expect(pending().map((entry) => [entry.notice.state, entry.notice.message])).toEqual([
      ['failed', 'CPU 推理失败。'],
    ]);
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(localStorage.getItem(runtimeNoticeAckStorageKey(key))).toBe('1');
    expect(useRuntimeNotices.getState().acked.has(key)).toBe(true);
    expect(pending()).toEqual([]);

    // Even a higher version cannot requeue an acknowledged key in this tab.
    const pendingAfterAck = useRuntimeNotices.getState().pending;
    ingestRuntimeNotices('task', owner, [{ ...lateActive, revision: 100, sequence: 100 }], 'running');
    expect(useRuntimeNotices.getState().pending).toBe(pendingAfterAck);
    expect(pending()).toEqual([]);

    // A reload drops memory but not the persisted acknowledgement.
    resetRuntimeNotices();
    ingestRuntimeNotices('task', owner, [{ ...lateActive, revision: 101, sequence: 101 }], 'running');
    expect(pending()).toEqual([]);
    expect(localStorage.getItem(runtimeNoticeAckStorageKey(key))).toBe('1');

    // Cross-tab acknowledgement on a still-visible terminal notice removes it
    // here, and the same ack also blocks a late high-version active snapshot.
    localStorage.clear();
    resetRuntimeNotices();
    ingestRuntimeNotices('task', owner, [terminal], 'failed');
    expect(pending().map((entry) => entry.notice.state)).toEqual(['failed']);
    localStorage.setItem(runtimeNoticeAckStorageKey(key), '1');
    window.dispatchEvent(new StorageEvent('storage', {
      key: runtimeNoticeAckStorageKey(key),
      newValue: '1',
    }));
    expect(useRuntimeNotices.getState().acked.has(key)).toBe(true);
    expect(pending()).toEqual([]);
    ingestRuntimeNotices('task', owner, [{ ...lateActive, revision: 200, sequence: 200 }], 'running');
    expect(pending()).toEqual([]);

    // After another reload, the persisted cross-tab acknowledgement still wins.
    resetRuntimeNotices();
    ingestRuntimeNotices('task', owner, [{ ...lateActive, revision: 201, sequence: 201 }], 'running');
    expect(pending()).toEqual([]);
  });

  it('updates owner status only from newer evidence and lets newer terminal results replace stale success', () => {
    const key = runtimeNoticeKey('task', 'task-owner-order', 'rocm-1');
    const first = notice({
      id: 'rocm-1',
      state: 'active',
      updated_at: 100,
      message: 'CPU 推理中。',
    });
    ingestRuntimeNotices('task', 'task-owner-order', [structuredClone(first)], 'running');
    ingestRuntimeNotices('task', 'task-owner-order', [structuredClone(first)], 'succeeded');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('succeeded');

    // An older replay cannot turn the owner back into an interrupted state.
    ingestRuntimeNotices('task', 'task-owner-order', [
      { ...first, updated_at: 50 },
    ], 'interrupted');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('succeeded');

    // A genuinely newer snapshot may correct the overall outcome to failed;
    // the notice's own content still stays active and is never rewritten.
    ingestRuntimeNotices('task', 'task-owner-order', [
      { ...first, updated_at: 200 },
    ], 'failed');
    expect(useRuntimeNotices.getState().pending.get(key)).toMatchObject({
      notice: { state: 'active', message: 'CPU 推理中。' },
      ownerStatus: 'failed',
    });
    expect(runtimeNoticeTitle('active', 'failed')).toBe('任务已失败，CPU 回退不会继续');
    expect(runtimeNoticeDescription('active', 'failed')).toContain('所属任务整体失败，不会自动继续');

    // A stale success replay with an equal/older timestamp is rejected.
    ingestRuntimeNotices('task', 'task-owner-order', [
      { ...first, updated_at: 200 },
    ], 'succeeded');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('failed');

    // Explicit newer notice revisions are newer owner evidence even when a
    // legacy timestamp does not advance; terminal corrections are accepted.
    ingestRuntimeNotices('task', 'task-owner-order', [
      { ...first, revision: 1, updated_at: 300 },
    ], 'cancelled');
    ingestRuntimeNotices('task', 'task-owner-order', [
      { ...first, revision: 2, updated_at: 250 },
    ], 'failed');
    expect(useRuntimeNotices.getState().pending.get(key)?.ownerStatus).toBe('failed');

    // A new attempt/notice id starts with the owner status of its own snapshot.
    const secondKey = runtimeNoticeKey('task', 'task-owner-order', 'rocm-2');
    ingestRuntimeNotices('task', 'task-owner-order', [
      notice({ id: 'rocm-2', state: 'failed', updated_at: 400, message: '第二次回退失败。' }),
    ], 'failed');
    expect(useRuntimeNotices.getState().pending.get(secondKey)).toMatchObject({
      notice: { state: 'failed' },
      ownerStatus: 'failed',
    });
  });

  it('never treats absent or unreadable storage as an acknowledgement', () => {
    const key = runtimeNoticeKey('task', 'task-storage', 'rocm-1');

    vi.spyOn(Storage.prototype, 'getItem').mockReturnValue(undefined as unknown as string);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending().map((entry) => entry.key)).toEqual([key]);
    vi.restoreAllMocks();
    resetRuntimeNotices();

    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new DOMException('storage read denied', 'SecurityError');
    });
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending().map((entry) => entry.key)).toEqual([key]);
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(pending()).toEqual([]);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending()).toEqual([]);
    vi.restoreAllMocks();
    resetRuntimeNotices();

    vi.stubGlobal('localStorage', undefined);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending().map((entry) => entry.key)).toEqual([key]);
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(pending()).toEqual([]);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending()).toEqual([]);
    vi.unstubAllGlobals();
    resetRuntimeNotices();

    const brokenStorage = {};
    Object.defineProperty(brokenStorage, 'getItem', {
      get() { throw new DOMException('storage getter denied', 'SecurityError'); },
    });
    Object.defineProperty(brokenStorage, 'setItem', {
      get() { throw new DOMException('storage writer denied', 'SecurityError'); },
    });
    vi.stubGlobal('localStorage', brokenStorage);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending()).toHaveLength(1);
    expect(acknowledgeRuntimeNotice(key)).toBe(true);
    expect(pending()).toEqual([]);
    ingestRuntimeNotices('task', 'task-storage', [notice()]);
    expect(pending()).toEqual([]);
  });

  it('shows only bounded safe task/operation/attempt context when available', () => {
    const base = notice({ id: 'ctx', state: 'active' });
    ingestRuntimeNotices('task', 'task-context', [
      {
        ...base,
        task_name: '顶层名称',
        operation: 'align',
        attempt: 1,
        meta: { attempt: 3, task_name: 'Meta 名称', operation_name: 'asr' },
      },
    ], 'running', { name: ' 晚间\r\n对齐\t任务 ', operation: 'alignment' });
    const entry = useRuntimeNotices.getState().pending.get(runtimeNoticeKey('task', 'task-context', 'ctx'));
    expect(entry).toMatchObject({
      ownerStatus: 'running',
      ownerLabel: '晚间 对齐 任务',
      operationLabel: '对齐',
      ownerReference: 'task-context',
    });
    expect(runtimeNoticeSafetyContext(entry)).toEqual({
      taskLabel: '晚间 对齐 任务',
      ownerReference: 'task-context',
      operationLabel: '对齐',
      attempt: 3,
    });

    const topLevelKey = runtimeNoticeKey('task', 'task-context', 'ctx-top');
    ingestRuntimeNotices('task', 'task-context', [
      {
        ...notice({ id: 'ctx-top', meta: {} }),
        task_name: '100% 对齐',
        operation_name: 'separate',
        attempt: '4',
      },
    ]);
    expect(runtimeNoticeSafetyContext(useRuntimeNotices.getState().pending.get(topLevelKey))).toEqual({
      taskLabel: '100% 对齐',
      ownerReference: 'task-context',
      operationLabel: '人声分离',
      attempt: 4,
    });

    const unsafeKey = runtimeNoticeKey('task', 'task-context', 'ctx-unsafe');
    ingestRuntimeNotices('task', 'task-context', [
      { ...notice({ id: 'ctx-unsafe', meta: { attempt: -2 } }), operation_name: 'internal_secret' },
    ], 'running', { name: '/home/user/private.wav', operation: 'unknown_internal_code' });
    expect(runtimeNoticeSafetyContext(useRuntimeNotices.getState().pending.get(unsafeKey))).toEqual({
      ownerReference: 'task-context',
    });
    expect(runtimeNoticeSafetyContext(undefined)).toEqual({});

    expect(safeRuntimeNoticeLabel('C:\\Users\\demo\\song.mp3')).toBeNull();
    expect(safeRuntimeNoticeLabel('/tmp/private/song.wav')).toBeNull();
    expect(safeRuntimeNoticeLabel('https://internal.example/song')).toBeNull();
    expect(safeRuntimeNoticeLabel('Traceback (most recent call last):\n  worker failed')).toBeNull();
    expect(safeRuntimeNoticeLabel('File "worker.py", line 42, in run')).toBeNull();
    expect(safeRuntimeNoticeLabel('RuntimeError: malformed audio')).toBeNull();
    expect(safeRuntimeNoticeLabel('hello\u202eworld\u200f')).toBe('hello world');
    expect(safeRuntimeNoticeLabel('   ')).toBeNull();
    const long = safeRuntimeNoticeLabel('歌'.repeat(85))!;
    expect(Array.from(long)).toHaveLength(81);
    expect(long.endsWith('…')).toBe(true);
    expect(runtimeNoticeOperationLabel('align')).toBe('对齐');
    expect(runtimeNoticeOperationLabel('人声分离')).toBe('人声分离');
    expect(runtimeNoticeOperationLabel('audio-readings')).toBe('听音注音');
    expect(runtimeNoticeOperationLabel('asr-download')).toBe('下载语音识别模型');
    expect(runtimeNoticeOperationLabel('asr-import')).toBe('导入本地模型');
    expect(runtimeNoticeOperationLabel('separation-range-preview')).toBe('局部二次分离');
    expect(runtimeNoticeOperationLabel('separation-range-apply')).toBe('应用局部分离结果');
    expect(runtimeNoticeOperationLabel('line-reseparate')).toBe('逐行人声分离');
    expect(runtimeNoticeOperationLabel('ai')).toBe('AI 注音');
    expect(runtimeNoticeOperationLabel('burn')).toBe('字幕烧录');
    expect(runtimeNoticeOperationLabel('lrc')).toBe('LRC 增强制作');
    expect(runtimeNoticeOperationLabel('plain')).toBe('普通歌曲制作');
    expect(runtimeNoticeOperationLabel('internal_secret')).toBeNull();
    expect(runtimeNoticeOperationLabel('   ')).toBeNull();
  });

  it('extracts safe task, operation, owner reference, and attempt from actual snapshot wire', () => {
    const taskA = {
      id: 't_alpha',
      name: '晚间\r\n对齐\t任务',
      mode: 'lrc',
      status: 'running',
      stages: [],
      notices: [notice({ id: 'wire-task-a', meta: { device: 'cpu', attempt: 1 } })],
    };
    const taskB = {
      id: 't_beta',
      name: '',
      mode: 'plain',
      media_filename: 'private-song.wav',
      status: 'running',
      stages: [],
      notices: [notice({ id: 'wire-task-b', meta: { device: 'cpu', attempt: 2 } })],
    };
    const job = {
      id: 'job-123',
      kind: 'audio-readings',
      project_id: 'project-1',
      status: 'running',
      notices: [notice({ id: 'wire-job', meta: { device: 'cpu', attempt: 3, probe_stage: 'availability' } })],
    };

    // This is the same JSON observer that the API client invokes for
    // /api/tasks and /api/jobs responses before pollers ingest without context.
    observeRuntimeNoticesSnapshot([taskA, taskB]);
    observeRuntimeNoticesSnapshot(job);

    const pendingByKey = () => useRuntimeNotices.getState().pending;
    expect(runtimeNoticeSafetyContext(
      pendingByKey().get(runtimeNoticeKey('task', 't_alpha', 'wire-task-a')),
    )).toEqual({
      taskLabel: '晚间 对齐 任务',
      ownerReference: 't_alpha',
      operationLabel: 'LRC 增强制作',
      attempt: 1,
    });
    const contextB = runtimeNoticeSafetyContext(
      pendingByKey().get(runtimeNoticeKey('task', 't_beta', 'wire-task-b')),
    );
    expect(contextB).toEqual({
      ownerReference: 't_beta',
      operationLabel: '普通歌曲制作',
      attempt: 2,
    });
    expect(JSON.stringify(contextB)).not.toContain('private-song.wav');
    expect(runtimeNoticeSafetyContext(
      pendingByKey().get(runtimeNoticeKey('job', 'job-123', 'wire-job')),
    )).toEqual({
      ownerReference: 'job-123',
      operationLabel: '听音注音',
      attempt: 3,
    });

    // A later poller call with only its four legacy arguments must not erase
    // the context captured from the actual snapshot.
    ingestRuntimeNotices('task', 't_alpha', structuredClone(taskA.notices), 'running');
    expect(runtimeNoticeSafetyContext(
      pendingByKey().get(runtimeNoticeKey('task', 't_alpha', 'wire-task-a')),
    )).toMatchObject({
      taskLabel: '晚间 对齐 任务',
      ownerReference: 't_alpha',
      operationLabel: 'LRC 增强制作',
    });

    // Structured meta fields are also allowlisted; conflicting owner claims
    // in meta cannot replace the authoritative ingestion namespace/reference.
    ingestRuntimeNotices('job', 'job-meta-1', [
      notice({
        id: 'wire-meta-job',
        meta: {
          owner_kind: 'task',
          owner_id: 'foreign-owner',
          attempt: '2',
          job_kind: 'separation-range-preview',
        },
      }),
    ], 'running');
    expect(runtimeNoticeSafetyContext(
      pendingByKey().get(runtimeNoticeKey('job', 'job-meta-1', 'wire-meta-job')),
    )).toEqual({
      ownerReference: 'job-meta-1',
      operationLabel: '局部二次分离',
      attempt: 2,
    });
  });
});

describe('runtime notice copy', () => {
  it.each(['active', 'fallback', 'running'] as const)('in-progress state %s keeps the continuation promise', (state) => {
    expect(runtimeNoticeTitle(state)).toBe('已切换到 CPU 继续处理');
    expect(runtimeNoticeDescription(state)).toContain('任务会自动继续，无需操作；关闭提醒不会取消任务');
    expect(runtimeNoticeTone(state)).toBe('warn');
  });

  it('never dresses failed or cancelled notices up as success', () => {
    expect(runtimeNoticeTitle('failed')).toBe('任务处理失败，CPU 未完成当前处理');
    expect(runtimeNoticeStateLabel('failed')).toBe('任务失败');
    expect(runtimeNoticeTone('failed')).toBe('danger');
    const failed = runtimeNoticeDescription('failed');
    expect(failed).toContain('不会自动继续');
    expect(failed).toContain('不会改变失败结果');
    expect(failed).not.toMatch(/成功|已完成|任务会自动继续/);

    expect(runtimeNoticeTitle('cancelled')).toBe('任务已取消，CPU 未完成当前处理');
    expect(runtimeNoticeStateLabel('cancelled')).toBe('任务已取消');
    expect(runtimeNoticeTone('cancelled')).toBe('warn');
    const cancelled = runtimeNoticeDescription('cancelled');
    expect(cancelled).toContain('不会自动继续');
    expect(cancelled).toContain('已取消状态');
    expect(cancelled).not.toMatch(/成功|已完成|任务会自动继续/);

    expect(runtimeNoticeTitle('succeeded')).toContain('完成当前处理');
    expect(runtimeNoticeStateLabel('succeeded')).toBe('CPU 处理已完成');
    expect(runtimeNoticeTone('succeeded')).toBe('ok');
    expect(runtimeNoticeDescription('succeeded')).toContain('已完成当前处理');
    expect(runtimeNoticeDescription('succeeded')).not.toContain('任务会自动继续');
  });

  it('keeps pending, neutral resolution, and withdrawn notices honest', () => {
    expect(runtimeNoticeTitle('pending')).toBe('AMD 显卡运行提醒：正在检查运行状态');
    expect(runtimeNoticeStateLabel('pending')).toBe('等待确认（尚未切换）');
    expect(runtimeNoticeDescription('pending')).toContain('尚未确认已切换到 CPU');
    expect(runtimeNoticeDescription('pending')).not.toMatch(/^已切换到 CPU/);
    expect(runtimeNoticeDescription('pending')).not.toContain('会自动继续');

    for (const state of ['resolved', 'dismissed', 'superseded'] as const) {
      expect(runtimeNoticeDescription(state)).not.toContain('任务会自动继续');
      expect(runtimeNoticeTitle(state)).not.toContain('完成当前处理');
      expect(runtimeNoticeStateLabel(state)).not.toContain('已完成');
    }
    expect(runtimeNoticeTitle('resolved')).toBe('CPU 回退提醒已结束');
    expect(runtimeNoticeStateLabel('resolved')).toBe('提醒已结束（结果未注明）');
    expect(runtimeNoticeTone('resolved')).toBe('info');
    expect(runtimeNoticeDescription('resolved')).toContain('未注明最终结果');
    expect(runtimeNoticeTitle('dismissed')).toBe('CPU 回退提醒已撤回');
    expect(runtimeNoticeStateLabel('dismissed')).toBe('后端已撤回提醒');
    expect(runtimeNoticeTone('dismissed')).toBe('info');
    expect(runtimeNoticeTitle('superseded')).toBe('CPU 回退提醒已更新');
    expect(runtimeNoticeStateLabel('superseded')).toBe('已由后续提醒替代');
    expect(runtimeNoticeTone('superseded')).toBe('info');
  });

  it('maps GPU and CPU model phases to distinct controlled Chinese labels', () => {
    expect(runtimeNoticeStageLabel('gpu_load')).toBe('GPU 模型加载');
    expect(runtimeNoticeStageLabel('model_load')).toBe('模型加载');
    expect(runtimeNoticeStageLabel('load')).toBe('模型加载');
    expect(runtimeNoticeStageLabel('gpu_forward')).toBe('GPU 模型推理');
    expect(runtimeNoticeStageLabel('forward')).toBe('模型推理');
    expect(runtimeNoticeStageLabel('GPU_LOAD')).toBe('GPU 模型加载');
    expect(runtimeNoticeStageLabel('gpu_load')).not.toBe(runtimeNoticeStageLabel('model_load'));
    expect(runtimeNoticeStageLabel('gpu_forward')).not.toBe(runtimeNoticeStageLabel('forward'));
    expect(runtimeNoticeStageLabel('gpu_device_probe')).toBe('ROCm 显卡检测');
    expect(runtimeNoticeStageLabel('cpu_loading')).toBe('CPU 回退模型加载');
    expect(runtimeNoticeStageLabel('cpu_inferencing')).toBe('CPU 回退推理');
    expect(runtimeNoticeStageLabel('cpu_committing')).toBe('CPU 回退结果校验');
    expect(runtimeNoticeStageLabel('cpu_completed')).toBe('CPU 回退完成');
    expect(runtimeNoticeStageLabel('cpu_failed')).toBe('CPU 回退失败');
    expect(runtimeNoticeStageLabel('align')).toBe('对齐');
    expect(runtimeNoticeStageLabel('alignment')).toBe('对齐');
    expect(runtimeNoticeStageLabel('separate')).toBe('人声分离');
    expect(runtimeNoticeStageLabel('internal_stage_name')).toBe('当前处理阶段');
    expect(runtimeNoticeStateLabel('active')).toBe('回退进行中');
  });

  it('labels owner terminal states separately and never rewrites the notice copy', () => {
    expect(runtimeNoticeOwnerStatusLabel('canceled')).toBe('已取消');
    expect(runtimeNoticeOwnerStatusLabel('succeeded')).toBe('已完成');
    expect(runtimeNoticeOwnerStatusLabel('failed')).toBe('失败');
    expect(runtimeNoticeOwnerStatusLabel('interrupted')).toBe('已中断');
    expect(runtimeNoticeOwnerStatusLabel('future_status')).toBeNull();
    expect(runtimeNoticeOwnerStatusTone('active', 'succeeded')).toBe('info');
    expect(runtimeNoticeOwnerStatusTone('succeeded', 'succeeded')).toBe('ok');
    expect(runtimeNoticeOwnerStatusTone('active', 'failed')).toBe('danger');
    expect(runtimeNoticeOwnerStatusTone('active', 'cancelled')).toBe('warn');
    expect(runtimeNoticeOwnerStatusTone('active', 'unknown')).toBeNull();

    const succeededOwner = runtimeNoticeDescription('active', 'succeeded');
    expect(succeededOwner).toContain('所属任务整体已完成');
    expect(succeededOwner).toContain('本条回退提醒当前为「结果未确认（任务已结束）」');
    expect(succeededOwner).not.toContain('任务会自动继续');
    expect(runtimeNoticeTitle('active')).toBe('已切换到 CPU 继续处理');

    const failedOwner = runtimeNoticeDescription('pending', 'failed');
    expect(failedOwner).toContain('所属任务整体失败，不会自动继续');
    expect(failedOwner).toContain('本条回退提醒当前为「已随任务失败停止」');
    expect(failedOwner).not.toMatch(/任务会自动继续|已切换到 CPU 并完成/);

    const cancelledOwner = runtimeNoticeDescription('active', 'cancelled');
    expect(cancelledOwner).toContain('所属任务整体已取消，不会自动继续');
    expect(cancelledOwner).toContain('本条回退提醒当前为「已随任务取消停止」');
    expect(cancelledOwner).not.toMatch(/已切换到 CPU 并完成|已完成当前处理/);

    const interruptedOwner = runtimeNoticeDescription('running', 'interrupted');
    expect(interruptedOwner).toContain('重启恢复时已中断，不会自动继续，未确认成功');
    expect(interruptedOwner).toContain('「结果未知（任务已中断）」');
    expect(interruptedOwner).not.toContain('「CPU 正在继续处理」');
    expect(runtimeNoticeTitle('running', 'interrupted')).toBe('任务已中断，CPU 回退结果未确认');
    expect(runtimeNoticeStateLabel('active', 'interrupted')).toBe('结果未知（任务已中断）');
    expect(runtimeNoticeTone('pending', 'interrupted')).toBe('danger');
    expect(runtimeNoticeTitle('failed', 'interrupted')).toBe('任务处理失败，CPU 未完成当前处理');
    expect(runtimeNoticeStateLabel('succeeded', 'interrupted')).toBe('CPU 处理已完成');

    expect(runtimeNoticeOwnerSummary('pending', 'succeeded')).toContain('仍为「结果未确认（任务已结束）」');
    expect(runtimeNoticeOwnerSummary('failed', 'succeeded')).toContain('仍为「该步骤失败」');
    expect(runtimeNoticeOwnerSummary('failed', 'succeeded', 'job_completed_unconfirmed')).toContain('仍为「回退结果未确认」');
    expect(runtimeNoticeOwnerSummary('failed', 'succeeded', 'worker_cleanup_unconfirmed')).toContain('仍为「该步骤失败」');
    expect(runtimeNoticeOwnerSummary('succeeded', 'failed')).toContain('所属任务整体失败，不会自动继续');
    expect(runtimeNoticeOwnerSummary('active', 'cancelled')).toContain('所属任务整体已取消，不会自动继续');
    expect(runtimeNoticeOwnerSummary('active', 'interrupted')).toContain('未确认成功');
    expect(runtimeNoticeOwnerSummary('succeeded', 'running')).toBeNull();
    expect(runtimeNoticeDescription('resolved', 'succeeded')).toContain('「提醒已结束（结果未注明）」');
  });
});
