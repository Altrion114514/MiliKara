import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Dialog } from '@/components/ui';
import {
  ingestRuntimeNotices,
  observeRuntimeNoticesSnapshot,
  resetRuntimeNotices,
  runtimeNoticeKey,
  useRuntimeNotices,
} from '@/lib/runtimeNotices';
import type { RuntimeNotice } from '@/lib/types';
import { useApp } from '@/store/app';
import { renderUI, seedStore } from '@/test/helpers';
import { RuntimeNoticeHost } from './RuntimeNoticeHost';
import { Toaster } from './Toaster';

function notice(overrides: Partial<RuntimeNotice> = {}): RuntimeNotice {
  return {
    id: 'rocm-1',
    kind: 'rocm_cpu_fallback',
    stage: 'gpu_load',
    reason: 'rocm_load_failed',
    message: 'ROCm 模型加载失败，已切换到 CPU 继续处理。',
    state: 'running',
    meta: {},
    created_at: 1798167600000,
    updated_at: 1798167600000,
    ...overrides,
  };
}

function ingest(
  ownerId: string,
  notices: RuntimeNotice[],
  kind: 'job' | 'task' = 'task',
  ownerStatus?: string,
) {
  act(() => {
    ingestRuntimeNotices(kind, ownerId, structuredClone(notices), ownerStatus);
  });
}

const pending = () => [...useRuntimeNotices.getState().pending.values()];

beforeEach(() => {
  resetRuntimeNotices();
  localStorage.clear();
  seedStore();
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  resetRuntimeNotices();
});

describe('RuntimeNoticeHost', () => {
  it('shows an accessible alert, focuses confirmation only, and coalesces duplicate polls', async () => {
    renderUI(<RuntimeNoticeHost />);
    expect(screen.queryByRole('alertdialog')).toBeNull();

    const message = 'ROCm 加载异常；CPU 已接管模型并继续推理。';
    ingest('task-1', [notice({ message, stage: 'gpu_forward' }), notice({ id: 'rocm-2', state: 'running', stage: 'align', message: '后续提醒' })]);
    const dialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(dialog).toHaveAccessibleDescription('已切换到 CPU，任务会自动继续，无需操作；关闭提醒不会取消任务。');
    expect(dialog.className).toContain('z-[80]');

    const view = within(dialog);
    expect(view.getByText(message)).toBeInTheDocument();
    expect(view.getByText('CPU 正在继续处理')).toBeInTheDocument();
    expect(view.getByText('当前处理阶段')).toBeInTheDocument();
    expect(view.getByText('GPU 模型推理')).toBeInTheDocument();
    expect(view.getByRole('button', { name: '关闭提醒' })).toBeInTheDocument();
    const confirm = view.getByRole('button', { name: '知道了' });
    await waitFor(() => expect(confirm).toHaveFocus());

    // The same immutable content arriving as a fresh JSON body does nothing —
    // not even unmounting/remounting the dialog or changing focus.
    ingest('task-1', [notice({ message, stage: 'gpu_forward' })]);
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(within(dialog).getByRole('button', { name: '知道了' })).toBe(confirm);
    expect(confirm).toHaveFocus();
    expect(pending()).toHaveLength(2);
  });

  it('updates the open alert in place and keeps same notice ids isolated across tasks', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);
    ingest('task-1', [notice({ message: '正在用 CPU 加载模型。', state: 'running', stage: 'gpu_load' })]);
    const dialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    const confirm = within(dialog).getByRole('button', { name: '知道了' });
    await waitFor(() => expect(confirm).toHaveFocus());

    ingest('task-1', [notice({ message: 'CPU 已完成当前处理。', state: 'succeeded', stage: 'gpu_forward' })]);
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveAccessibleName('已切换到 CPU 并完成当前处理'));
    // One live notice is mutated in place rather than enqueued again.
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(within(dialog).getByRole('button', { name: '知道了' })).toBe(confirm);
    expect(within(dialog).getByText('CPU 处理已完成')).toBeInTheDocument();
    expect(within(dialog).getByText('CPU 已完成当前处理。')).toBeInTheDocument();
    expect(within(dialog).getByText('GPU 模型推理')).toBeInTheDocument();
    expect(screen.queryByText('正在用 CPU 加载模型。')).toBeNull();
    expect(pending()).toHaveLength(1);
    expect(confirm).toHaveFocus();

    // task-2 uses the exact same backend notice id: it must wait independently.
    ingest('task-2', [notice({ id: 'rocm-1', message: '另一任务的独立提醒。', state: 'fallback', stage: 'align' })]);
    expect(screen.getByRole('alertdialog')).toHaveAccessibleName('已切换到 CPU 并完成当前处理');
    expect(pending().map((x) => x.key)).toEqual([
      runtimeNoticeKey('task', 'task-1', 'rocm-1'),
      runtimeNoticeKey('task', 'task-2', 'rocm-1'),
    ]);

    await user.click(confirm);
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveTextContent('另一任务的独立提醒。'));
    const secondDialog = screen.getByRole('alertdialog');
    expect(secondDialog).toHaveAccessibleName('已切换到 CPU 继续处理');
    expect(within(secondDialog).getByText('CPU 回退处理中')).toBeInTheDocument();
    expect(within(secondDialog).getByText('对齐')).toBeInTheDocument();
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
  });

  it('never auto-dismisses and ignores clicks on the overlay without touching the task API', async () => {
    const user = userEvent.setup();
    const fetchSpy = vi.fn();
    vi.stubGlobal('fetch', fetchSpy);
    renderUI(<RuntimeNoticeHost />);
    ingest('task-1', [notice()]);
    const dialog = await screen.findByRole('alertdialog');
    const overlay = dialog.previousElementSibling as HTMLElement;
    expect(overlay.className).toContain('z-[70]');
    expect(overlay.className).toContain('fixed inset-0');

    await user.click(overlay);
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
    expect(within(dialog).getByRole('button', { name: '知道了' })).toHaveFocus();
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('still shows the alert after a full day on the clock', async () => {
    vi.useFakeTimers();
    renderUI(<RuntimeNoticeHost />);
    ingest('task-1', [notice()]);
    const dialog = screen.getByRole('alertdialog');
    expect(dialog).toBeInTheDocument();
    act(() => {
      vi.advanceTimersByTime(24 * 60 * 60 * 1000);
    });
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(useRuntimeNotices.getState().pending.size).toBe(1);
  });

  it('acknowledges only the current notice, replays nothing from old snapshots, and reopens for a new id', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);
    const first = notice({ message: '第一条提醒' });
    const second = notice({ id: 'rocm-2', message: '第二条提醒', state: 'active', stage: 'align' });
    const third = notice({ id: 'rocm-3', message: '第三条提醒', state: 'running', stage: 'gpu_forward' });
    ingest('task-1', [first, second, third]);
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveTextContent('第一条提醒'));
    let confirm = within(screen.getByRole('alertdialog')).getByRole('button', { name: '知道了' });

    await user.click(confirm);
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveTextContent('第二条提醒'));
    expect(confirm).toHaveFocus();
    expect(pending().map((x) => x.notice.id)).toEqual(['rocm-2', 'rocm-3']);

    // A delayed response carrying already-dismissed notices does not resurrect them.
    ingest('task-1', [first, structuredClone(second), structuredClone(third)]);
    expect(screen.getByRole('alertdialog')).toHaveTextContent('第二条提醒');
    expect(screen.queryByText('第一条提醒')).toBeNull();

    await user.keyboard('{Escape}');
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveTextContent('第三条提醒'));
    await waitFor(() => expect(confirm).toHaveFocus());
    expect(pending().map((x) => x.notice.id)).toEqual(['rocm-3']);

    await user.click(within(screen.getByRole('alertdialog')).getByRole('button', { name: '关闭提醒' }));
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());
    expect(useRuntimeNotices.getState().pending.size).toBe(0);

    // Even replaying every previously seen snapshot stays silent.
    ingest('task-1', [first, second, third]);
    expect(screen.queryByRole('alertdialog')).toBeNull();
    expect(useRuntimeNotices.getState().pending.size).toBe(0);

    ingest('task-1', [notice({ id: 'rocm-4', message: '新的故障事件' })]);
    const reopened = await screen.findByRole('alertdialog');
    expect(reopened).toHaveTextContent('新的故障事件');
    expect(within(reopened).getByRole('button', { name: '知道了' })).toHaveFocus();
  });

  it('reports failed and cancelled truthfully and stays above an ordinary dialog and toasts', async () => {
    const user = userEvent.setup();
    useApp.setState({
      toasts: [{ id: 11, kind: 'error', title: '已有普通错误提示', body: '普通错误保持原样', ttl: 60000 }],
    });
    renderUI(
      <>
        <Dialog open onOpenChange={() => {}} title="普通确认" description="普通对话框说明">
          <p>普通对话框内容</p>
        </Dialog>
        <Toaster />
        <RuntimeNoticeHost />
      </>,
    );
    expect(screen.getByRole('dialog', { name: '普通确认' })).toBeInTheDocument();
    expect(screen.getByText('已有普通错误提示')).toBeInTheDocument();

    const unsafeMessage = 'CPU 回退后任务仍然失败：<script>alert("x")</script> & 原任务保留失败状态。';
    ingest('task-1', [
      notice({ message: unsafeMessage, state: 'failed', stage: 'gpu_forward' }),
      notice({ id: 'rocm-2', message: '正在用 CPU 对齐音频。', state: 'cancelled', stage: 'align' }),
    ]);
    const failed = await screen.findByRole('alertdialog', { name: '任务处理失败，CPU 未完成当前处理' });
    expect(failed).toHaveAccessibleDescription('本次任务处理失败，不会自动继续；关闭提醒不会改变失败结果。');
    expect(within(failed).getByText('任务失败')).toBeInTheDocument();
    expect(within(failed).getByText('GPU 模型推理')).toBeInTheDocument();
    expect(within(failed).getByText(unsafeMessage)).toBeInTheDocument();
    expect(failed.querySelector('script')).toBeNull();
    expect(screen.queryByText(/任务会自动继续/)).toBeNull();
    expect(screen.queryByText('CPU 处理已完成')).toBeNull();
    // Ordinary UI is still mounted; the alert only outranks it and traps focus.
    expect(screen.getByText('普通对话框内容')).toBeInTheDocument();
    expect(screen.getByText('已有普通错误提示')).toBeInTheDocument();
    const confirm = within(failed).getByRole('button', { name: '知道了' });
    await waitFor(() => expect(confirm).toHaveFocus());

    await user.click(confirm);
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveAccessibleName('任务已取消，CPU 未完成当前处理'));
    const cancelled = screen.getByRole('alertdialog');
    expect(cancelled).toHaveAccessibleDescription('本次任务已取消，不会自动继续；关闭提醒不会改变已取消状态。');
    expect(within(cancelled).getByText('任务已取消')).toBeInTheDocument();
    expect(within(cancelled).getByText('正在用 CPU 对齐音频。')).toBeInTheDocument();
    expect(screen.queryByText(/任务会自动继续/)).toBeNull();

    await user.click(within(cancelled).getByText('知道了'));
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());
    expect(screen.getByRole('dialog', { name: '普通确认' })).toBeInTheDocument();
    expect(screen.getByText('已有普通错误提示')).toBeInTheDocument();
  });

  it('handles generic pending/active/resolved lifecycle updates and separates GPU from generic stages', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);

    ingest('task-life', [notice({
      id: 'lifecycle',
      kind: 'rocm_fallback',
      state: 'pending',
      stage: 'model_load',
      message: '正在检测 AMD GPU，尚未开始回退。',
    })], 'task', 'running');
    const dialog = await screen.findByRole('alertdialog', { name: 'AMD 显卡运行提醒：正在检查运行状态' });
    const pendingDescription = '后端尚未确认已切换到 CPU，请以实际进展为准；关闭提醒不会取消任务。';
    expect(dialog).toHaveAccessibleDescription(pendingDescription);
    expect(within(dialog).getByText('等待确认（尚未切换）')).toBeInTheDocument();
    expect(within(dialog).getByText('模型加载')).toBeInTheDocument();
    expect(screen.queryByRole('alertdialog', { name: '已切换到 CPU 继续处理' })).toBeNull();
    expect(within(dialog).queryByText(/任务会自动继续/)).toBeNull();

    ingest('task-life', [notice({
      id: 'lifecycle',
      kind: 'rocm_fallback',
      state: 'active',
      stage: 'gpu_load',
      message: 'ROCm 加载失败，已改用 CPU 加载模型。',
    })], 'task', 'running');
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveAccessibleName('已切换到 CPU 继续处理'));
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(within(dialog).getByText('回退进行中')).toBeInTheDocument();
    expect(within(dialog).getByText('GPU 模型加载')).toBeInTheDocument();
    expect(within(dialog).queryByText('模型加载')).toBeNull();
    expect(within(dialog).getByText('ROCm 加载失败，已改用 CPU 加载模型。')).toBeInTheDocument();

    // A resolved lifecycle with an explicit failed outcome is never shown as success.
    ingest('task-life', [notice({
      id: 'lifecycle',
      kind: 'rocm_fallback',
      state: 'resolved',
      stage: 'gpu_forward',
      message: 'CPU 推理也失败，任务已终止。',
      meta: { outcome: 'failed' },
    })], 'task', 'running');
    await waitFor(() => expect(screen.getByRole('alertdialog')).toHaveAccessibleName('任务处理失败，CPU 未完成当前处理'));
    expect(screen.getByRole('alertdialog')).toBe(dialog);
    expect(within(dialog).getByText('任务失败')).toBeInTheDocument();
    expect(within(dialog).getByText('GPU 模型推理')).toBeInTheDocument();
    expect(within(dialog).queryByText('模型推理')).toBeNull();
    expect(within(dialog).getByRole('button', { name: '知道了' })).toHaveFocus();

    await user.click(within(dialog).getByRole('button', { name: '知道了' }));
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());

    // A terminal owner never upgrades a neutral notice into CPU success.
    ingest('task-done', [notice({
      id: 'lifecycle-done',
      kind: 'rocm_fallback',
      state: 'resolved',
      stage: 'forward',
      message: 'CPU 已完成后续推理。',
    })], 'task', 'succeeded');
    const done = await screen.findByRole('alertdialog', { name: 'CPU 回退提醒已结束' });
    expect(within(done).getByText('提醒已结束（结果未注明）')).toBeInTheDocument();
    expect(within(done).getByText('模型推理')).toBeInTheDocument();
    expect(within(done).queryByText('GPU 模型推理')).toBeNull();
    expect(within(done).getByText('CPU 已完成后续推理。')).toBeInTheDocument();
    expect(within(done).getByText('所属任务整体状态：已完成')).toBeInTheDocument();
    expect(within(done).getByText(/所属任务整体已完成，但本条回退提醒仍为「提醒已结束（结果未注明）」/)).toBeInTheDocument();
    expect(within(done).queryByText('CPU 处理已完成')).toBeNull();
  });

  it('separates truthful owner failures and interrupted recovery from attempt state', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);

    // The entire task may finish while this attempt explicitly failed.  The
    // title/body stay failed and the overall task result is shown separately.
    ingest('task-mixed', [notice({
      id: 'failed-attempt',
      state: 'failed',
      stage: 'cpu_failed',
      message: '独立 CPU 推理失败；OCR 已降级为警告，任务整体仍完成。',
    })], 'task', 'succeeded');
    const failed = await screen.findByRole('alertdialog', { name: '该步骤处理失败，CPU 未完成本次回退' });
    expect(within(failed).getByText('该步骤失败')).toBeInTheDocument();
    expect(within(failed).getByText('CPU 回退失败')).toBeInTheDocument();
    expect(within(failed).getByText('所属任务整体状态：已完成')).toBeInTheDocument();
    expect(within(failed).getByText(/单次回退结果以提醒状态为准/)).toBeInTheDocument();
    expect(within(failed).queryByText(/任务会自动继续/)).toBeNull();
    expect(within(failed).queryByText('CPU 处理已完成')).toBeNull();
    await user.click(within(failed).getByRole('button', { name: '知道了' }));

    // Unconfirmed closure terminal_reason preserves overall succeeded owner
    // and clearly distinguishes unconfirmed fallback outcome from task failure.
    ingest('job-unconfirmed', [notice({
      id: 'unconfirmed-attempt',
      state: 'failed',
      stage: 'cpu_worker',
      terminal_reason: 'job_completed_unconfirmed',
      message: '作业已结束，但未收到该运行时步骤的完成确认',
    })], 'job', 'succeeded');
    const unconfirmed = await screen.findByRole('alertdialog', { name: '任务已结束，本次回退结果未确认' });
    expect(within(unconfirmed).getByText('回退结果未确认')).toBeInTheDocument();
    expect(within(unconfirmed).getByText('所属任务整体状态：已完成')).toBeInTheDocument();
    expect(within(unconfirmed).getByText(/仍为「回退结果未确认」/)).toBeInTheDocument();
    expect(within(unconfirmed).queryByText('任务失败')).toBeNull();
    await user.click(within(unconfirmed).getByRole('button', { name: '知道了' }));

    // Cancellation and restart interruption never look like successful CPU
    // completion, even if a task snapshot reports a different owner state.
    ingest('task-stop', [notice({
      id: 'stopped-attempt',
      state: 'cancelled',
      stage: 'gpu_forward',
      message: '任务已被取消，CPU 尚未完成推理。',
    })], 'task', 'interrupted');
    const stopped = await screen.findByRole('alertdialog', { name: '任务已取消，CPU 未完成当前处理' });
    expect(within(stopped).getByText('任务已取消')).toBeInTheDocument();
    expect(within(stopped).getByText('所属任务整体状态：已中断')).toBeInTheDocument();
    expect(within(stopped).queryByText(/任务会自动继续/)).toBeNull();
    await user.click(within(stopped).getByRole('button', { name: '知道了' }));

    // An unfinished attempt under an interrupted owner is closed as an unknown
    // result rather than continuing to claim CPU is running.
    ingest('task-interrupted', [notice({
      id: 'interrupted-active',
      state: 'running',
      stage: 'cpu_inferencing',
      message: '后端快照仍停留在 CPU 正在继续推理。',
    })], 'task', 'interrupted');
    const interrupted = await screen.findByRole('alertdialog', { name: '任务已中断，CPU 回退结果未确认' });
    expect(within(interrupted).getByText('结果未知（任务已中断）')).toBeInTheDocument();
    expect(within(interrupted).getByText('CPU 回退推理')).toBeInTheDocument();
    expect(within(interrupted).getAllByText(/不会自动继续，未确认成功/)).toHaveLength(2);
    expect(within(interrupted).queryByText('CPU 正在继续处理')).toBeNull();
    expect(within(interrupted).queryByText(/任务会自动继续/)).toBeNull();
  });

  it('treats unknown backend states as active and renders no raw unsafe stage text', async () => {
    renderUI(<RuntimeNoticeHost />);
    ingest('task-1', [notice({
      state: 'backend_state_from_the_future' as RuntimeNotice['state'],
      stage: 'future_internal_stage',
      message: '',
    })]);
    const dialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(dialog).toHaveAccessibleDescription('已切换到 CPU，任务会自动继续，无需操作；关闭提醒不会取消任务。');
    expect(within(dialog).getByText('回退进行中')).toBeInTheDocument();
    expect(within(dialog).getAllByText('当前处理阶段')).toHaveLength(2);
    expect(within(dialog).getByText('后端未提供更详细的说明。')).toBeInTheDocument();
    expect(screen.queryByText('future_internal_stage')).toBeNull();
  });

  it('shows safe task, operation, and attempt context only when structured fields are supplied', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);
    act(() => {
      ingestRuntimeNotices('task', 'task-context-ui', [
        notice({ id: 'context-ui', state: 'active', meta: { attempt: 2 } }),
      ], 'running', { name: '晚间\r\n对齐\t任务', operation: 'alignment' });
    });

    const contextDialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(contextDialog).getByText('任务名称')).toBeInTheDocument();
    expect(within(contextDialog).getByText('晚间 对齐 任务')).toBeInTheDocument();
    expect(within(contextDialog).getByText('任务标识')).toBeInTheDocument();
    expect(within(contextDialog).getByText('task-context-ui')).toBeInTheDocument();
    expect(within(contextDialog).getByText('操作类型')).toBeInTheDocument();
    expect(within(contextDialog).getByText('对齐')).toBeInTheDocument();
    expect(within(contextDialog).getByText('回退尝试')).toBeInTheDocument();
    expect(within(contextDialog).getByText('第 2 次')).toBeInTheDocument();
    await user.click(within(contextDialog).getByRole('button', { name: '知道了' }));
    await waitFor(() => expect(screen.queryByRole('alertdialog')).toBeNull());

    act(() => {
      ingestRuntimeNotices('task', 'task-context-unsafe', [
        notice({
          id: 'context-unsafe',
          state: 'active',
          meta: { task_name: '/home/private/song.wav', operation_name: 'internal_code', attempt: -1 },
        }),
      ], 'running', { name: 'C:\\private\\song.wav', operation: 'raw_internal_code' });
    });
    const restricted = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(restricted).queryByText('任务名称')).toBeNull();
    expect(within(restricted).queryByText('操作类型')).toBeNull();
    expect(within(restricted).queryByText('回退尝试')).toBeNull();
    expect(within(restricted).getByText('任务标识')).toBeInTheDocument();
    expect(within(restricted).getByText('task-context-unsafe')).toBeInTheDocument();
    expect(within(restricted).queryByText(/private|internal_code|raw_internal_code/)).toBeNull();
  });

  it('distinguishes consecutive fallback tasks with safe wire context and never invents a file name', async () => {
    const user = userEvent.setup();
    renderUI(<RuntimeNoticeHost />);
    const sharedNoticeId = 'rocm-shared-id';
    act(() => {
      observeRuntimeNoticesSnapshot([
        {
          id: 't_first',
          name: '晚间对齐\n第一首',
          mode: 'lrc',
          status: 'running',
          stages: [],
          notices: [notice({ id: sharedNoticeId, meta: { device: 'cpu', attempt: 1 } })],
        },
        {
          id: 't_second',
          name: '',
          mode: 'plain',
          media_filename: '私密录音_勿展示.wav',
          status: 'running',
          stages: [],
          notices: [notice({ id: sharedNoticeId, meta: { device: 'cpu', attempt: 2 } })],
        },
      ]);
    });

    const first = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(first).getByText('任务名称')).toBeInTheDocument();
    expect(within(first).getByText('晚间对齐 第一首')).toBeInTheDocument();
    expect(within(first).getByText('任务标识')).toBeInTheDocument();
    expect(within(first).getByText('t_first')).toBeInTheDocument();
    expect(within(first).getByText('操作类型')).toBeInTheDocument();
    expect(within(first).getByText('LRC 增强制作')).toBeInTheDocument();
    expect(within(first).getByText('第 1 次')).toBeInTheDocument();
    expect(within(first).queryByText('t_second')).toBeNull();
    expect(within(first).queryByText(/私密录音/)).toBeNull();

    await user.click(within(first).getByRole('button', { name: '知道了' }));
    await waitFor(() => {
      const dialog = screen.getByRole('alertdialog');
      expect(within(dialog).getByText('t_second')).toBeInTheDocument();
    });
    const second = screen.getByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(second).queryByText('任务名称')).toBeNull();
    expect(within(second).getByText('任务标识')).toBeInTheDocument();
    expect(within(second).getByText('t_second')).toBeInTheDocument();
    expect(within(second).getByText('普通歌曲制作')).toBeInTheDocument();
    expect(within(second).getByText('第 2 次')).toBeInTheDocument();
    expect(within(second).queryByText(/私密录音|晚间对齐|t_first/)).toBeNull();
  });

  it('shows an allowlisted job operation and attempt without leaking traceback or local paths', async () => {
    renderUI(<RuntimeNoticeHost />);
    act(() => {
      observeRuntimeNoticesSnapshot({
        id: 'job_alpha',
        kind: 'audio-readings',
        status: 'running',
        notices: [notice({
          id: 'job-wire',
          meta: {
            attempt: 2,
            task_name: 'Traceback (most recent call last):\n  worker failed',
          },
        })],
      });
    });

    const dialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(dialog).queryByText('任务名称')).toBeNull();
    expect(within(dialog).getByText('后台操作标识')).toBeInTheDocument();
    expect(within(dialog).getByText('job_alpha')).toBeInTheDocument();
    expect(within(dialog).getByText('听音注音')).toBeInTheDocument();
    expect(within(dialog).getByText('第 2 次')).toBeInTheDocument();
    expect(within(dialog).queryByText(/Traceback|worker failed|C:\\|\/home\//)).toBeNull();
  });

  it('omits traceback-like and path-like task names from structured wire context', async () => {
    renderUI(<RuntimeNoticeHost />);
    act(() => {
      observeRuntimeNoticesSnapshot({
        id: 't_trace',
        name: 'Traceback (most recent call last):\n  File "pipeline.py", line 9, in run',
        mode: 'separate',
        media_filename: 'C:\\private\\song.wav',
        status: 'running',
        stages: [],
        notices: [notice({
          id: 'trace-wire',
          meta: {
            attempt: 1,
            task_name: 'C:\\Users\\demo\\private.wav',
            operation_name: '/opt/internal/worker.py',
          },
        })],
      });
    });

    const dialog = await screen.findByRole('alertdialog', { name: '已切换到 CPU 继续处理' });
    expect(within(dialog).queryByText('任务名称')).toBeNull();
    // The safe task mode remains visible; only the unsafe operation_name
    // override in meta is ignored.
    expect(within(dialog).getByText('操作类型')).toBeInTheDocument();
    expect(within(dialog).getByText('人声分离')).toBeInTheDocument();
    expect(within(dialog).getByText('任务标识')).toBeInTheDocument();
    expect(within(dialog).getByText('t_trace')).toBeInTheDocument();
    expect(within(dialog).getByText('第 1 次')).toBeInTheDocument();
    expect(within(dialog).queryByText(/Traceback|pipeline\.py|private|internal\/worker/)).toBeNull();
  });
});
