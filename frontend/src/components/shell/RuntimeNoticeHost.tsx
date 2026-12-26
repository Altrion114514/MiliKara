import { useCallback, useEffect, useRef } from 'react';
import { Button, Callout, Dialog } from '@/components/ui';
import {
  acknowledgeRuntimeNotice,
  runtimeNoticeBody,
  runtimeNoticeDescription,
  runtimeNoticeOwnerStatusLabel,
  runtimeNoticeOwnerStatusTone,
  runtimeNoticeOwnerSummary,
  runtimeNoticeSafetyContext,
  runtimeNoticeStageFieldLabel,
  runtimeNoticeStageLabel,
  runtimeNoticeStateLabel,
  runtimeNoticeTitle,
  runtimeNoticeTone,
  useRuntimeNotices,
} from '@/lib/runtimeNotices';

/**
 * One global, explicit reminder for structured runtime notices.
 *
 * It deliberately does not auto-dismiss, close on an overlay click, or call
 * the task API: the confirmation acknowledges only the local reminder.  A
 * FIFO queue means simultaneous task failures cannot hide one another.
 */
export function RuntimeNoticeHost() {
  const current = useRuntimeNotices((state) => state.pending.values().next().value ?? null);
  const currentKey = current?.key ?? null;
  const confirmRef = useRef<HTMLButtonElement>(null);

  const confirmCurrent = useCallback(() => {
    if (currentKey) acknowledgeRuntimeNotice(currentKey);
  }, [currentKey]);

  useEffect(() => {
    if (currentKey) confirmRef.current?.focus({ preventScroll: true });
  }, [currentKey]);

  const notice = current?.notice;
  const state = notice?.state ?? 'active';
  const terminalReason = notice?.terminal_reason;
  const ownerStatus = current?.ownerStatus;
  const ownerSummary = current ? runtimeNoticeOwnerSummary(state, ownerStatus, terminalReason) : null;
  const ownerStatusLabel = runtimeNoticeOwnerStatusLabel(ownerStatus);
  const safetyContext = runtimeNoticeSafetyContext(current);
  const body = notice ? runtimeNoticeBody(notice, ownerStatus) : null;
  const stageHeading = runtimeNoticeStageFieldLabel(state, ownerStatus, terminalReason);

  return (
    <Dialog
      open={Boolean(current)}
      onOpenChange={(nextOpen) => {
        // Esc and the close button are explicit acknowledgements; overlay
        // pointer/focus interactions are rejected inside Dialog.
        if (!nextOpen) confirmCurrent();
      }}
      title={runtimeNoticeTitle(state, ownerStatus, terminalReason)}
      description={runtimeNoticeDescription(state, ownerStatus, terminalReason)}
      role="alertdialog"
      layer="alert"
      dismissOnOutsideClick={false}
      closeLabel="关闭提醒"
      initialFocusRef={confirmRef}
      footer={(
        <Button ref={confirmRef} type="button" variant="primary" onClick={confirmCurrent}>
          知道了
        </Button>
      )}
    >
      {notice && (
        <div className="space-y-3">
          <Callout
            tone={runtimeNoticeTone(notice.state, ownerStatus, terminalReason)}
            title={runtimeNoticeStateLabel(notice.state, ownerStatus, terminalReason)}
          >
            <div className="whitespace-pre-wrap break-words [overflow-wrap:anywhere]">
              {body?.text}
            </div>
          </Callout>
          {ownerSummary && ownerStatusLabel && (
            <Callout
              tone={runtimeNoticeOwnerStatusTone(notice.state, ownerStatus) ?? 'info'}
              title={`所属任务整体状态：${ownerStatusLabel}`}
            >
              {ownerSummary}
            </Callout>
          )}
          <dl className="divide-y divide-line rounded-xl border border-line bg-surface-2/40 px-4 text-[13px]">
            <div className="flex items-start justify-between gap-4 py-2.5">
              <dt className="shrink-0 text-muted">{stageHeading}</dt>
              <dd className="min-w-0 text-right font-medium text-fg">{runtimeNoticeStageLabel(notice.stage)}</dd>
            </div>
            {safetyContext.taskLabel && (
              <div className="flex items-start justify-between gap-4 py-2.5">
                <dt className="shrink-0 text-muted">任务名称</dt>
                <dd className="min-w-0 text-right font-medium text-fg [overflow-wrap:anywhere]">
                  {safetyContext.taskLabel}
                </dd>
              </div>
            )}
            {safetyContext.ownerReference && (
              <div className="flex items-start justify-between gap-4 py-2.5">
                <dt className="shrink-0 text-muted">
                  {current?.ownerKind === 'job' ? '后台操作标识' : '任务标识'}
                </dt>
                <dd className="min-w-0 text-right font-medium text-fg [overflow-wrap:anywhere]">
                  {safetyContext.ownerReference}
                </dd>
              </div>
            )}
            {safetyContext.operationLabel && (
              <div className="flex items-start justify-between gap-4 py-2.5">
                <dt className="shrink-0 text-muted">操作类型</dt>
                <dd className="min-w-0 text-right font-medium text-fg">{safetyContext.operationLabel}</dd>
              </div>
            )}
            {safetyContext.attempt !== undefined && (
              <div className="flex items-start justify-between gap-4 py-2.5">
                <dt className="shrink-0 text-muted">回退尝试</dt>
                <dd className="min-w-0 text-right font-medium text-fg">第 {safetyContext.attempt} 次</dd>
              </div>
            )}
            {ownerStatusLabel && (
              <div className="flex items-start justify-between gap-4 py-2.5">
                <dt className="shrink-0 text-muted">所属任务整体状态</dt>
                <dd className="min-w-0 text-right font-medium text-fg">{ownerStatusLabel}</dd>
              </div>
            )}
          </dl>
        </div>
      )}
    </Dialog>
  );
}
