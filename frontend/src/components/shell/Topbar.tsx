import * as Popover from '@radix-ui/react-popover';
import { Download, Moon, Redo2, ScrollText, Sparkles, Sun, Undo2, X } from 'lucide-react';
import { useState } from 'react';
import { cn, fmtRelative } from '@/lib/format';
import type { Job } from '@/lib/types';
import { errorHint } from '@/lib/errorHints';
import { DiagnosticsButton } from '@/components/DiagnosticsButton';
import { HelpButton } from '@/components/guide/Help';
import { ShortcutsButton } from '@/components/guide/Shortcuts';
import { MOD_KEY, SHIFT_KEY } from '@/lib/keys';
import { cancelJob, isOpenProject, JOB_LABELS, ppath, projectName, run, setTheme, STEPS, useApp } from '@/store/app';
import { hasActiveTasks, setUi, useSimple } from '@/store/simple';
import { redo, undo } from '@/store/edits';
import { DownloadButton } from '@/components/DownloadButton';
import { Badge, ConfirmButton, IconButton, Progress, Segmented, Tip } from '@/components/ui';
import { TerminalLog } from './TerminalLog';

export function Topbar() {
  const pv = useApp((s) => s.pv);
  const step = useApp((s) => s.step);
  const nUndo = useApp((s) => s.undo.length);
  const nRedo = useApp((s) => s.redo.length);
  const stepLabel = STEPS.find((s) => s.id === step)?.label;
  const staleCount = pv?.view.results.filter((r) => r.stale).length ?? 0;
  const theme = useApp((s) => s.theme);

  return (
    <header className="sticky top-0 z-10 flex h-14 shrink-0 items-center gap-3 border-b border-line bg-canvas/80 px-4 backdrop-blur-md md:px-6">
      <div className="flex min-w-0 flex-1 items-center gap-2 text-sm whitespace-nowrap">
        {pv ? (
          <>
            <span className="min-w-0 truncate font-medium">{pv.project.name}</span>
            <span className="hidden text-subtle md:inline">/</span>
            <span className="hidden text-muted md:inline">{stepLabel}</span>
            <Badge tone={pv.project.mode === 'lrc' ? 'accent' : 'neutral'} className="ml-1 hidden sm:inline-flex">{pv.project.mode === 'lrc' ? 'LRC 增强' : '普通模式'}</Badge>
            {staleCount > 0 && <Badge className="hidden lg:inline-flex" tone="warn" dot title="改过歌词、读音、校准、模式或换了原曲：这些结果仍可查看，但不再对应现在的输入。到“对齐”重新对齐即可（人工改过的时间会保留）">{staleCount} 个结果已过期</Badge>}
          </>
        ) : (
          <span className="font-medium">项目</span>
        )}
      </div>
      <div className="ml-auto flex shrink-0 items-center gap-1.5">
        {pv && (
          <div className="hidden items-center gap-1 lg:flex">
            <IconButton label={`撤销人工修改的时间（${nUndo}） ${MOD_KEY}+Z`} disabledReason="还没有可撤销的时间修改（只记录人工检查中对单元时间的修改）"
              disabled={!nUndo} onClick={() => void undo()}><Undo2 className="size-4" /></IconButton>
            <IconButton label={`重做（${nRedo}） ${MOD_KEY}+${SHIFT_KEY}+Z`} disabledReason="没有可重做的修改"
              disabled={!nRedo} onClick={() => void redo()}><Redo2 className="size-4" /></IconButton>
            <span className="mx-1 h-5 w-px bg-line" />
          </div>
        )}
        <JobsIndicator />
        {pv && (
          <Tip content="下载便携项目包（含音频），可在另一台电脑导入">
            <DownloadButton href={ppath('/package?include_audio=1')} big check={false} size="sm" variant="ghost" aria-label="下载项目包"
              icon={<Download className="size-4" />}><span className="hidden lg:inline">项目包</span></DownloadButton>
          </Tip>
        )}
        {pv && <span className="hidden lg:inline-flex"><ShortcutsButton /></span>}
        <span className="mx-1 h-5 w-px bg-line" />
        {/* same place as the simple mode's “详细模式” switch */}
        <button onClick={() => setUi('simple')} title="切换到极简模式：放入视频和歌词，一键生成卡拉OK视频；任务队列也在那里"
          className="focus-ring flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-medium text-muted transition hover:bg-surface-2 hover:text-fg">
          <Sparkles className="size-4 text-accent" /><span className="hidden sm:inline">极简模式</span>
          <QueueCount />
        </button>
        <HelpButton k="ui.modes" />
        <button onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')} aria-label="切换主题" title={theme === 'dark' ? '浅色模式' : '深色模式'}
          className="focus-ring grid size-8 place-items-center rounded-lg text-muted transition hover:bg-surface-2 hover:text-fg">
          {theme === 'dark' ? <Sun className="size-4" /> : <Moon className="size-4" />}
        </button>
      </div>
    </header>
  );
}

function JobsIndicator() {
  const jobs = Object.values(useApp((s) => s.jobs));
  const history = useApp((s) => s.jobHistory);
  const pid = useApp((s) => s.pid);
  const inProject = useApp((s) => !!s.pv);
  const [tab, setTab] = useState<'jobs' | 'terminal'>('jobs');
  const live = jobs.filter((j) => j.status === 'queued' || j.status === 'running');
  const recent = Object.values(history)
    .filter((j) => !jobs.some((x) => x.id === j.id) && !['queued', 'running'].includes(j.status))
    .filter((j) => (pid ? j.project_id === pid : true))
    .sort((a, b) => (b.finished ?? b.created).localeCompare(a.finished ?? a.created))
    .slice(0, 8);
  return (
    <Popover.Root>
      <Popover.Trigger asChild>
        <button aria-label="运行日志与进度" title="运行日志：任务进度，以及服务终端的输出"
          className={cn('focus-ring flex h-8 items-center gap-1.5 rounded-lg px-2.5 text-xs font-medium transition',
            live.length ? 'bg-accent-soft text-accent' : 'text-muted hover:bg-surface-2 hover:text-fg')}>
          {live.length ? (
            <span className="relative flex size-2">
              <span className="absolute inline-flex size-full animate-ping rounded-full bg-accent opacity-60" />
              <span className="relative inline-flex size-2 rounded-full bg-accent" />
            </span>
          ) : <ScrollText className="size-4" />}
          <span className="hidden md:inline">Log</span>
          {live.length > 0 && <span className="tabular rounded-full bg-accent px-1.5 text-[10px] font-semibold text-accent-fg">{live.length}</span>}
        </button>
      </Popover.Trigger>
      <Popover.Portal>
        <Popover.Content align="end" sideOffset={8} aria-label="运行日志"
          className={cn('z-50 max-h-[80vh] animate-in overflow-auto rounded-lg border border-line bg-surface p-2 shadow-[var(--shadow-pop)]',
            tab === 'terminal' ? 'w-[42rem] max-w-[calc(100vw-1rem)]' : 'w-[24rem] max-w-[calc(100vw-1rem)]')}>
          <div className="mb-1 flex flex-wrap items-center gap-2 px-1 pt-0.5">
            <Segmented size="sm" label="日志视图" value={tab} onChange={setTab}
              options={[{ value: 'jobs', label: '任务进度' }, { value: 'terminal', label: '终端日志' }]} />
            <span className="min-w-0 truncate text-[11px] text-subtle">
              {tab === 'jobs' ? '进行中的操作与最近完成' : '服务进程的控制台输出'}
            </span>
          </div>
          {tab === 'terminal' ? <TerminalLog /> : <>
          <div className="flex items-center justify-between px-2 pt-1 pb-2">
            <span className="text-xs font-semibold text-muted">进行中</span>
            <span className="text-[11px] text-subtle">{inProject ? '当前项目与其他操作' : ''}</span>
          </div>
          {live.length === 0 ? (
            <div className="rounded-lg border border-dashed border-line-strong px-3 py-4 text-center text-xs text-muted">
              现在没有进行中的操作。对齐、分离、生成视频等会在这里显示进度。
            </div>
          ) : (
            <div className="space-y-1">
              {live.map((j) => <JobRow key={j.id} j={j} />)}
            </div>
          )}
          <div className="mt-3 flex items-center justify-between border-t border-line px-2 pt-2 pb-1">
            <span className="text-xs font-semibold text-muted">最近</span>
            <span className="text-[11px] text-subtle">本地服务内存中的记录</span>
          </div>
          {recent.length === 0 ? (
            <div className="px-3 py-3 text-xs text-subtle">还没有完成的操作。</div>
          ) : (
            <div className="space-y-1">
              {recent.map((j) => <JobRow key={j.id} j={j} />)}
            </div>
          )}
          <div className="mt-2 border-t border-line px-2 pt-2 text-[11px] leading-4 text-subtle">
            任务在本地服务中运行；关闭页面后仍会继续，回来后这里会恢复进度。较长的对齐在 CPU 上可能要几分钟。
          </div>
          </>}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}

function JobRow({ j }: { j: Job }) {
  const live = j.status === 'queued' || j.status === 'running';
  return (
    <div className="rounded-lg px-2 py-2 hover:bg-surface-2">
      <div className="flex flex-wrap items-center gap-2 text-[13px]">
        <span className="font-medium">{j.label ?? JOB_LABELS[j.kind] ?? j.kind}</span>
        {j.project_id && !isOpenProject(j.project_id) && (
          <span className="max-w-32 truncate text-xs text-muted" title={projectName(j.project_id) ?? undefined}>· {projectName(j.project_id) ?? '其他项目'}</span>
        )}
        <Badge tone={{ queued: 'neutral', running: 'accent', succeeded: 'ok', failed: 'danger', cancelled: 'neutral' }[j.status] as any}>
          {{ queued: '排队中', running: '运行中', succeeded: '完成', failed: '失败', cancelled: '已取消' }[j.status]}
        </Badge>
        {live && (
          <span className="ml-auto flex items-center gap-1.5">
            <span className="tabular text-[11px] text-muted">{Math.round(j.progress * 100)}%</span>
            <ConfirmButton size="xs" variant="ghost" aria-label={`取消${j.label ?? ''}`} icon={<X className="size-3.5" />}
              question="取消这个操作？" confirmLabel="取消操作" keepLabel="继续" onConfirm={() => void run(() => cancelJob(j.id))} />
          </span>
        )}
      </div>
      {live && <Progress value={j.progress} className="mt-2" label={`${j.label ?? j.kind}进度`} />}
      <div className={cn('mt-1 line-clamp-2 text-xs break-words', j.status === 'failed' ? 'text-danger' : 'text-muted')} title={j.error ?? j.message}>
        {j.error ?? (j.message || '—')}
      </div>
      <div className="mt-0.5 text-[11px] text-subtle">
        {live ? `开始于 ${fmtRelative(j.created)}` : `结束于 ${fmtRelative(j.finished ?? j.created)}`}
      </div>
      {j.status === 'failed' && (
        <div className="mt-1 space-y-1">
          {errorHint(j.error) && <div className="text-xs text-muted">{errorHint(j.error)}</div>}
          <DiagnosticsButton jobId={j.id} />
        </div>
      )}
    </div>
  );
}

/** Simple-mode tasks seen from the detailed mode: how many run, how many wait for the user. */
function QueueCount() {
  const tasks = useSimple((s) => s.tasks);
  const waiting = tasks.filter((t) => t.status === 'waiting').length;
  const busy = hasActiveTasks(tasks) ? tasks.filter((t) => ['preparing', 'queued', 'running'].includes(t.status)).length : 0;
  if (!waiting && !busy) return null;
  return (
    <span className={cn('rounded-full px-1.5 text-[11px] font-semibold tabular-nums',
      waiting ? 'bg-warn-soft text-warn' : 'bg-accent-soft text-accent')}
      title={[busy && `${busy} 个任务进行中`, waiting && `${waiting} 个需要确认开头位置`].filter(Boolean).join('，')}>
      {waiting ? `${waiting} 待确认` : busy}
    </span>
  );
}
