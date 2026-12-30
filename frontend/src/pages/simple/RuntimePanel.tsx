import { Cpu, HardDrive } from 'lucide-react';
import { useEffect, useState } from 'react';
import { Badge, Button, Card, CardBody, CardHeader, Callout } from '@/components/ui';
import { runtimeRequest } from '@/lib/api';
import { fmtBytes } from '@/lib/format';

type Pack = {
  id: string; vendor: string; size: number; space: number; offline_space: number; sources: string[];
  installed: boolean; torch: string; driver: string; detected: string; probe_card?: number | null;
  probe_valid?: boolean;
};
type Status = {
  current: string; devices: string[]; packs: Pack[]; card: number; error?: string; free: number;
  overlay: boolean; failed?: string; pending?: string; obsolete?: string[];
  manifest_errors?: Record<string, string>;
  operation: { id?: string; runtime: string; running: boolean; phase?: string; received: number;
    total: number; error?: string; cancellable: boolean };
};

export function RuntimePanel() {
  const [s, setStatus] = useState<Status>();
  const [error, setError] = useState('');
  const [card, setCard] = useState<number>();
  const [mirror, setMirror] = useState(0);
  const [sending, setSending] = useState(false);
  const [restarting, setRestarting] = useState(false);
  useEffect(() => {
    let stopped = false;
    async function refresh() {
      try {
        const next = await runtimeRequest<Status>();
        if (!stopped) {
          setStatus(next);
          setError('');
        }
      } catch (e) {
        if (!stopped && !restarting) setError((e as Error).message);
      }
    }
    if (!restarting) void refresh();
    const timer = setInterval(() => { if (!restarting) void refresh(); }, s?.operation.running ? 600 : 3000);
    return () => { stopped = true; clearInterval(timer); };
  }, [s?.operation.running, restarting]);

  async function act(op: string, runtime: string) {
    if (op === 'activate' && !window.confirm('切换会重启本地服务。确认已保存项目并立即重启？')) return;
    if (op === 'remove' && !window.confirm('移除这个加速包？将保留项目、模型和设置。')) return;
    setSending(true);
    setError('');
    try {
      await runtimeRequest({ op, runtime, card: runtime === 'cpu' ? 0 : card ?? s?.card ?? 0, mirror,
        operation: s?.operation.id ?? '' });
      if (op === 'activate') setRestarting(true);
      else setStatus(await runtimeRequest<Status>());
    } catch (e) {
      setError((e as Error).message);
    } finally { setSending(false); }
  }

  const task = s?.operation;
  const busy = sending || restarting || task?.running;
  const selectedCard = card ?? s?.card ?? 0;
  return <div className="space-y-4">
    <Card>
      <CardHeader title="运行环境" icon={<Cpu className="size-4" />}
        description="内置 CPU 可离线制作。安装加速包后需通过预检并重启，单次任务仍可选择 CPU。" />
      <CardBody className="space-y-3 text-sm">
        {error && <Callout tone="danger" title={error} />}
        {s && <>
          <div className="flex flex-wrap items-center gap-3">
            <Badge>当前 · {s.current === 'cpu' ? '内置 CPU' : s.current}</Badge>
            {s.current !== 'cpu' && <Button size="sm" variant="secondary" disabled={busy} onClick={() => void act('activate', 'cpu')}>切回内置 CPU</Button>}
            <span className="text-muted">可用空间 {fmtBytes(s.free)}</span>
          </div>
          {s.error && <Callout tone="warn" title={s.error}>{s.failed}</Callout>}
          {s.overlay && <p>检测到旧应用覆盖层，已跳过。更新请使用匹配的完整安装包。</p>}
          <p className="text-muted">系统显示设备 · {s.devices.join('、') || '未识别'}。实际可用设备以预检结果为准。</p>
          <label>目标显卡序号（按所选厂商从 0 开始）
            <input type="number" min={0} max={63} className="ml-2 w-16 rounded border bg-transparent px-2 py-1"
              value={selectedCard} disabled={busy} onChange={e => setCard(Number(e.target.value))} />
          </label>
          {restarting && <p role="status">正在重启并验证新环境…</p>}
          {task?.phase && <div className="space-y-2" role="status">
            <p>{task.runtime} · {task.phase} {task.total > 0 && fmtBytes(task.received) + ' / ' + fmtBytes(task.total)}</p>
            {task.running && task.total > 0 && <progress className="w-full" max={task.total} value={task.received} />}
            {task.error && <Callout tone="danger" title={task.error} />}
            {task.running && task.cancellable && <Button size="sm" variant="secondary" onClick={() => void act('cancel', task.runtime)}>取消</Button>}
          </div>}
        </>}
      </CardBody>
    </Card>
    {s?.obsolete && s.obsolete.length > 0 && <Card>
      <CardHeader title="旧版基础安装包遗留的加速包" icon={<HardDrive className="size-4" />}
        description="这些加速包与当前基础版本不匹配，不会自动加载，可安全清理以释放磁盘空间。" />
      <CardBody className="space-y-2 text-sm">
        {s.obsolete.map(id => <div key={id} className="flex items-center justify-between gap-3">
          <span>{id}</span>
          <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act('remove', id)}>清理</Button>
        </div>)}
      </CardBody>
    </Card>}
    {s?.packs.map(p => {
      const preferred = s.devices.some(d => (p.vendor === 'cuda' ? /nvidia/i : /radeon|amd/i).test(d));
      const probeMismatch = p.installed && p.probe_card != null && p.probe_card !== selectedCard;
      const probeReady = p.installed && Boolean(p.detected) && (p.probe_valid ?? true) && p.probe_card === selectedCard;
      return <Card key={p.id}>
        <CardHeader title={p.vendor === 'cuda' ? 'NVIDIA · CUDA' : 'AMD · ROCm'} icon={<HardDrive className="size-4" />}
          description={p.id + ' · Torch ' + p.torch + (p.installed ? ' · 已安装' : '')} />
        <CardBody className="space-y-3 text-sm">
          <p>{preferred && '系统检测到匹配厂商，建议预检。'}{p.driver}</p>
          {p.detected && <p>算子预检通过（卡 {p.probe_card ?? 0}）· {p.detected}。实际推理设备请查看任务结果。</p>}
          {probeMismatch && <p className="text-xs text-muted">当前选择的显卡序号为 {selectedCard}，与上次预检（卡 {p.probe_card}）不同，启用前请重新预检。</p>}
          {p.installed && !probeReady && !probeMismatch &&
            <p className="text-xs text-muted">当前显卡（卡 {selectedCard}）尚未通过预检或上次预检已失效，请先重新预检后再启用。</p>}
          {!p.installed && <p className="text-muted">下载量 {fmtBytes(p.size)} · 离线导入需 {fmtBytes(p.offline_space)}
            {p.sources.length > 0 && ' · 在线安装需 ' + fmtBytes(p.space)}</p>}
          <div className="flex flex-wrap gap-2">
            {!p.installed && <>
              {p.sources.length > 1 && <select aria-label="下载源" value={mirror} onChange={e => setMirror(Number(e.target.value))}>
                {p.sources.map((url, i) => <option key={url} value={i}>{new URL(url).host}</option>)}</select>}
              {p.sources.length > 0 && <Button size="sm" disabled={busy} onClick={() => void act('download', p.id)}>下载 / 续传</Button>}
              <Button size="sm" variant="secondary" disabled={busy} onClick={() => void act('import', p.id)}>离线导入文件夹</Button>
              <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act('clear', p.id)}>清除下载片段</Button>
            </>}
            {p.installed && <>
              <Button size="sm" variant="secondary" disabled={busy} onClick={() => void act('test', p.id)}>预检显卡</Button>
              {(s.current !== p.id || selectedCard !== s.card) &&
                <Button size="sm" disabled={busy || !probeReady} onClick={() => void act('activate', p.id)}>启用并重启</Button>}
              {s.current !== p.id && <Button size="sm" variant="ghost" disabled={busy} onClick={() => void act('remove', p.id)}>卸载加速包</Button>}
            </>}
          </div>
          {!p.installed && <p className="text-xs text-muted">选择同时包含 {p.id}.json 和全部分卷的文件夹。{!p.sources.length && '此版本仅提供离线包。'}</p>}
        </CardBody>
      </Card>;
    })}
    <p className="text-xs text-muted">若启动失败，关闭应用后运行 MiliKara.exe --force-cpu 恢复内置环境。</p>
  </div>;
}
