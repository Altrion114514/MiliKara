// 音高曲线 / 音名叠加层的外观面板：参数在样式的 pitch 小节里，随样式自动保存。

import type { KaraokePitch, KaraokeStyle } from '@/lib/types';
import { PITCH_DEFAULTS, pitchBox } from '@/lib/types';
import { Button, Segmented, SliderField, Switch } from '@/components/ui';
import { ColorField } from './StylePanel';

export function PitchPanel({ style, onChange }: {
  style: KaraokeStyle; onChange: (next: KaraokeStyle) => void;
}) {
  const pitch: KaraokePitch = { ...PITCH_DEFAULTS, ...style.pitch };
  const patch = (fn: (p: KaraokePitch) => void) => {
    const next = structuredClone(style);
    next.pitch = { ...PITCH_DEFAULTS, ...next.pitch };
    fn(next.pitch!);
    onChange(next);
  };
  const box = pitchBox(pitch);
  const customBox = pitch.box_x_pct !== null || pitch.box_y_pct !== null
    || pitch.box_h_pct !== null || pitch.box_w_pct !== 92;
  const resetBox = () => patch((p) => {
    p.position = 'top';
    p.position_x = 'left';
    p.height_pct = 100;
    p.box_x_pct = null;
    p.box_y_pct = null;
    p.box_w_pct = 92;
    p.box_h_pct = null;
  });
  const anchorX: 'left' | 'center' | 'right' | 'custom' = pitch.box_x_pct === null
    ? pitch.position_x
    : Math.abs(box.x - 4) < 0.75 ? 'left'
      : Math.abs(box.x - (100 - 4 - box.w)) < 0.75 ? 'right'
        : Math.abs(box.x - (100 - box.w) / 2) < 0.75 ? 'center' : 'custom';
  const anchorY: 'top' | 'center' | 'bottom' | 'custom' = pitch.box_y_pct === null
    ? pitch.position
    : Math.abs(box.y - 3.5) < 0.75 ? 'top'
      : Math.abs(box.y - (100 - 3.5 - box.h)) < 0.75 ? 'bottom'
        : Math.abs(box.y - (100 - box.h) / 2) < 0.75 ? 'center' : 'custom';

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between gap-3">
        <div>
          <div className="text-[13px] font-medium">显示音高曲线和音名</div>
          <div className="text-xs text-subtle">叠加到预览和生成的视频（不含 ASS 下载）</div>
        </div>
        <Switch checked={pitch.enabled} onChange={(v) => patch((p) => { p.enabled = v; })} ariaLabel="显示音高曲线和音名" />
      </div>

      <div className="space-y-1.5">
        <div className="text-[13px] font-medium">曲线显示方式</div>
        <Segmented size="sm" label="曲线显示方式" value={pitch.mode} onChange={(v) => patch((p) => { p.mode = v; })}
          options={[
            { value: 'line', label: '当前歌词' },
            { value: 'scroll', label: '流动' },
            { value: 'full', label: '全曲' },
          ]} />
        <div className="text-xs text-subtle">
          {pitch.mode === 'line' && '只显示正在唱的这一句歌词的音高，曲线铺满整个面板。'}
          {pitch.mode === 'scroll' && '固定播放头，音高曲线随播放向前流动，能看到前后几句。'}
          {pitch.mode === 'full' && '整首歌的音高压缩进面板；长歌会比较密集。'}
        </div>
      </div>
      {pitch.mode === 'scroll' && (
        <SliderField name="滚动时长" label={<span className="text-muted">滚动时长</span>}
          value={Math.round(pitch.window_ms / 100) / 10}
          min={3} max={20} step={0.5} unit="s"
          onChange={(v) => patch((p) => { p.window_ms = Math.round(v * 1000); })} />
      )}

      <div className="space-y-2.5">
        <div className="flex items-center justify-between gap-2">
          <div className="text-[13px] font-medium">面板位置</div>
          {customBox && <Button size="xs" variant="ghost" onClick={resetBox}>重置位置和大小</Button>}
        </div>
        <div className="space-y-1">
          <div className="text-xs text-muted">左右</div>
          <Segmented<string> size="sm" label="左右位置" value={anchorX}
            onChange={(v) => patch((p) => { p.position_x = v as 'left' | 'center' | 'right'; p.box_x_pct = null; })}
            options={[
              { value: 'left', label: '靠左' },
              { value: 'center', label: '左右居中' },
              { value: 'right', label: '靠右' },
            ]} />
        </div>
        <div className="space-y-1">
          <div className="text-xs text-muted">上下</div>
          <Segmented<string> size="sm" label="上下位置" value={anchorY}
            onChange={(v) => patch((p) => { p.position = v as 'top' | 'center' | 'bottom'; p.box_y_pct = null; })}
            options={[
              { value: 'top', label: '顶部' },
              { value: 'center', label: '上下居中' },
              { value: 'bottom', label: '底部' },
            ]} />
        </div>
        <div className="text-xs text-subtle">左右居中和上下居中可以分别设置；也可以在预览画面上直接拖动音高框移动、拖右下角调整大小。</div>
      </div>
      <SliderField name="面板宽度" label={<span className="text-muted">面板宽度</span>}
        value={Math.round(box.w)} min={20} max={100} step={1} unit="%"
        onChange={(v) => patch((p) => {
          p.box_w_pct = v;
          if (p.box_x_pct !== null) p.box_x_pct = Math.max(0, Math.min(p.box_x_pct, 100 - v));
        })} />
      <SliderField name="面板高度" label={<span className="text-muted">面板高度</span>}
        value={Math.round(box.h)} min={8} max={60} step={1} unit="%"
        onChange={(v) => patch((p) => {
          p.box_h_pct = v;
          if (p.box_y_pct !== null) p.box_y_pct = Math.max(0, Math.min(p.box_y_pct, 100 - v));
        })} />
      <SliderField name="水平位置" label={<span className="text-muted">水平位置</span>}
        value={Math.round(box.x)} min={0} max={Math.max(0, Math.round(100 - box.w))} step={1} unit="%"
        onChange={(v) => patch((p) => { p.box_x_pct = v; })} />
      <SliderField name="垂直位置" label={<span className="text-muted">垂直位置</span>}
        value={Math.round(box.y)} min={0} max={Math.max(0, Math.round(100 - box.h))} step={1} unit="%"
        onChange={(v) => patch((p) => { p.box_y_pct = v; })} />

      <div className="flex flex-wrap gap-3">
        <ColorField label="曲线颜色" value={pitch.curve_color} onChange={(v) => patch((p) => { p.curve_color = v; })} />
        <ColorField label="音名颜色" value={pitch.note_color} onChange={(v) => patch((p) => { p.note_color = v; })} />
      </div>
      <SliderField name="音名字号" label={<span className="text-muted">音名字号</span>} value={pitch.note_size_pct}
        min={50} max={200} step={5} unit="%" onChange={(v) => patch((p) => { p.note_size_pct = v; })} />
      <SliderField name="曲线粗细" label={<span className="text-muted">曲线粗细</span>} value={pitch.curve_width}
        min={1} max={12} step={0.5} unit="px" onChange={(v) => patch((p) => { p.curve_width = v; })} />
      <SliderField name="面板不透明度" label={<span className="text-muted">面板不透明度</span>} value={pitch.opacity}
        min={0} max={100} step={5} unit="%" onChange={(v) => patch((p) => { p.opacity = v; })} />
      <div className="space-y-2">
        <Switch checked={pitch.show_grid} onChange={(v) => patch((p) => { p.show_grid = v; })} label="八度刻度线和 C 标记" />
        <Switch checked={pitch.show_hz} onChange={(v) => patch((p) => { p.show_hz = v; })} label="音名旁显示频率（Hz）" />
      </div>
      <p className="text-xs text-subtle">
        优先分析当前有效的人声分轨；没有时改用原曲并提示。圆角半透明面板，音名字号随面板大小和字号滑杆一起缩放；
        和声或伴奏可能造成音高误判。
      </p>
    </div>
  );
}
