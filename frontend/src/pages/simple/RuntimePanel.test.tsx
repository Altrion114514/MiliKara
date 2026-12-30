import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { RuntimePanel } from './RuntimePanel';
import { SimpleSettings } from './SimpleSettings';
import { useApp } from '@/store/app';
import { useSimple } from '@/store/simple';

const mockRuntimeRequest = vi.fn();
vi.mock('@/lib/api', async (importOriginal) => {
  const mod = await importOriginal<typeof import('@/lib/api')>();
  return {
    ...mod,
    runtimeRequest: (...args: unknown[]) => mockRuntimeRequest(...args),
  };
});

describe('RuntimePanel', () => {
  beforeEach(() => {
    mockRuntimeRequest.mockReset();
  });

  it('clears transient error after subsequent poll succeeds', async () => {
    vi.useFakeTimers();
    try {
      mockRuntimeRequest
        .mockRejectedValueOnce(new Error('正在等待桌面宿主认证，请稍后重试。'))
        .mockResolvedValue({
          current: 'cpu',
          devices: ['NVIDIA GeForce RTX 4090'],
          card: 0,
          free: 1024 ** 3 * 50,
          overlay: false,
          obsolete: [],
          packs: [],
          operation: { running: false, received: 0, total: 0, cancellable: false, runtime: '' },
        });

      render(<RuntimePanel />);
      await act(async () => {
        await Promise.resolve();
      });
      expect(screen.getByText('正在等待桌面宿主认证，请稍后重试。')).toBeInTheDocument();

      await act(async () => {
        await vi.advanceTimersByTimeAsync(3100);
      });
      expect(screen.queryByText('正在等待桌面宿主认证，请稍后重试。')).toBeNull();
      expect(screen.getByText('当前 · 内置 CPU')).toBeInTheDocument();
    } finally {
      vi.useRealTimers();
    }
  });

  it('renders installed pack, probe card mismatch warning, obsolete cleanup and triggers remove', async () => {
    mockRuntimeRequest.mockResolvedValue({
      current: 'cpu',
      devices: ['NVIDIA GeForce RTX 4090'],
      card: 0,
      free: 1024 ** 3 * 50,
      overlay: true,
      obsolete: ['cuda-a2-old'],
      packs: [
        {
          id: 'cuda-a2-p2',
          vendor: 'cuda',
          size: 3_000_000_000,
          space: 11_000_000_000,
          offline_space: 8_000_000_000,
          sources: [],
          installed: true,
          torch: '2.11.0+cu128',
          driver: 'NVIDIA 570+',
          detected: 'NVIDIA GeForce RTX 4090',
          probe_card: 0,
        },
      ],
      operation: { running: false, received: 0, total: 0, cancellable: false, runtime: '' },
    });
    vi.spyOn(window, 'confirm').mockReturnValue(true);
    const user = userEvent.setup();
    render(<RuntimePanel />);
    expect(await screen.findByText('旧版基础安装包遗留的加速包')).toBeInTheDocument();
    expect(screen.getByText('检测到旧应用覆盖层，已跳过。更新请使用匹配的完整安装包。')).toBeInTheDocument();
    expect(screen.getByText(/算子预检通过（卡 0）/)).toBeInTheDocument();

    const input = screen.getByRole('spinbutton');
    await user.clear(input);
    await user.type(input, '1');
    expect(screen.getByText(/与上次预检（卡 0）不同/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: '清理' }));
    await waitFor(() =>
      expect(mockRuntimeRequest).toHaveBeenCalledWith(
        expect.objectContaining({ op: 'remove', runtime: 'cuda-a2-old' }),
      ),
    );
  });

  it('shows progress and sends cancel for active operation', async () => {
    mockRuntimeRequest.mockResolvedValue({
      current: 'cpu',
      devices: ['NVIDIA GeForce RTX 4090'],
      card: 0,
      free: 1024 ** 3 * 50,
      overlay: false,
      obsolete: [],
      packs: [],
      operation: {
        id: 'op-123',
        runtime: 'cuda-a2-p2',
        running: true,
        phase: '下载',
        received: 1024,
        total: 4096,
        cancellable: true,
      },
    });
    const user = userEvent.setup();
    render(<RuntimePanel />);
    expect(await screen.findByText(/cuda-a2-p2 · 下载/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '取消' }));
    await waitFor(() =>
      expect(mockRuntimeRequest).toHaveBeenCalledWith(
        expect.objectContaining({ op: 'cancel', runtime: 'cuda-a2-p2', operation: 'op-123' }),
      ),
    );
  });

  it('hides 运行环境 tab when runtime_manager is false', () => {
    useApp.setState({
      info: {
        version: '1.3.0',
        desktop: false,
        runtime_manager: false,
        install_mode: 'portable',
        backends: [],
        separation_presets: [],
        separation_available: false,
      } as any,
    });
    useSimple.setState({
      settings: {
        simple: {
          separate: true,
          separation_preset: 'karaoke-roformer',
          separation_device: 'auto',
          calibration: 'manual',
          auto_export: true,
          quality: 'standard',
          karaoke: {} as any,
        },
        ai: { enabled: false, provider: 'claude' },
        check_updates: false,
        hardware_encoding: true,
        export_dir: '',
      } as any,
    });
    render(<SimpleSettings />);
    expect(screen.queryByRole('tab', { name: '运行环境' })).toBeNull();
  });

  it('disables activate when probe is missing, invalidated, or card mismatches', async () => {
    mockRuntimeRequest.mockResolvedValue({
      current: 'cpu',
      devices: ['NVIDIA GeForce RTX 4090'],
      card: 0,
      free: 1024 ** 3 * 50,
      overlay: false,
      obsolete: [],
      packs: [
        {
          id: 'cuda-a2-p3',
          vendor: 'cuda',
          size: 3_000_000_000,
          space: 11_000_000_000,
          offline_space: 8_000_000_000,
          sources: [],
          installed: true,
          torch: '2.11.0+cu128',
          driver: 'NVIDIA 570+',
          detected: '',
          probe_card: null,
          probe_valid: false,
        },
      ],
      operation: { running: false, received: 0, total: 0, cancellable: false, runtime: '' },
    });
    render(<RuntimePanel />);
    const btn = await screen.findByRole('button', { name: '启用并重启' });
    expect(btn).toBeDisabled();
    expect(screen.getByText(/尚未通过预检或上次预检已失效/)).toBeInTheDocument();
  });

  it('shows download button and triggers download when sources are configured', async () => {
    mockRuntimeRequest.mockResolvedValue({
      current: 'cpu',
      devices: ['NVIDIA GeForce RTX 4090'],
      card: 0,
      free: 1024 ** 3 * 50,
      overlay: false,
      obsolete: [],
      packs: [
        {
          id: 'cuda-a2-p3',
          vendor: 'cuda',
          size: 3_000_000_000,
          space: 11_000_000_000,
          offline_space: 8_000_000_000,
          sources: ['https://127.0.0.1:18443/a2-p3/'],
          installed: false,
          torch: '2.11.0+cu128',
          driver: 'NVIDIA 570+',
          detected: '',
        },
      ],
      operation: { running: false, received: 0, total: 0, cancellable: false, runtime: '' },
    });
    const user = userEvent.setup();
    render(<RuntimePanel />);
    const dl = await screen.findByRole('button', { name: '下载 / 续传' });
    await user.click(dl);
    await waitFor(() =>
      expect(mockRuntimeRequest).toHaveBeenCalledWith(
        expect.objectContaining({ op: 'download', runtime: 'cuda-a2-p3', mirror: 0 }),
      ),
    );
  });
});
