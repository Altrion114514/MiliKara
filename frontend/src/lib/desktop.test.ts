import { afterEach, describe, expect, it, vi } from 'vitest';
import { downloadFile, isDesktopMode, setDesktopMode } from './api';
import { updateHowTo } from '@/components/shell/UpdateBadge';

describe('desktop mode integration', () => {
  afterEach(() => {
    setDesktopMode(false);
    vi.restoreAllMocks();
  });

  it('routes downloadFile through POST /api/desktop/save when desktop mode is active', async () => {
    setDesktopMode(true);
    expect(isDesktopMode()).toBe(true);

    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ saved: true, path: '/Users/demo/Downloads/song.mp4', filename: 'song.mp4' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const res = await downloadFile('/api/projects/p1/exports/song.mp4', { big: true, filename: 'song.mp4' });
    expect(res).toEqual({ saved: true, path: '/Users/demo/Downloads/song.mp4', filename: 'song.mp4' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [calledUrl, init] = fetchMock.mock.calls[0];
    expect(calledUrl).toBe('/api/desktop/save');
    expect(init?.method).toBe('POST');
    expect((init?.headers as Record<string, string>)['X-MiliKara-Desktop']).toBe('1');
    expect(JSON.parse(String(init?.body))).toEqual({
      url: '/api/projects/p1/exports/song.mp4',
      filename: 'song.mp4',
    });
  });

  it('formats update instructions appropriately for installed, portable and source modes', () => {
    expect(updateHowTo({ in_app_update: true, portable: false })).toContain('一键增量更新');
    expect(updateHowTo({ in_app_update: false, portable: true, updater: '更新.command' })).toContain('更新.command');
    expect(updateHowTo({ in_app_update: false, portable: false })).toContain('git pull');
  });
});
