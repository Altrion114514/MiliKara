import { fireEvent, screen, waitFor } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { mockApi, renderUI, seedStore } from '@/test/helpers';
import { Topbar } from './Topbar';

describe('Log → 终端日志', () => {
  it('shows the console lines the service terminal shows, then only new ones', async () => {
    seedStore('input');
    let since: string | null = null;
    mockApi({
      'GET /api/logs': (call) => {
        since = new URL(call.url, 'http://x').searchParams.get('since');
        if (since === null) {
          return { lines: [{ n: 1, text: '23:50:01 [对齐] 开始 job_1' }, { n: 2, text: 'Traceback (most recent call last):' }],
            next: 2, earliest: 1, missed: false };
        }
        return { lines: [], next: Number(since), earliest: 1, missed: false };
      },
    });
    renderUI(<Topbar />);
    fireEvent.click(screen.getByRole('button', { name: '运行日志与进度' }));
    fireEvent.click(await screen.findByRole('radio', { name: '终端日志' }));

    await waitFor(() => expect(screen.getByText(/\[对齐\] 开始 job_1/)).toBeInTheDocument());
    expect(screen.getByText('Traceback (most recent call last):')).toBeInTheDocument();
    expect(since).toBeNull();  // the first read takes the newest lines
    await waitFor(() => expect(since).toBe('2'), { timeout: 3000 });  // then the poll asks for newer ones
  });
});
