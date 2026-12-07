import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  listSlotSteps: vi.fn(),
}));
import { ApiError, listSlotSteps } from '../../services/tribunalApi';
import type { Step } from '../../services/tribunalTypes';
import StageHistory from './StageHistory';

const step = (o: Partial<Step>): Step => ({
  stage: 'writer', attempt: 1, outcome: 'ok', feedback: null, revision_id: null, model: null,
  created_at: '2026-01-01T00:00:00', ...o,
});

beforeEach(() => { vi.resetAllMocks(); });
afterEach(cleanup);

const open = () => userEvent.click(screen.getByRole('button', { name: 'How this question was made' }));

describe('StageHistory', () => {
  it('loads nothing until expanded', async () => {
    vi.mocked(listSlotSteps).mockResolvedValue([]);
    render(<StageHistory pid="p1" n={3} />);
    expect(listSlotSteps).not.toHaveBeenCalled();
    await open();
    expect(listSlotSteps).toHaveBeenCalledWith('p1', 3);
  });

  it('shows one row per step in order with names, attempt, outcome and feedback', async () => {
    vi.mocked(listSlotSteps).mockResolvedValue([
      step({ stage: 'reader', outcome: 'ok', feedback: '4 passages' }),
      step({ stage: 'writer', attempt: 2 }),
      step({ stage: 'codegen', outcome: 'ok' }),
      step({ stage: 'output', outcome: 'released' }),
    ]);
    render(<StageHistory pid="p1" n={1} />);
    await open();
    const rows = await screen.findAllByRole('listitem');
    expect(rows.map((r) => r.textContent)).toEqual([
      expect.stringContaining('Reader'), expect.stringContaining('Writer'),
      expect.stringContaining('Code gen'), expect.stringContaining('Output'),
    ]);
    expect(rows[0].textContent).toContain('4 passages');
    expect(rows[1].textContent).toContain('attempt 2');
    expect(rows[3].textContent).toContain('released');
  });

  it('marks steps that send work back, naming the stage', async () => {
    vi.mocked(listSlotSteps).mockResolvedValue([
      step({ stage: 'structure', outcome: 'fail', feedback: 'no options' }),
      step({ stage: 'review', outcome: 'revise_question', feedback: 'vague' }),
      step({ stage: 'review', outcome: 'fix_verifier' }),
      step({ stage: 'verification', outcome: 'mismatch' }),
      step({ stage: 'review', outcome: 'pass' }),
    ]);
    render(<StageHistory pid="p1" n={1} />);
    await open();
    const rows = await screen.findAllByRole('listitem');
    expect(rows[0].textContent).toContain('Returned to Writer');
    expect(rows[1].textContent).toContain('Returned to Writer');
    expect(rows[2].textContent).toContain('Returned to Code gen');
    expect(within(rows[3]).queryByText(/Returned to/)).toBeNull();
    expect(within(rows[4]).queryByText(/Returned to/)).toBeNull();
  });

  it('shows a failed request through ErrorNotice', async () => {
    vi.mocked(listSlotSteps).mockRejectedValue(new ApiError(404, 'not_found', 'Slot not found', ['detail one']));
    render(<StageHistory pid="p1" n={1} />);
    await open();
    expect((await screen.findByRole('alert')).textContent).toContain('Slot not found');
    expect(screen.getByText('detail one')).toBeTruthy();
  });

  it('refetches on each expand but never twice while one request is in flight', async () => {
    let finish!: (v: Step[]) => void;
    vi.mocked(listSlotSteps).mockReturnValueOnce(new Promise((r) => { finish = r; })).mockResolvedValue([]);
    render(<StageHistory pid="p1" n={1} />);
    await open();
    await open();
    await open();
    expect(listSlotSteps).toHaveBeenCalledTimes(1);
    finish([]);
    expect(await screen.findByText('No stages recorded yet.')).toBeTruthy();
    await open();
    await open();
    await vi.waitFor(() => expect(listSlotSteps).toHaveBeenCalledTimes(2));
  });

  it('shows line placeholders while the history loads', async () => {
    vi.mocked(listSlotSteps).mockReturnValue(new Promise(() => {}));
    const { container } = render(<StageHistory pid="p1" n={1} />);
    await open();
    expect(screen.getByText('Loading stage history')).toBeTruthy();
    expect(container.querySelectorAll('.skeleton')).toHaveLength(3);
  });

  it('drops the line placeholders when the history fails', async () => {
    vi.mocked(listSlotSteps).mockRejectedValue(new ApiError(500, 'boom', 'History failed', []));
    render(<StageHistory pid="p1" n={1} />);
    await open();
    expect(await screen.findByText('History failed')).toBeTruthy();
    expect(screen.queryByText('Loading stage history')).toBeNull();
  });
});
