import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Dashboard } from '../../services/tribunalTypes';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  getDashboard: vi.fn(),
  createSubject: vi.fn(),
}));
import { ApiError, createSubject, getDashboard } from '../../services/tribunalApi';
import DashboardPage from './DashboardPage';

const dash = (o: Partial<Dashboard> = {}): Dashboard => ({
  user: { email: 'me@x.y', is_admin: false },
  counts: { subjects: 2, documents: 3, papers: 5, awaiting_approval: 2 },
  recent_papers: [{ id: 'p1', title: 'Unit test', subject_id: 's1', subject_name: 'Physics', status: 'drafted',
    created_at: new Date().toISOString(), questions: 5, approved: 3 }],
  subjects: [
    { id: 's1', name: 'Physics', role: 'owner', documents: 3, topics: 8, papers: 5 },
    { id: 's2', name: 'History', role: 'member', documents: 0, topics: 0, papers: 0 },
  ],
  ...o,
});
const tile = (label: string) => screen.getByText(label).parentElement!;

beforeEach(() => vi.resetAllMocks());
afterEach(cleanup);

describe('DashboardPage', () => {
  it('shows the counts, recent papers and subjects', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash());
    render(<DashboardPage />);
    expect(await screen.findByText('Welcome back')).toBeTruthy();
    expect(within(tile('Subjects')).getByText('2')).toBeTruthy();
    expect(within(tile('Documents')).getByText('3')).toBeTruthy();
    expect(within(tile('Papers')).getByText('5')).toBeTruthy();
    expect(within(tile('Waiting for approval')).getByText('2')).toBeTruthy();
    const row = screen.getByRole('link', { name: /Unit test/ });
    expect(row.getAttribute('href')).toBe('#/papers/p1');
    for (const text of ['Physics', 'Drafted', '3 of 5 approved', 'just now']) expect(within(row).getByText(text)).toBeTruthy();
    const card = screen.getByRole('link', { name: /3 documents/ });
    expect(card.getAttribute('href')).toBe('#/subjects/s1/library');
    for (const text of ['8 topics', '5 papers']) expect(within(card).getByText(text)).toBeTruthy();
    expect(within(screen.getByRole('link', { name: /History/ })).getByText('No documents yet')).toBeTruthy();
  });

  it('says what to do when there is nothing yet', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash({
      counts: { subjects: 0, documents: 0, papers: 0, awaiting_approval: 0 }, recent_papers: [], subjects: [] }));
    render(<DashboardPage />);
    expect(await screen.findByText('No papers yet. Open a subject to build one.')).toBeTruthy();
    expect(screen.getByText('No subjects yet. Create one to start.')).toBeTruthy();
  });

  it('hides approval progress before a paper is drafted', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash({ recent_papers: [{ id: 'p2', title: 'Quiz', subject_id: 's1',
      subject_name: 'Physics', status: 'queued', created_at: new Date().toISOString(), questions: 5, approved: 0 }] }));
    render(<DashboardPage />);
    const row = await screen.findByRole('link', { name: /Quiz/ });
    expect(within(row).getByText('Queued')).toBeTruthy();
    expect(within(row).queryByText(/approved/)).toBeNull();
  });

  it('shows the server error and no tiles', async () => {
    vi.mocked(getDashboard).mockRejectedValue(new ApiError(500, 'boom', 'Dashboard failed', ['db down']));
    render(<DashboardPage />);
    expect(await screen.findByText('Dashboard failed')).toBeTruthy();
    expect(screen.getByText('db down')).toBeTruthy();
    expect(screen.queryByText('Waiting for approval')).toBeNull();
  });

  it('creates a subject and refreshes the counts', async () => {
    const after = dash({ counts: { subjects: 3, documents: 3, papers: 5, awaiting_approval: 2 },
      subjects: [...dash().subjects, { id: 's3', name: 'Biology', role: 'owner', documents: 0, topics: 0, papers: 0 }] });
    vi.mocked(getDashboard).mockResolvedValueOnce(dash()).mockResolvedValueOnce(after);
    vi.mocked(createSubject).mockResolvedValue({ id: 's3', name: 'Biology', role: 'owner' });
    render(<DashboardPage />);
    await userEvent.type(await screen.findByLabelText('Subject name'), 'Biology');
    await userEvent.click(screen.getByRole('button', { name: 'Create subject' }));
    expect(createSubject).toHaveBeenCalledWith('Biology');
    expect(await screen.findByRole('link', { name: /Biology/ })).toBeTruthy();
    expect(within(tile('Subjects')).getByText('3')).toBeTruthy();
    expect((screen.getByLabelText('Subject name') as HTMLInputElement).value).toBe('');
  });

  it('announces that it is loading', () => {
    vi.mocked(getDashboard).mockReturnValue(new Promise(() => {}));
    render(<DashboardPage />);
    expect(screen.getByRole('status').textContent).toBe('Loading dashboard');
  });

  it('shows shaped placeholders while loading and removes them on an error', async () => {
    vi.mocked(getDashboard).mockReturnValue(new Promise(() => {}));
    const { container } = render(<DashboardPage />);
    expect(screen.getByText('Loading dashboard').closest('[role="status"]')).toBeTruthy();
    expect(container.querySelectorAll('.skeleton').length).toBeGreaterThanOrEqual(9);
    cleanup();
    vi.mocked(getDashboard).mockRejectedValue(new ApiError(500, 'boom', 'Dashboard failed', []));
    render(<DashboardPage />);
    expect(await screen.findByText('Dashboard failed')).toBeTruthy();
    expect(screen.queryByText('Loading dashboard')).toBeNull();
  });

  it('creates a subject only once while saving', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash());
    vi.mocked(createSubject).mockReturnValue(new Promise(() => {}));
    render(<DashboardPage />);
    await userEvent.type(await screen.findByLabelText('Subject name'), 'Biology');
    await userEvent.click(screen.getByRole('button', { name: 'Create subject' }));
    const busy = await screen.findByRole('button', { name: 'Creating...' }) as HTMLButtonElement;
    expect(busy.disabled).toBe(true);
    await userEvent.click(busy);
    expect(createSubject).toHaveBeenCalledTimes(1);
  });

  it('brings recent papers and subject cards in one after another', async () => {
    vi.mocked(getDashboard).mockResolvedValue(dash());
    render(<DashboardPage />);
    const paperRow = (await screen.findByRole('link', { name: /Unit test/ })).closest('li')!;
    const cards = screen.getAllByRole('link', { name: /documents|No documents yet/ }).map((a) => a.closest('li')!);
    for (const li of [paperRow, ...cards]) expect(li.className).toMatch(/motion-safe:animate-rise/);
    expect(cards.map((li) => li.style.animationDelay)).toEqual(['0ms', '40ms']);
  });

  it('caps the stagger so long lists appear quickly', async () => {
    const many = Array.from({ length: 25 }, (_, i) => ({ id: `s${i}`, name: `Subject ${i}`, role: 'owner', documents: 1, topics: 0, papers: 0 }));
    vi.mocked(getDashboard).mockResolvedValue(dash({ subjects: many }));
    render(<DashboardPage />);
    const last = (await screen.findByRole('link', { name: /Subject 24/ })).closest('li')!;
    expect(last.style.animationDelay).toBe('320ms');
  });
});
