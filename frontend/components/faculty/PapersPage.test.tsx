import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  options: vi.fn(),
  listPapers: vi.fn(),
  listTemplates: vi.fn(),
  listTopics: vi.fn(),
  listDocuments: vi.fn(),
  createPaper: vi.fn(),
}));
import { ApiError, createPaper, listDocuments, listPapers, listTemplates, listTopics, options } from '../../services/tribunalApi';
import PapersPage from './PapersPage';

beforeEach(() => {
  vi.resetAllMocks();
  window.location.hash = '';
  vi.mocked(options).mockResolvedValue({ question_types: [], bloom_levels: [], difficulty_levels: [], default_ocr_languages: [] });
  vi.mocked(listTemplates).mockResolvedValue([{ id: 'tp1', name: 'Mid', version: 2, spec: { sections: [], total_marks: 10 } }]);
  vi.mocked(listTopics).mockResolvedValue([]);
  vi.mocked(listDocuments).mockResolvedValue([]);
});
afterEach(cleanup);

describe('PapersPage', () => {
  it('lists papers with links, status, template and version', async () => {
    vi.mocked(listPapers).mockResolvedValue([
      { id: 'p1', title: 'Exam 1', status: 'drafted', created_at: '2026-01-02T03:04:05Z', template: { name: 'Mid', version: 2 } },
    ]);
    render(<PapersPage sid="s1" />);
    const link = await screen.findByRole('link', { name: 'Exam 1' });
    expect(link.getAttribute('href')).toBe('#/papers/p1');
    expect(screen.getByText('Drafted')).toBeTruthy();
    expect(screen.getByText('Mid, version 2')).toBeTruthy();
  });

  it('shows a list error', async () => {
    vi.mocked(listPapers).mockRejectedValue(new ApiError(500, 'x', 'Server broke', ['why']));
    render(<PapersPage sid="s1" />);
    expect(await screen.findByText('Server broke')).toBeTruthy();
    expect(screen.getByText('why')).toBeTruthy();
  });

  it('opens the builder and navigates to the new paper', async () => {
    vi.mocked(listPapers).mockResolvedValue([]);
    vi.mocked(createPaper).mockResolvedValue({ paper_id: 'p7', job_id: 'j' });
    render(<PapersPage sid="s1" />);
    await userEvent.click(await screen.findByRole('button', { name: 'New paper' }));
    await screen.findByRole('option', { name: 'Mid (version 2)' });
    await userEvent.type(screen.getByLabelText('Paper title'), 'T');
    await userEvent.click(screen.getByRole('button', { name: 'Generate paper' }));
    await vi.waitFor(() => expect(window.location.hash).toBe('#/papers/p7'));
  });

  it('says what to do with no papers', async () => {
    vi.mocked(listPapers).mockResolvedValue([]);
    render(<PapersPage sid="s1" />);
    expect(await screen.findByText('No papers yet. Build one to start.')).toBeTruthy();
  });

  it('shows placeholder rows while loading and removes them on an error', async () => {
    vi.mocked(listPapers).mockReturnValue(new Promise(() => {}));
    const { container } = render(<PapersPage sid="s1" />);
    expect(screen.getByText('Loading papers')).toBeTruthy();
    expect(container.querySelectorAll('.skeleton')).toHaveLength(3);
    expect(screen.queryByText(/No papers yet/)).toBeNull();
    cleanup();
    vi.mocked(listPapers).mockRejectedValue(new ApiError(500, 'boom', 'Papers failed', []));
    render(<PapersPage sid="s1" />);
    expect(await screen.findByText('Papers failed')).toBeTruthy();
    expect(screen.queryByText('Loading papers')).toBeNull();
  });

  it('shows its placeholder rows below the column headings', () => {
    vi.mocked(listPapers).mockReturnValue(new Promise(() => {}));
    render(<PapersPage sid="s1" />);
    const table = screen.getByRole('table');
    const status = screen.getByText('Loading papers');
    expect(table.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('tints a paper row on hover', async () => {
    vi.mocked(listPapers).mockResolvedValue([{ id: 'p1', title: 'Mid', status: 'drafted', created_at: '2026-01-01T00:00:00Z', template: { name: 't', version: 1 } }]);
    render(<PapersPage sid="s1" />);
    expect((await screen.findByText('Mid')).closest('tr')!.className).toMatch(/hover:bg-warm-50/);
  });
});
