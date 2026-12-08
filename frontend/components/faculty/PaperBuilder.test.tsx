import { cleanup, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  options: vi.fn(),
  listTemplates: vi.fn(),
  listTopics: vi.fn(),
  listDocuments: vi.fn(),
  createPaper: vi.fn(),
  createTemplate: vi.fn(),
}));
import { ApiError, createPaper, listDocuments, listTemplates, listTopics, options } from '../../services/tribunalApi';
import PaperBuilder from './PaperBuilder';

const doc = (id: string, status: string) => ({
  id, filename: `${id}.pdf`, status, error: null, page_count: 1, created_at: '', ready_at: null,
  searchable_seconds: null, excluded_pages: [],
});

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(options).mockResolvedValue({ question_types: [], bloom_levels: [], difficulty_levels: [], default_ocr_languages: [] });
  vi.mocked(listTemplates).mockResolvedValue([{ id: 'tp1', name: 'Mid', version: 2, spec: { sections: [], total_marks: 10 } }]);
  vi.mocked(listTopics).mockResolvedValue([
    { id: 'tc1', title: 'Alpha', document_id: null, page_start: null, page_end: null, source: 'faculty', hidden: false },
    { id: 'tc2', title: 'Beta', document_id: null, page_start: null, page_end: null, source: 'faculty', hidden: false },
  ]);
  vi.mocked(listDocuments).mockResolvedValue([doc('d1', 'ready'), doc('d2', 'processing'), doc('d3', 'ready')] as never);
});
afterEach(cleanup);

async function ready() {
  await screen.findByRole('checkbox', { name: 'Alpha' });
  await screen.findByRole('option', { name: 'Mid (version 2)' });
}

describe('PaperBuilder', () => {
  it('offers only ready books, all checked, and sends the choices', async () => {
    vi.mocked(createPaper).mockResolvedValue({ paper_id: 'p9', job_id: 'j' });
    const onCreated = vi.fn();
    render(<PaperBuilder sid="s1" onCreated={onCreated} />);
    await ready();
    expect(screen.queryByRole('checkbox', { name: 'd2.pdf' })).toBeNull();
    expect((screen.getByRole('checkbox', { name: 'd1.pdf' }) as HTMLInputElement).checked).toBe(true);
    await userEvent.click(screen.getByRole('checkbox', { name: 'd3.pdf' }));
    await userEvent.click(screen.getByRole('checkbox', { name: 'Beta' }));
    await userEvent.type(screen.getByLabelText('Paper title'), 'Exam 1');
    await userEvent.click(screen.getByRole('button', { name: 'Generate paper' }));
    expect(createPaper).toHaveBeenCalledWith({
      subject_id: 's1', template_id: 'tp1', topic_ids: ['tc2'], document_ids: ['d1'], title: 'Exam 1',
    });
    await vi.waitFor(() => expect(onCreated).toHaveBeenCalledWith('p9'));
  });

  it('shows each detail of a 422 and stays usable', async () => {
    vi.mocked(createPaper).mockRejectedValue(new ApiError(422, 'bad', 'Cannot build paper', ['no topics', 'section A: parts']));
    render(<PaperBuilder sid="s1" onCreated={vi.fn()} />);
    await ready();
    await userEvent.type(screen.getByLabelText('Paper title'), 'Exam 1');
    await userEvent.click(screen.getByRole('button', { name: 'Generate paper' }));
    expect(await screen.findByText('Cannot build paper')).toBeTruthy();
    expect(screen.getByText('no topics')).toBeTruthy();
    expect(screen.getByText('section A: parts')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Generate paper' }) as HTMLButtonElement).disabled).toBe(false);
  });

  it('sends the exam title when one is given', async () => {
    vi.mocked(createPaper).mockResolvedValue({ paper_id: 'p9', job_id: 'j' });
    render(<PaperBuilder sid="s1" onCreated={vi.fn()} />);
    await ready();
    await userEvent.type(screen.getByLabelText('Paper title'), 'Exam 1');
    await userEvent.type(screen.getByLabelText('Exam title'), '  Mid-semester examination  ');
    await userEvent.click(screen.getByRole('button', { name: 'Generate paper' }));
    expect(vi.mocked(createPaper).mock.calls[0][0].exam_title).toBe('Mid-semester examination');
  });
});
