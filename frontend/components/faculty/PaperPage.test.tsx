import { act, cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  options: vi.fn(),
  getPaper: vi.fn(),
  regenerateSlot: vi.fn(),
  editSlot: vi.fn(),
  approveSlot: vi.fn(),
  exportPdf: vi.fn(),
  exportJson: vi.fn(),
  getPassage: vi.fn(),
  fetchDocumentPdf: vi.fn(),
  getDocument: vi.fn(),
  fetchPageImage: vi.fn(),
}));
import {
  ApiError, approveSlot, editSlot, exportJson, exportPdf, fetchDocumentPdf, fetchPageImage, getDocument, getPaper, getPassage, options, regenerateSlot,
} from '../../services/tribunalApi';
import type { Paper, Revision, RevisionContent, Slot, Verification } from '../../services/tribunalTypes';
import PaperPage from './PaperPage';
import { ViewerProvider } from './PageViewer';

const content = (o: Partial<RevisionContent> = {}): RevisionContent => ({
  question: 'What is X?', answer: 'Y', rubric: [{ criterion: 'Names Y', marks: 2 }], citations: ['ps1'],
  options: null, correct_option: null, ...o,
});
const rev = (o: Partial<Revision> = {}): Revision => ({
  id: 'r1', number: 1, author: 'model', content: content(), review: null, model: null, prompt_version: null,
  approved_by: null, approved_at: null, ...o,
});
const slot = (o: Partial<Slot> = {}): Slot => ({
  id: 's1', number: 1, section: 'A', question_type: 'long_answer', marks: 2, difficulty: 'easy', parts: null,
  topic_title: 'T', status: 'drafted',
  status_detail: null, revision: rev(), citations: [{ passage_id: 'ps1', document_id: 'd1', page_number: 7, url: '/p' }], ...o,
});
const paper = (slots: Slot[], o: Partial<Paper> = {}): Paper => ({
  id: 'p1', title: 'Exam 1', status: 'drafted', error: null, subject_id: 's', template: { id: 't', name: 'Mid', version: 1 },
  config_snapshot_id: 'c', document_ids: ['d1'], tokens_used: 0, total_marks: 2,
  timings: { first_question_seconds: 4, total_seconds: 20 }, slots, ...o,
});

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(options).mockResolvedValue({
    question_types: [{ key: 'long_answer', label: 'Long answer' }, { key: 'mcq', label: 'Multiple choice' },
      { key: 'numerical', label: 'Numerical' }],
    bloom_levels: [], difficulty_levels: [{ key: 'easy', label: 'Easy' }, { key: 'hard', label: 'Hard' }],
    default_ocr_languages: [],
  });
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('PaperPage', () => {
  it('shows header with timings and a card per slot', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot(), slot({ id: 's2', number: 2 })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Exam 1')).toBeTruthy();
    expect(screen.getByText('First question after 4 s')).toBeTruthy();
    expect(screen.getByText('Total 20 s')).toBeTruthy();
    expect(screen.getAllByRole('article')).toHaveLength(2);
    expect(screen.getAllByText('What is X?')).toHaveLength(2);
    expect(screen.getAllByText('Long answer').length).toBeGreaterThan(0);
  });

  it("shows the paper's total marks", async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()], { total_marks: 7 }));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('7 marks')).toBeTruthy();
  });
  it('shows an evidence-gap slot with its detail, the hint and only Regenerate', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'evidence_gap', status_detail: 'No passages found', revision: null, citations: [] })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const c = await screen.findByRole('article');
    expect(within(c).getByText('No passages found')).toBeTruthy();
    expect(within(c).getByText('Add a book that covers this topic, or choose another topic.')).toBeTruthy();
    expect(within(c).getAllByRole('button').map((b) => b.textContent)).toEqual(['How this question was made', 'Regenerate']);
  });

  it('disables Regenerate while running', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'running', revision: null })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const b = await screen.findByRole('button', { name: 'Regenerate' }) as HTMLButtonElement;
    expect(b.disabled).toBe(true);
  });

  it('shows the reviewer verdict when a dispute was escalated', async () => {
    const review = { verdict: 'faculty_review' as const, disputed: { verdict: 'revise', reasons: ['Answer unsupported'], model: 'm' } };
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'needs_review', revision: rev({ review }) })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText(/Reviewer verdict: revise/)).toBeTruthy();
    expect(screen.getByText('Answer unsupported')).toBeTruthy();
  });

  it('shows verification from content and falls back to the review record', async () => {
    const v = (status: Verification['status'], detail: string, expression?: string): Verification => ({ status, detail, expression });
    vi.mocked(getPaper).mockResolvedValue(paper([
      slot({ question_type: 'numerical', revision: rev({ content: content({ verification: v('pass', 'Matches', '2 + 3') }) }) }),
      slot({ id: 's2', number: 2, question_type: 'numerical', status: 'needs_review',
        revision: rev({ id: 'r2', review: { verification: v('unsupported', 'Cannot parse') } }) }),
    ]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await screen.findByText('Arithmetic check: pass');
    expect(screen.getByText('Matches')).toBeTruthy();
    expect(screen.getByText('Expression: 2 + 3')).toBeTruthy();
    expect(screen.getByText('Arithmetic check: unsupported')).toBeTruthy();
    expect(screen.getByText('Cannot parse')).toBeTruthy();
  });

  it('approve sends the shown revision id and reloads', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ revision: rev({ id: 'rev-9' }) })]));
    vi.mocked(approveSlot).mockResolvedValue({ slot_id: 's1', number: 1, status: 'approved', revision: rev() });
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Approve' }));
    expect(approveSlot).toHaveBeenCalledWith('p1', 1, 'rev-9');
    await vi.waitFor(() => expect(getPaper).toHaveBeenCalledTimes(2));
  });

  it('explains a 409 on approve, reloads and shows the new revision unapproved', async () => {
    vi.mocked(getPaper)
      .mockResolvedValueOnce(paper([slot()]))
      .mockResolvedValue(paper([slot({ revision: rev({ id: 'r2', content: content({ question: 'Edited by someone else' }) }) })]));
    vi.mocked(approveSlot).mockRejectedValue(new ApiError(409, 'conflict', 'revision is not current'));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Approve' }));
    expect(await screen.findByText('This question changed since you opened it. The current version is shown below.')).toBeTruthy();
    expect(await screen.findByText('Edited by someone else')).toBeTruthy();
    expect(getPaper).toHaveBeenCalledTimes(2);
    expect(screen.getByRole('button', { name: 'Approve' })).toBeTruthy();
  });

  it('regenerates a slot', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(regenerateSlot).mockResolvedValue({ job_id: 'j' });
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Regenerate' }));
    expect(regenerateSlot).toHaveBeenCalledWith('p1', 1);
  });

  it('lists MCQ options plainly and names the correct one with the answer, not in the question', async () => {
    const mcq = content({ options: ['Write update', 'Write invalidate'], correct_option: 1 });
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ question_type: 'mcq', revision: rev({ content: mcq }) })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const items = (await screen.findAllByRole('listitem')).map((li) => li.textContent);
    expect(items).toContain('Write invalidate');
    expect(screen.queryByText(/\(correct\)/)).toBeNull();
    expect(screen.getByText('B. Write invalidate')).toBeTruthy();
  });

  it('edits an MCQ and sends options and correct_option without verification', async () => {
    const mcq = content({ options: ['a', 'b'], correct_option: 0, verification: { status: 'pass', detail: 'ok' } });
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ question_type: 'mcq', revision: rev({ content: mcq }) })]));
    vi.mocked(editSlot).mockResolvedValue(rev());
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    const opt = screen.getByLabelText('Option 2');
    await userEvent.clear(opt);
    await userEvent.type(opt, 'bb');
    await userEvent.click(screen.getByRole('button', { name: 'Add option' }));
    await userEvent.type(screen.getByLabelText('Option 3'), 'c');
    await userEvent.click(screen.getByLabelText('Correct option 3'));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(editSlot).toHaveBeenCalledTimes(1);
    const sent = vi.mocked(editSlot).mock.calls[0][2];
    expect(vi.mocked(editSlot).mock.calls[0].slice(0, 2)).toEqual(['p1', 1]);
    expect(sent.options).toEqual(['a', 'bb', 'c']);
    expect(sent.correct_option).toBe(2);
    expect(sent.citations).toEqual(['ps1']);
    expect('verification' in sent).toBe(false);
  });

  it('keeps typed text and shows each detail after a 422', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(editSlot).mockRejectedValue(new ApiError(422, 'invalid', 'Edit rejected', ['question is blank', 'rubric marks do not add up']));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    const q = screen.getByLabelText('Question');
    await userEvent.clear(q);
    await userEvent.type(q, 'my typed text');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(await screen.findByText('Edit rejected')).toBeTruthy();
    expect(screen.getByText('question is blank')).toBeTruthy();
    expect(screen.getByText('rubric marks do not add up')).toBeTruthy();
    expect((screen.getByLabelText('Question') as HTMLTextAreaElement).value).toBe('my typed text');
  });

  it('shows parts and edits every part, keeping labels, with a part error beside the part', async () => {
    const parts = [
      { label: '(a)', question: 'Part A q', answer: 'A', rubric: [{ criterion: 'c', marks: 1 }], citations: ['ps1'], options: null, correct_option: null },
      { label: '(b)', question: 'Part B q', answer: 'B', rubric: [], citations: [], options: ['x', 'y'], correct_option: 1 },
    ];
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ revision: rev({ content: content({ question: 'The stem', parts }) }) })]));
    vi.mocked(editSlot).mockRejectedValue(new ApiError(422, 'invalid', 'Edit rejected', ['part (b) has a blank answer']));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('The stem')).toBeTruthy();
    expect(screen.getByText('Part A q')).toBeTruthy();
    expect(screen.getByText('Part B q')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const qb = screen.getByLabelText('Part (b) question');
    await userEvent.clear(qb);
    await userEvent.type(qb, 'new b');
    await userEvent.click(screen.getByLabelText('Part (b) correct option 1'));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    const sent = vi.mocked(editSlot).mock.calls[0][2];
    expect(sent.parts!.map((p) => p.label)).toEqual(['(a)', '(b)']);
    expect(sent.parts![1].question).toBe('new b');
    expect(sent.parts![1].correct_option).toBe(0);
    expect(sent.parts![0].citations).toEqual(['ps1']);
    const detail = await screen.findByText('part (b) has a blank answer');
    expect(detail.closest('fieldset')!.textContent).toContain('Part (b)');
  });

  it('views a passage and opens its page in place', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(getPassage).mockResolvedValue({ id: 'ps1', document_id: 'd1', filename: 'f.pdf', page_number: 7, text: 'Passage body text', url: '/p' });
    vi.mocked(getDocument).mockResolvedValue({ id: 'd1', filename: 'f.pdf', status: 'ready', error: null, page_count: 12,
      created_at: '', ready_at: null, searchable_seconds: null, excluded_pages: [] });
    vi.mocked(fetchPageImage).mockResolvedValue(new Blob(['x']));
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:page'), revokeObjectURL: vi.fn() }));
    const open = vi.fn();
    vi.stubGlobal('open', open);
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText(/page 7/)).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'View passage' }));
    expect(await screen.findByText('Passage body text')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Open page' }));
    expect(await screen.findByText('Page 7 of 12')).toBeTruthy();
    expect(screen.getByRole('region', { name: 'f.pdf, page 7 of 12' })).toBeTruthy();
    expect(fetchPageImage).toHaveBeenCalledWith('d1', 7);
    expect(open).not.toHaveBeenCalled();
  });
  it('opens the paper PDF and answer key PDF', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(exportPdf).mockResolvedValue(new Blob(['x']));
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:u'), revokeObjectURL: vi.fn() }));
    const open = vi.fn(() => ({ location: { href: '' }, close: vi.fn() }));
    vi.stubGlobal('open', open);
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Paper (PDF)' }));
    await vi.waitFor(() => expect(exportPdf).toHaveBeenCalledWith('p1', 'paper'));
    await userEvent.click(screen.getByRole('button', { name: 'Answer key (PDF)' }));
    await vi.waitFor(() => expect(exportPdf).toHaveBeenCalledWith('p1', 'key'));
    await vi.waitFor(() => expect(open).toHaveBeenCalledTimes(2));
  });

  it('shows an error when the browser blocks the PDF tab', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.stubGlobal('open', vi.fn(() => null));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Paper (PDF)' }));
    expect((await screen.findByRole('alert')).textContent).toMatch(/blocked/);
    expect(exportPdf).not.toHaveBeenCalled();
  });

  it('keeps an options error visible across a successful poll', async () => {
    vi.useFakeTimers();
    vi.mocked(options).mockRejectedValue(new ApiError(500, 'x', 'Options down', ['detail']));
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'running', revision: null })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(screen.getByText('Options down')).toBeTruthy();
    await act(() => vi.advanceTimersByTimeAsync(3100));
    expect(getPaper).toHaveBeenCalledTimes(2);
    expect(screen.getByText('Options down')).toBeTruthy();
  });

  it('shows the approved count, rounds timings and links back to the subject', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper(
      [slot({ status: 'approved' }), slot({ id: 's2', number: 2 })],
      { subject_id: 'sub 1', timings: { first_question_seconds: 0.234, total_seconds: 12.06 } },
    ));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('1 of 2 questions approved')).toBeTruthy();
    expect(screen.getByText('First question after 0.2 s')).toBeTruthy();
    expect(screen.getByText('Total 12.1 s')).toBeTruthy();
    expect(screen.getByRole('link', { name: 'Papers for this subject' }).getAttribute('href')).toBe('#/subjects/sub%201/papers');
  });

  it('asks twice before regenerating an approved question', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'approved' })]));
    vi.mocked(regenerateSlot).mockResolvedValue({ job_id: 'j' });
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Regenerate' }));
    expect(regenerateSlot).not.toHaveBeenCalled();
    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(screen.queryByRole('button', { name: 'Discard approval and regenerate' })).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: 'Regenerate' }));
    await userEvent.click(screen.getByRole('button', { name: 'Discard approval and regenerate' }));
    expect(regenerateSlot).toHaveBeenCalledWith('p1', 1);
  });

  it('disables Approve while the request runs', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(approveSlot).mockReturnValue(new Promise(() => {}));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const b = await screen.findByRole('button', { name: 'Approve' }) as HTMLButtonElement;
    await userEvent.click(b);
    expect(b.disabled).toBe(true);
    await userEvent.click(b);
    expect(approveSlot).toHaveBeenCalledTimes(1);
  });

  it('downloads the answer key JSON as a file', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(exportJson).mockResolvedValue({ paper_id: 'p1' } as never);
    const create = vi.fn(() => 'blob:j');
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: create, revokeObjectURL: vi.fn() }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Answer key (JSON)' }));
    await vi.waitFor(() => expect(click).toHaveBeenCalled());
    expect(exportJson).toHaveBeenCalledWith('p1', 'key');
    expect(create).toHaveBeenCalled();
    click.mockRestore();
  });

  it('lists every problem when the export is blocked', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(exportPdf).mockRejectedValue(new ApiError(409, 'export_blocked', 'Export blocked', ['question 1 is not approved', 'question 2 has a blank answer']));
    vi.stubGlobal('open', vi.fn(() => ({ location: { href: '' }, close: vi.fn() })));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Paper (PDF)' }));
    expect(await screen.findByText('Export blocked')).toBeTruthy();
    expect(screen.getByText('question 1 is not approved')).toBeTruthy();
    expect(screen.getByText('question 2 has a blank answer')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Paper (PDF)' })).toBeTruthy();
  });

  it('polls while a slot is pending and stops once every slot has an outcome, and on unmount', async () => {
    vi.useFakeTimers();
    vi.mocked(getPaper)
      .mockResolvedValueOnce(paper([slot({ status: 'pending', revision: null })]))
      .mockResolvedValue(paper([slot()]));
    const { unmount } = render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(getPaper).toHaveBeenCalledTimes(1);
    await act(() => vi.advanceTimersByTimeAsync(3100));
    expect(getPaper).toHaveBeenCalledTimes(2);
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(getPaper).toHaveBeenCalledTimes(2);
    unmount();
  });

  it('stops polling on unmount', async () => {
    vi.useFakeTimers();
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ status: 'running', revision: null })]));
    const { unmount } = render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await act(() => vi.advanceTimersByTimeAsync(0));
    await act(() => vi.advanceTimersByTimeAsync(3100));
    const n = vi.mocked(getPaper).mock.calls.length;
    expect(n).toBeGreaterThan(1);
    unmount();
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(getPaper).toHaveBeenCalledTimes(n);
  });

  it('keeps radio groups separate when two editors are open', async () => {
    const mcq = (id: string, n: number) => slot({ id, number: n, question_type: 'mcq',
      revision: rev({ id: `r${n}`, content: content({ options: ['a', 'b'], correct_option: 0 }) }) });
    vi.mocked(getPaper).mockResolvedValue(paper([mcq('s1', 1), mcq('s2', 2)]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const edits = await screen.findAllByRole('button', { name: 'Edit' });
    await userEvent.click(edits[0]);
    await userEvent.click(screen.getByRole('button', { name: 'Edit' }));
    const [first, second] = screen.getAllByRole('article');
    await userEvent.click(within(second).getByLabelText('Correct option 2'));
    expect((within(first).getByLabelText('Correct option 1') as HTMLInputElement).checked).toBe(true);
    expect((within(second).getByLabelText('Correct option 2') as HTMLInputElement).checked).toBe(true);
  });

  it('shows the server message, not the changed message, for a 409 from regenerate', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(regenerateSlot).mockRejectedValue(new ApiError(409, 'conflict', 'slot is busy', ['a job is already running']));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Regenerate' }));
    expect(await screen.findByText('slot is busy')).toBeTruthy();
    expect(screen.getByText('a job is already running')).toBeTruthy();
    expect(screen.queryByText(/changed since you opened it/)).toBeNull();
    expect(getPaper).toHaveBeenCalledTimes(1);
  });

  it('shows a load error from the server', async () => {
    vi.mocked(getPaper).mockRejectedValue(new ApiError(500, 'x', 'Server broke', ['why']));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Server broke')).toBeTruthy();
    expect(screen.getByText('why')).toBeTruthy();
  });

  it('shows the paper and question statuses as labels', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot({}), slot({ id: 's2', number: 2, status: 'needs_review' })]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Needs review')).toBeTruthy();
    expect(screen.getAllByText('Drafted').length).toBe(2); // the paper and its first question
    expect(screen.queryByText('needs review')).toBeNull();
  });

  it('opens one panel when the stem and a part cite the same passage', async () => {
    const parts = [{ label: '(a)', question: 'Part A q', answer: 'A', rubric: [], citations: ['ps1'], options: null, correct_option: null }];
    vi.mocked(getPaper).mockResolvedValue(paper([slot({ revision: rev({ content: content({ question: 'The stem', parts }) }) })]));
    vi.mocked(getPassage).mockResolvedValue({ id: 'ps1', document_id: 'd1', filename: 'f.pdf', page_number: 7, text: 'Passage body text', url: '/p' });
    vi.mocked(getDocument).mockResolvedValue({ id: 'd1', filename: 'f.pdf', status: 'ready', error: null, page_count: 12,
      created_at: '', ready_at: null, searchable_seconds: null, excluded_pages: [] });
    vi.mocked(fetchPageImage).mockResolvedValue(new Blob(['x']));
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:page'), revokeObjectURL: vi.fn() }));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    const views = await screen.findAllByRole('button', { name: 'View passage' });
    expect(views).toHaveLength(2);
    await userEvent.click(views[1]);
    await userEvent.click(await screen.findByRole('button', { name: 'Open page' }));
    await screen.findByText('Page 7 of 12');
    expect(screen.getAllByRole('region', { name: 'f.pdf, page 7 of 12' })).toHaveLength(1);
  });

  it('shows a paper placeholder while loading and removes it on an error', async () => {
    vi.mocked(getPaper).mockReturnValue(new Promise(() => {}));
    const { container } = render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(screen.getByText('Loading paper')).toBeTruthy();
    expect(container.querySelectorAll('.skeleton').length).toBeGreaterThanOrEqual(3);
    cleanup();
    vi.mocked(getPaper).mockRejectedValue(new ApiError(500, 'boom', 'Paper failed', []));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Paper failed')).toBeTruthy();
    expect(screen.queryByText('Loading paper')).toBeNull();
  });

  it('shows the question settings in the editor', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    expect((screen.getByLabelText('Type') as HTMLSelectElement).value).toBe('long_answer');
    expect((screen.getByLabelText('Difficulty') as HTMLSelectElement).value).toBe('easy');
    expect((screen.getByLabelText('Marks') as HTMLInputElement).value).toBe('2');
    expect(screen.getByText('Rubric marks: 2 of 2')).toBeTruthy();
  });

  it('shows option boxes when the type becomes multiple choice', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    expect(screen.queryByLabelText('Option 1')).toBeNull();
    await userEvent.selectOptions(screen.getByLabelText('Type'), 'mcq');
    for (const n of [1, 2, 3, 4]) expect(screen.getByLabelText(`Option ${n}`)).toBeTruthy();
    expect(screen.getByLabelText('Correct option 1')).toBeTruthy();
  });

  it('follows the marks in the rubric total and sends the settings with the content', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(editSlot).mockResolvedValue(rev());
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    const marks = screen.getByLabelText('Marks');
    await userEvent.clear(marks);
    await userEvent.type(marks, '4');
    expect(screen.getByText('Rubric marks: 2 of 4')).toBeTruthy();
    const rubric = screen.getByLabelText('Rubric marks 1');
    await userEvent.clear(rubric);
    await userEvent.type(rubric, '4');
    await userEvent.selectOptions(screen.getByLabelText('Difficulty'), 'hard');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(vi.mocked(editSlot).mock.calls[0][3]).toEqual({ question_type: 'long_answer', difficulty: 'hard', marks: 4 });
  });

  it('regenerates with the chosen settings', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(regenerateSlot).mockResolvedValue({ job_id: 'j' });
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    await userEvent.selectOptions(screen.getByLabelText('Type'), 'numerical');
    await userEvent.click(screen.getByRole('button', { name: 'Regenerate with these settings' }));
    expect(regenerateSlot).toHaveBeenCalledWith('p1', 1, { question_type: 'numerical', difficulty: 'easy', marks: 2 });
  });

  it('sends no settings when they are unchanged', async () => {
    vi.mocked(getPaper).mockResolvedValue(paper([slot()]));
    vi.mocked(editSlot).mockResolvedValue(rev());
    render(<PaperPage pid="p1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Edit' }));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(vi.mocked(editSlot).mock.calls[0][3]).toBeUndefined();
  });
});
