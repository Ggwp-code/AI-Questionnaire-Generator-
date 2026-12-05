import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DocumentInfo } from '../../services/tribunalTypes';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  options: vi.fn(),
  listDocuments: vi.fn(),
  uploadDocument: vi.fn(),
  reprocessDocument: vi.fn(),
  fetchDocumentPdf: vi.fn(),
}));
import { ApiError, fetchDocumentPdf, listDocuments, options, reprocessDocument, uploadDocument } from '../../services/tribunalApi';
import LibraryPage from './LibraryPage';

const doc = (o: Partial<DocumentInfo>): DocumentInfo => ({
  id: 'd1', filename: 'book.pdf', status: 'ready', error: null, page_count: 10,
  created_at: '', ready_at: null, searchable_seconds: null, excluded_pages: [], ...o,
});

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(options).mockResolvedValue({
    question_types: [], bloom_levels: [], difficulty_levels: [], default_ocr_languages: ['xx', 'yy'],
  });
});
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('LibraryPage', () => {
  it('renders status, pages, searchable time, error and excluded pages', async () => {
    vi.mocked(listDocuments).mockResolvedValue([
      doc({ id: 'a', filename: 'a.pdf', searchable_seconds: 12, excluded_pages: [3, 7] }),
      doc({ id: 'b', filename: 'b.pdf', status: 'failed', error: 'No usable text', page_count: null }),
    ]);
    render(<LibraryPage sid="s1" />);
    const a = (await screen.findByText('a.pdf')).closest('tr')!;
    expect(within(a).getByText('Ready')).toBeTruthy();
    expect(within(a).getByText('10')).toBeTruthy();
    expect(within(a).getByText('Searchable after 12 s')).toBeTruthy();
    expect(within(a).getByText('Pages kept out of evidence: 3, 7')).toBeTruthy();
    const b = screen.getByText('b.pdf').closest('tr')!;
    expect(within(b).getByText('Failed')).toBeTruthy();
    expect(within(b).getByText('No usable text')).toBeTruthy();
  });

  it('shows list errors with details', async () => {
    vi.mocked(listDocuments).mockRejectedValue(new ApiError(500, 'x', 'Boom', ['detail one']));
    render(<LibraryPage sid="s1" />);
    expect(await screen.findByText('Boom')).toBeTruthy();
    expect(screen.getByText('detail one')).toBeTruthy();
  });

  it('reprocesses, and disables it for a processing document', async () => {
    vi.mocked(listDocuments).mockResolvedValue([
      doc({ id: 'a', filename: 'a.pdf' }),
      doc({ id: 'b', filename: 'b.pdf', status: 'processing' }),
    ]);
    vi.mocked(reprocessDocument).mockResolvedValue({ document: doc({}), job_id: 'j' });
    render(<LibraryPage sid="s1" />);
    const a = (await screen.findByText('a.pdf')).closest('tr')!;
    const b = screen.getByText('b.pdf').closest('tr')!;
    expect((within(b).getByRole('button', { name: 'Reprocess' }) as HTMLButtonElement).disabled).toBe(true);
    await userEvent.click(within(a).getByRole('button', { name: 'Reprocess' }));
    expect(reprocessDocument).toHaveBeenCalledWith('a');
  });

  it('opens the pdf in a new tab and revokes the url later', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.mocked(listDocuments).mockResolvedValue([doc({})]);
    const blob = new Blob(['x']);
    vi.mocked(fetchDocumentPdf).mockResolvedValue(blob);
    const create = vi.fn(() => 'blob:u');
    const revoke = vi.fn();
    const tab = { location: { href: '' }, close: vi.fn() };
    const open = vi.fn(() => tab);
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: create, revokeObjectURL: revoke }));
    vi.stubGlobal('open', open);
    render(<LibraryPage sid="s1" />);
    await userEvent.click(await screen.findByRole('button', { name: 'Open' }));
    expect(fetchDocumentPdf).toHaveBeenCalledWith('d1');
    expect(create).toHaveBeenCalledWith(blob);
    expect(open).toHaveBeenCalledWith('', '_blank');
    expect(tab.location.href).toBe('blob:u#page=1');
    expect(revoke).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(70000));
    expect(revoke).toHaveBeenCalledWith('blob:u');
  });

  it('shows an error when the browser blocks the new tab', async () => {
    vi.mocked(listDocuments).mockResolvedValue([doc({})]);
    vi.stubGlobal('open', vi.fn(() => null));
    render(<LibraryPage sid="s1" />);
    await userEvent.click(await screen.findByRole('button', { name: 'Open' }));
    expect((await screen.findByRole('alert')).textContent).toMatch(/blocked/);
    expect(fetchDocumentPdf).not.toHaveBeenCalled();
  });

  it('keeps an action error visible across a successful poll', async () => {
    vi.useFakeTimers();
    vi.mocked(listDocuments).mockResolvedValue([doc({ status: 'processing' }), doc({ id: 'b', filename: 'b.pdf' })]);
    vi.mocked(reprocessDocument).mockRejectedValue(new ApiError(409, 'busy', 'Already queued', ['try later']));
    render(<LibraryPage sid="s1" />);
    await act(() => vi.advanceTimersByTimeAsync(0));
    fireEvent.click(screen.getAllByRole('button', { name: 'Reprocess' })[1]);
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(screen.getByText('Already queued')).toBeTruthy();
    await act(() => vi.advanceTimersByTimeAsync(3100));
    expect(listDocuments).toHaveBeenCalledTimes(2);
    expect(screen.getByText('Already queued')).toBeTruthy();
    expect(screen.getByText('try later')).toBeTruthy();
  });

  it('says when every page was kept out of evidence', async () => {
    vi.mocked(listDocuments).mockResolvedValue([doc({ page_count: 2, excluded_pages: [1, 2] })]);
    render(<LibraryPage sid="s1" />);
    expect(await screen.findByText('No usable pages: every page was kept out of evidence.')).toBeTruthy();
  });

  it('rounds the searchable time to one decimal', async () => {
    vi.mocked(listDocuments).mockResolvedValue([doc({ searchable_seconds: 0.23456 })]);
    render(<LibraryPage sid="s1" />);
    expect(await screen.findByText('Searchable after 0.2 s')).toBeTruthy();
  });

  it('disables Upload while the request runs', async () => {
    vi.mocked(listDocuments).mockResolvedValue([]);
    let finish!: () => void;
    vi.mocked(uploadDocument).mockReturnValue(new Promise((r) => { finish = () => r({ document: doc({}), job_id: 'j' }); }));
    render(<LibraryPage sid="s1" />);
    await userEvent.upload(await screen.findByLabelText('PDF file'), new File(['x'], 'n.pdf', { type: 'application/pdf' }));
    const up = screen.getByRole('button', { name: 'Upload' }) as HTMLButtonElement;
    await userEvent.click(up);
    expect(up.disabled).toBe(true);
    finish();
    await vi.waitFor(() => expect(uploadDocument).toHaveBeenCalledTimes(1));
  });

  it('uploads with optional languages, placeholder from options', async () => {
    vi.mocked(listDocuments).mockResolvedValue([]);
    vi.mocked(uploadDocument).mockResolvedValue({ document: doc({}), job_id: 'j' });
    render(<LibraryPage sid="s1" />);
    const lang = await screen.findByLabelText('OCR languages');
    await vi.waitFor(() => expect(lang.getAttribute('placeholder')).toBe('xx, yy'));
    let input = screen.getByLabelText('PDF file') as HTMLInputElement;
    expect(input.accept).toBe('application/pdf');
    const f = new File(['x'], 'n.pdf', { type: 'application/pdf' });
    await userEvent.upload(input, f);
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }));
    expect(uploadDocument).toHaveBeenLastCalledWith('s1', f, undefined);
    await vi.waitFor(() => expect(input.isConnected).toBe(false));
    input = screen.getByLabelText('PDF file') as HTMLInputElement;
    await userEvent.upload(input, f);
    await userEvent.type(lang, 'aa, bb');
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }));
    expect(uploadDocument).toHaveBeenLastCalledWith('s1', f, ['aa', 'bb']);
  });

  it('polls while a document is processing and stops once ready', async () => {
    vi.useFakeTimers();
    vi.mocked(listDocuments)
      .mockResolvedValueOnce([doc({ status: 'processing' })])
      .mockResolvedValue([doc({ status: 'ready' })]);
    render(<LibraryPage sid="s1" />);
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(listDocuments).toHaveBeenCalledTimes(1);
    await act(() => vi.advanceTimersByTimeAsync(3100));
    expect(listDocuments).toHaveBeenCalledTimes(2);
    expect(screen.getByText('Ready')).toBeTruthy();
    await act(() => vi.advanceTimersByTimeAsync(10000));
    expect(listDocuments).toHaveBeenCalledTimes(2);
  });

  it('reports a successful upload so the header counts refresh', async () => {
    vi.mocked(listDocuments).mockResolvedValue([]);
    vi.mocked(uploadDocument).mockResolvedValue({ document: doc({}), job_id: 'j' });
    const onChanged = vi.fn();
    render(<LibraryPage sid="s1" onChanged={onChanged} />);
    await userEvent.upload(await screen.findByLabelText('PDF file'), new File(['x'], 'n.pdf', { type: 'application/pdf' }));
    await userEvent.click(screen.getByRole('button', { name: 'Upload' }));
    await vi.waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
  });

  it('says what to do with no documents', async () => {
    vi.mocked(listDocuments).mockResolvedValue([]);
    render(<LibraryPage sid="s1" />);
    expect(await screen.findByText('No documents yet. Upload a PDF to start.')).toBeTruthy();
  });

  it('reports when processing finishes, since that is when topics arrive', async () => {
    vi.useFakeTimers();
    vi.mocked(listDocuments)
      .mockResolvedValueOnce([doc({ status: 'processing' })])
      .mockResolvedValue([doc({ status: 'ready' })]);
    const onChanged = vi.fn();
    render(<LibraryPage sid="s1" onChanged={onChanged} />);
    await act(() => vi.advanceTimersByTimeAsync(0));
    expect(onChanged).not.toHaveBeenCalled();
    await act(() => vi.advanceTimersByTimeAsync(3100));
    expect(onChanged).toHaveBeenCalledTimes(1);
    vi.useRealTimers();
  });

  it('does not claim an empty library before it loads or when loading fails', async () => {
    vi.mocked(listDocuments).mockRejectedValue(new ApiError(500, 'boom', 'List failed', []));
    render(<LibraryPage sid="s1" />);
    expect(screen.queryByText(/No documents yet/)).toBeNull();
    expect(await screen.findByText('List failed')).toBeTruthy();
    expect(screen.queryByText(/No documents yet/)).toBeNull();
  });
});
