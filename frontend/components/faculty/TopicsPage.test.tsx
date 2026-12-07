import { StrictMode } from 'react';
import { cleanup, render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Topic } from '../../services/tribunalTypes';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  listTopics: vi.fn(),
  createTopic: vi.fn(),
  renameTopic: vi.fn(),
  setTopicHidden: vi.fn(),
  fetchDocumentPdf: vi.fn(),
  getDocument: vi.fn(),
  fetchPageImage: vi.fn(),
}));
import {
  ApiError, createTopic, fetchDocumentPdf, fetchPageImage, getDocument, listTopics, renameTopic, setTopicHidden,
} from '../../services/tribunalApi';
import TopicsPage from './TopicsPage';
import { ViewerProvider } from './PageViewer';

const topic = (o: Partial<Topic>): Topic => ({
  id: 't1', title: 'Alpha', document_id: 'd1', page_start: 3, page_end: 9, source: 'bookmark', hidden: false, ...o,
});

beforeEach(() => { vi.resetAllMocks(); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('TopicsPage', () => {
  it('renders source labels and page ranges', async () => {
    vi.mocked(listTopics).mockResolvedValue([
      topic({}),
      topic({ id: 't2', title: 'Beta', source: 'heading', page_start: 1, page_end: 2 }),
      topic({ id: 't3', title: 'Gamma', source: 'faculty', document_id: null, page_start: null, page_end: null }),
    ]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    const a = (await screen.findByText('Alpha')).closest('tr')!;
    expect(within(a).getByText('From bookmarks')).toBeTruthy();
    expect(within(a).getByText('Pages 3-9')).toBeTruthy();
    const b = screen.getByText('Beta').closest('tr')!;
    expect(within(b).getByText('From headings')).toBeTruthy();
    const c = screen.getByText('Gamma').closest('tr')!;
    expect(within(c).getByText('Added by faculty')).toBeTruthy();
    expect(within(c).queryByText('Open page')).toBeNull();
  });

  it('opens the first page in place under the topic', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    vi.mocked(getDocument).mockResolvedValue({ id: 'd1', filename: 'f.pdf', status: 'ready', error: null, page_count: 12,
      created_at: '', ready_at: null, searchable_seconds: null, excluded_pages: [] });
    vi.mocked(fetchPageImage).mockResolvedValue(new Blob(['x']));
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:page'), revokeObjectURL: vi.fn() }));
    const open = vi.fn();
    vi.stubGlobal('open', open);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Open page' }));
    const panel = await screen.findByRole('region', { name: 'f.pdf, page 3 of 12' });
    expect((screen.getByText('Alpha').closest('tr')!.nextElementSibling as HTMLElement).contains(panel)).toBe(true);
    expect(fetchPageImage).toHaveBeenCalledWith('d1', 3);
    expect(open).not.toHaveBeenCalled();
  });
  it('reads Page N for a one-page topic', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({ page_start: 4, page_end: 4 })]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Page 4')).toBeTruthy();
  });

  it('says no topics only after a successful empty load', async () => {
    vi.mocked(listTopics).mockRejectedValue(new ApiError(500, 'x', 'Boom', []));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Boom')).toBeTruthy();
    expect(screen.queryByText('No topics yet.')).toBeNull();
    cleanup();
    vi.mocked(listTopics).mockResolvedValue([]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('No topics yet. Upload a PDF or add one below.')).toBeTruthy();
  });

  it('renames and shows the server response', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    vi.mocked(renameTopic).mockResolvedValue(topic({ title: 'Renamed', source: 'faculty' }));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Rename' }));
    const field = screen.getByLabelText('Topic title');
    await userEvent.clear(field);
    await userEvent.type(field, 'Renamed');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(renameTopic).toHaveBeenCalledWith('t1', 'Renamed');
    const row = (await screen.findByText('Renamed')).closest('tr')!;
    expect(within(row).getByText('Added by faculty')).toBeTruthy();
    expect(screen.queryByLabelText('Topic title')).toBeNull();
  });

  it('cancel leaves the title unchanged', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Rename' }));
    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(renameTopic).not.toHaveBeenCalled();
    expect(screen.getByText('Alpha')).toBeTruthy();
  });

  it('adds a topic', async () => {
    vi.mocked(listTopics).mockResolvedValue([]);
    vi.mocked(createTopic).mockResolvedValue(topic({ id: 't9', title: 'Mine', source: 'faculty', document_id: null, page_start: null, page_end: null }));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.type(await screen.findByLabelText('New topic'), 'Mine');
    await userEvent.click(screen.getByRole('button', { name: 'Add topic' }));
    expect(createTopic).toHaveBeenCalledWith('s1', 'Mine');
    expect(await screen.findByText('Mine')).toBeTruthy();
    expect((screen.getByLabelText('New topic') as HTMLInputElement).value).toBe('');
  });

  it('shows a 422 with its details', async () => {
    vi.mocked(listTopics).mockResolvedValue([]);
    vi.mocked(createTopic).mockRejectedValue(new ApiError(422, 'invalid', 'Invalid topic', ['Title is too long']));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.type(await screen.findByLabelText('New topic'), 'x');
    await userEvent.click(screen.getByRole('button', { name: 'Add topic' }));
    expect(await screen.findByText('Invalid topic')).toBeTruthy();
    expect(screen.getByText('Title is too long')).toBeTruthy();
  });
  it('loads hidden topics too and lists them separately', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({}), topic({ id: 't2', title: 'Beta', hidden: true })]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    const table = (await screen.findByText('Alpha')).closest('table')!;
    expect(listTopics).toHaveBeenCalledWith('s1', true);
    expect(within(table).queryByText('Beta')).toBeNull();
    const hidden = screen.getByText('Hidden topics (1)').closest('details')!;
    expect(within(hidden).getByText('Beta')).toBeTruthy();
  });

  it('hides a topic', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    vi.mocked(setTopicHidden).mockResolvedValue(topic({ hidden: true }));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByRole('button', { name: 'Hide' }));
    expect(setTopicHidden).toHaveBeenCalledWith('t1', true);
    const hidden = (await screen.findByText('Hidden topics (1)')).closest('details')!;
    expect(within(hidden).getByText('Alpha')).toBeTruthy();
    expect(within(screen.getByRole('table')).queryByText('Alpha')).toBeNull();
  });

  it('unhides a topic', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({ hidden: true })]);
    vi.mocked(setTopicHidden).mockResolvedValue(topic({ hidden: false }));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    await userEvent.click(await screen.findByText('Hidden topics (1)'));
    await userEvent.click(screen.getByRole('button', { name: 'Unhide' }));
    expect(setTopicHidden).toHaveBeenCalledWith('t1', false);
    await vi.waitFor(() => expect(screen.queryByText(/Hidden topics/)).toBeNull());
    expect(within(screen.getByRole('table')).getByText('Alpha')).toBeTruthy();
  });

  it('labels model topics', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({ source: 'model' })]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    const row = (await screen.findByText('Alpha')).closest('tr')!;
    expect(within(row).getByText('Proposed by the model')).toBeTruthy();
  });

  it('reports add, hide and unhide so the header counts refresh', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    vi.mocked(createTopic).mockResolvedValue(topic({ id: 't9', title: 'Mine', source: 'faculty' }));
    vi.mocked(setTopicHidden).mockResolvedValueOnce(topic({ hidden: true })).mockResolvedValueOnce(topic({ hidden: false }));
    const onChanged = vi.fn();
    render(<TopicsPage sid="s1" onChanged={onChanged} />, { wrapper: ViewerProvider });
    await userEvent.type(await screen.findByLabelText('New topic'), 'Mine');
    await userEvent.click(screen.getByRole('button', { name: 'Add topic' }));
    await vi.waitFor(() => expect(onChanged).toHaveBeenCalledTimes(1));
    await userEvent.click(within(screen.getByText('Alpha').closest('tr')!).getByRole('button', { name: 'Hide' }));
    await vi.waitFor(() => expect(onChanged).toHaveBeenCalledTimes(2));
    await userEvent.click(await screen.findByText('Hidden topics (1)'));
    await userEvent.click(screen.getByRole('button', { name: 'Unhide' }));
    await vi.waitFor(() => expect(onChanged).toHaveBeenCalledTimes(3));
  });

  it('opens in place under React StrictMode too', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    vi.mocked(getDocument).mockResolvedValue({ id: 'd1', filename: 'f.pdf', status: 'ready', error: null, page_count: 12,
      created_at: '', ready_at: null, searchable_seconds: null, excluded_pages: [] });
    vi.mocked(fetchPageImage).mockResolvedValue(new Blob(['x']));
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn(() => 'blob:page'), revokeObjectURL: vi.fn() }));
    render(<StrictMode><ViewerProvider><TopicsPage sid="s1" /></ViewerProvider></StrictMode>);
    await userEvent.click(await screen.findByRole('button', { name: 'Open page' }));
    expect(await screen.findByRole('region', { name: 'f.pdf, page 3 of 12' })).toBeTruthy();
  });

  it('shows placeholder rows while loading and removes them on an error', async () => {
    vi.mocked(listTopics).mockReturnValue(new Promise(() => {}));
    const { container } = render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect(screen.getByText('Loading topics')).toBeTruthy();
    expect(container.querySelectorAll('.skeleton')).toHaveLength(3);
    cleanup();
    vi.mocked(listTopics).mockRejectedValue(new ApiError(500, 'boom', 'Topics failed', []));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect(await screen.findByText('Topics failed')).toBeTruthy();
    expect(screen.queryByText('Loading topics')).toBeNull();
  });

  it('shows its placeholder rows below the column headings', () => {
    vi.mocked(listTopics).mockReturnValue(new Promise(() => {}));
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    const table = screen.getByRole('table');
    const status = screen.getByText('Loading topics');
    expect(table.compareDocumentPosition(status) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('tints a topic row on hover', async () => {
    vi.mocked(listTopics).mockResolvedValue([topic({})]);
    render(<TopicsPage sid="s1" />, { wrapper: ViewerProvider });
    expect((await screen.findByText('Alpha')).closest('tr')!.className).toMatch(/hover:bg-warm-50/);
  });
});
