import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { DocumentInfo } from '../../services/tribunalTypes';

vi.mock('../../services/tribunalApi', async (orig) => ({
  ...(await orig<typeof import('../../services/tribunalApi')>()),
  getDocument: vi.fn(),
  fetchPageImage: vi.fn(),
}));
import { ApiError, fetchPageImage, getDocument } from '../../services/tribunalApi';
import { InlineViewer, ViewerProvider, useViewer } from './PageViewer';

const doc = (id: string, filename: string, page_count: number): DocumentInfo => ({
  id, filename, status: 'ready', error: null, page_count, created_at: '', ready_at: null,
  searchable_seconds: null, excluded_pages: [],
});
const DOCS: Record<string, DocumentInfo> = { d1: doc('d1', 'notes.pdf', 73), d2: doc('d2', 'other.pdf', 5) };
const pages = new WeakMap<Blob, string>();
const blob = (did: string, n: number) => { const b = new Blob([`${did}-${n}`]); pages.set(b, `${did}-${n}`); return b; };
let revoke: ReturnType<typeof vi.fn>;

function Harness({ showHere = true }: { showHere?: boolean }) {
  const v = useViewer();
  return (
    <>
      <button type="button" onClick={() => v.open('d1', 7, 'here')}>Open 7</button>
      <button type="button" onClick={() => v.open('d1', 1, 'here')}>Open 1</button>
      <button type="button" onClick={() => v.open('d2', 1, 'there')}>Open other</button>
      {showHere && <div data-testid="here"><InlineViewer owner="here" /></div>}
      <div data-testid="there"><InlineViewer owner="there" /></div>
    </>
  );
}
const setup = () => render(<ViewerProvider><Harness /></ViewerProvider>);
const image = () => screen.getByRole('img') as HTMLImageElement;

beforeEach(() => {
  vi.resetAllMocks();
  vi.mocked(getDocument).mockImplementation(async (did) => DOCS[did]);
  vi.mocked(fetchPageImage).mockImplementation(async (did, n) => blob(did, n));
  revoke = vi.fn();
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: vi.fn((b: Blob) => `blob:${pages.get(b)}`), revokeObjectURL: revoke }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('PageViewer', () => {
  it('opens in place with the file name, page and image', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    expect(await screen.findByText('Page 7 of 73')).toBeTruthy();
    expect(screen.getByText('notes.pdf')).toBeTruthy();
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    expect(image().getAttribute('alt')).toBe('Page 7 of notes.pdf');
    expect(screen.getByTestId('here').querySelector('button')?.textContent).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Enlarge' })).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Close' })).toBeTruthy();
  });

  it('enlarges into a floating window, minimizes and restores', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
    const dialog = screen.getByRole('dialog');
    expect(dialog.getAttribute('aria-label')).toBe('notes.pdf, page 7 of 73');
    expect(screen.getByTestId('here').textContent).toBe('');
    await userEvent.click(screen.getByRole('button', { name: 'Minimize' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.getByText('notes.pdf, page 7')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Restore' }));
    expect(screen.getByRole('dialog')).toBeTruthy();
  });

  it('closes from every form and revokes its images', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('img')).toBeNull();
    expect(revoke).toHaveBeenCalledWith('blob:d1-7');
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
    await userEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
    await userEvent.click(screen.getByRole('button', { name: 'Minimize' }));
    await userEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByText('notes.pdf, page 7')).toBeNull();
  });

  it('moves with Prev and Next and stops at the ends', async () => {
    vi.mocked(getDocument).mockResolvedValue(doc('d1', 'notes.pdf', 8));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Next' }));
    expect(await screen.findByText('Page 8 of 8')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Next' }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.keyDown(screen.getByRole('region', { name: /notes\.pdf/ }), { key: 'ArrowRight' });
    await userEvent.click(screen.getByRole('button', { name: 'Open 1' }));
    expect(await screen.findByText('Page 1 of 8')).toBeTruthy();
    expect((screen.getByRole('button', { name: 'Prev' }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.keyDown(screen.getByRole('region', { name: /notes\.pdf/ }), { key: 'ArrowLeft' });
    fireEvent.keyDown(screen.getByRole('region', { name: /notes\.pdf/ }), { key: 'ArrowRight' });
    expect(await screen.findByText('Page 2 of 8')).toBeTruthy();
    const asked = vi.mocked(fetchPageImage).mock.calls.map((c) => c[1]);
    expect(asked).not.toContain(0);
    expect(asked).not.toContain(9);
  });

  it('ignores a late response for a page no longer selected', async () => {
    let release: (b: Blob) => void = () => {};
    vi.mocked(fetchPageImage).mockImplementation((did, n) =>
      n === 8 ? new Promise<Blob>((r) => { release = r; }) : Promise.resolve(blob(did, n)));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-9'));
    await act(async () => { release(blob('d1', 8)); });
    expect(image().getAttribute('src')).toBe('blob:d1-9');
    expect(screen.getByText('Page 9 of 73')).toBeTruthy();
  });

  it('replaces the open page when another is opened', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Enlarge' }));
    await userEvent.click(screen.getByRole('button', { name: 'Open other' }));
    expect(await screen.findByText('Page 1 of 5')).toBeTruthy();
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(screen.getByTestId('there').textContent).toContain('other.pdf');
    expect(revoke).toHaveBeenCalledWith('blob:d1-7');
  });

  it('closes an in-place viewer whose place goes away, but not a floating one', async () => {
    const { rerender } = setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await screen.findByText('Page 7 of 73');
    rerender(<ViewerProvider><Harness showHere={false} /></ViewerProvider>);
    rerender(<ViewerProvider><Harness /></ViewerProvider>);
    expect(screen.queryByText('Page 7 of 73')).toBeNull();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
    rerender(<ViewerProvider><Harness showHere={false} /></ViewerProvider>);
    expect(screen.getByRole('dialog')).toBeTruthy();
  });

  it('closes the floating window with Escape', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' });
    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('shows the server error for a page that fails', async () => {
    vi.mocked(fetchPageImage).mockRejectedValue(new ApiError(422, 'validation_failed', 'file is not a readable PDF', []));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    expect(await screen.findByText('file is not a readable PDF')).toBeTruthy();
    expect(screen.queryByRole('img')).toBeNull();
  });
});
