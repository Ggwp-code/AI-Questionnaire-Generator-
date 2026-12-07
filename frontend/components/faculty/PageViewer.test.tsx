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
import { InlineViewer, ViewerProvider, clampToViewport, useViewer } from './PageViewer';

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

  it('keeps one page request in flight and shows only the selected page', async () => {
    let release: (b: Blob) => void = () => {};
    vi.mocked(fetchPageImage).mockImplementation((did, n) =>
      n === 8 ? new Promise<Blob>((r) => { release = r; }) : Promise.resolve(blob(did, n)));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(screen.getByText('Page 9 of 73')).toBeTruthy();
    expect(vi.mocked(fetchPageImage).mock.calls.map((c) => c[1])).toEqual([7, 8]); // 9 waits for 8 to settle
    await act(async () => { release(blob('d1', 8)); });
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-9'));
    expect(vi.mocked(fetchPageImage).mock.calls.map((c) => c[1])).toEqual([7, 8, 9]);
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

  it('presses Minimize and Close without grabbing the pointer', async () => {
    const capture = vi.fn();
    const original = HTMLElement.prototype.setPointerCapture;
    HTMLElement.prototype.setPointerCapture = capture;
    try {
      setup();
      await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
      await userEvent.click(await screen.findByRole('button', { name: 'Enlarge' }));
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Minimize' }), { pointerId: 1 });
      fireEvent.pointerDown(screen.getByRole('button', { name: 'Close' }), { pointerId: 1 });
      expect(capture).not.toHaveBeenCalled();
      fireEvent.pointerDown(screen.getByRole('dialog').querySelector('header')!, { pointerId: 1 });
      expect(capture).toHaveBeenCalled();
    } finally {
      HTMLElement.prototype.setPointerCapture = original;
    }
  });

  it('clears a page error when going back to a page that loaded', async () => {
    vi.mocked(fetchPageImage).mockImplementation(async (did, n) => {
      if (n === 8) throw new ApiError(500, 'boom', 'Page 8 failed', []);
      return blob(did, n);
    });
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(await screen.findByText('Page 8 failed')).toBeTruthy();
    await userEvent.click(screen.getByRole('button', { name: 'Prev' }));
    await vi.waitFor(() => expect(screen.queryByText('Page 8 failed')).toBeNull());
    expect(image().getAttribute('src')).toBe('blob:d1-7');
  });

  it('keeps a failed document lookup visible after the page loads', async () => {
    vi.mocked(getDocument).mockRejectedValue(new ApiError(500, 'boom', 'Document lookup failed', []));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    expect(screen.getByText('Document lookup failed')).toBeTruthy();
  });

  it('keeps at most 20 pages cached', async () => {
    vi.mocked(getDocument).mockResolvedValue(doc('d1', 'notes.pdf', 40));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 1' }));
    for (let n = 2; n <= 25; n++) {
      await vi.waitFor(() => expect(image().getAttribute('src')).toBe(`blob:d1-${n - 1}`));
      await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    }
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-25'));
    expect(revoke).toHaveBeenCalledWith('blob:d1-1');
    expect(revoke).not.toHaveBeenCalledWith('blob:d1-25');
  });

  it('keeps keyboard focus in sensible places', async () => {
    vi.mocked(getDocument).mockResolvedValue(doc('d1', 'notes.pdf', 8));
    setup();
    const opener = screen.getByRole('button', { name: 'Open 7' });
    await userEvent.click(opener);
    await userEvent.click(await screen.findByRole('button', { name: 'Next' }));
    await screen.findByText('Page 8 of 8');
    expect(document.activeElement).toBe(screen.getByRole('region', { name: /notes\.pdf/ })); // Next is now disabled
    await userEvent.click(screen.getByRole('button', { name: 'Enlarge' }));
    await userEvent.click(screen.getByRole('button', { name: 'Minimize' }));
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Restore' }));
    await userEvent.click(screen.getByRole('button', { name: 'Restore' }));
    await userEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(document.activeElement).toBe(opener);
  });

  it('keeps the floating window inside the viewport', () => {
    expect(clampToViewport({ x: 900, y: 700 }, { width: 400, height: 300 }, { width: 1000, height: 800 })).toEqual({ x: 600, y: 500 });
    expect(clampToViewport({ x: -50, y: -10 }, { width: 400, height: 300 }, { width: 1000, height: 800 })).toEqual({ x: 0, y: 0 });
    expect(clampToViewport({ x: 300, y: 100 }, { width: 1200, height: 900 }, { width: 1000, height: 800 })).toEqual({ x: 0, y: 0 });
  });

  it('keeps the current page and overlays the next one loading', async () => {
    let release: (b: Blob) => void = () => {};
    vi.mocked(fetchPageImage).mockImplementation((did, n) =>
      n === 8 ? new Promise<Blob>((r) => { release = r; }) : Promise.resolve(blob(did, n)));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    const overlay = screen.getByText('Loading page 8');
    expect(image().getAttribute('src')).toBe('blob:d1-7');
    expect(image().parentElement!.contains(overlay)).toBe(true); // over the image, not below it
    await act(async () => { release(blob('d1', 8)); });
    await vi.waitFor(() => expect(screen.queryByText('Loading page 8')).toBeNull());
  });

  it('shows a page-shaped placeholder before the first page arrives', async () => {
    vi.mocked(fetchPageImage).mockReturnValue(new Promise(() => {}));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    expect(await screen.findByText('Loading page 7')).toBeTruthy();
    expect(screen.queryByRole('img')).toBeNull();
    expect(screen.getByTestId('here').querySelector('.skeleton')).toBeTruthy();
  });

  it('pops each viewer form in', async () => {
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    expect((await screen.findByRole('region', { name: /notes\.pdf/ })).className).toMatch(/motion-safe:animate-pop/);
    await userEvent.click(screen.getByRole('button', { name: 'Enlarge' }));
    expect(screen.getByRole('dialog').className).toMatch(/motion-safe:animate-pop/);
    await userEvent.click(screen.getByRole('button', { name: 'Minimize' }));
    expect(screen.getByText('notes.pdf, page 7').parentElement!.className).toMatch(/motion-safe:animate-pop/);
  });

  it('puts the loading badge on the page image itself', async () => {
    let release: (b: Blob) => void = () => {};
    vi.mocked(fetchPageImage).mockImplementation((did, n) =>
      n === 8 ? new Promise<Blob>((r) => { release = r; }) : Promise.resolve(blob(did, n)));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    const wrapper = image().parentElement!;
    expect(wrapper.className).toMatch(/w-fit/); // shrinks to the image, so the corner is the image's corner
    expect(wrapper.contains(screen.getByText('Loading page 8'))).toBe(true);
    await act(async () => { release(blob('d1', 8)); });
  });

  it('drops the overlay and keeps the image when the next page fails', async () => {
    vi.mocked(fetchPageImage).mockImplementation(async (did, n) => {
      if (n === 8) throw new ApiError(500, 'boom', 'Page 8 failed', []);
      return blob(did, n);
    });
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    await vi.waitFor(() => expect(image().getAttribute('src')).toBe('blob:d1-7'));
    await userEvent.click(screen.getByRole('button', { name: 'Next' }));
    expect(await screen.findByText('Page 8 failed')).toBeTruthy();
    expect(screen.queryByText('Loading page 8')).toBeNull();
    expect(image().getAttribute('src')).toBe('blob:d1-7');
  });

  it('drops the first-page placeholder when that page fails', async () => {
    vi.mocked(fetchPageImage).mockRejectedValue(new ApiError(500, 'boom', 'Page 7 failed', []));
    setup();
    await userEvent.click(screen.getByRole('button', { name: 'Open 7' }));
    expect(await screen.findByText('Page 7 failed')).toBeTruthy();
    expect(screen.queryByText('Loading page 7')).toBeNull();
  });
});
