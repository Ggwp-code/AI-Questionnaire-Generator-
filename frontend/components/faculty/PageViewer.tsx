import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import type { KeyboardEvent, MouseEvent, PointerEvent, ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Maximize2, Minus, X } from 'lucide-react';
import { fetchPageImage, getDocument } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { DocumentInfo } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { Loading, Skeleton, Spinner } from './Skeleton';

type Mode = 'inline' | 'floating' | 'minimized';
export interface ViewerState { documentId: string; page: number; owner: string; mode: Mode }

interface Viewer {
  state: ViewerState | null;
  doc: DocumentInfo | null;
  shown: { page: number; url: string } | null;
  docError: ApiError | Error | null;
  pageError: ApiError | Error | null;
  open(documentId: string, page: number, owner: string): void;
  close(): void;
  setMode(mode: Mode): void;
  go(page: number): void;
  releaseOwner(owner: string): void;
}

const ViewerContext = createContext<Viewer | null>(null);
const CACHED_PAGES = 20;

export function useViewer(): Viewer {
  const v = useContext(ViewerContext);
  if (!v) throw new Error('useViewer must be used inside ViewerProvider');
  return v;
}

/** Keeps a window of `size` inside a viewport; a window larger than the viewport sits at its top left. */
export function clampToViewport(pos: { x: number; y: number }, size: { width: number; height: number },
  viewport: { width: number; height: number }) {
  return {
    x: Math.min(Math.max(0, pos.x), Math.max(0, viewport.width - size.width)),
    y: Math.min(Math.max(0, pos.y), Math.max(0, viewport.height - size.height)),
  };
}

const button = 'inline-flex items-center gap-1 rounded-full border border-warm-border px-3 py-1 text-sm hover:bg-warm-100 disabled:opacity-40 transition motion-safe:active:scale-[0.98]';
const icon = 'h-4 w-4';

/** One page viewer for the whole app: in place under what opened it, floating, or minimized. */
export function ViewerProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<ViewerState | null>(null);
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [shown, setShown] = useState<{ page: number; url: string } | null>(null);
  const [docError, setDocError] = useState<ApiError | Error | null>(null);
  const [pageError, setPageError] = useState<ApiError | Error | null>(null);
  const cache = useRef(new Map<number, string>()); // page -> object URL for the open document, oldest first
  const openDoc = useRef<string | null>(null);
  const inFlight = useRef(false); // one page request at a time; the newest selection is fetched when it settles
  const failed = useRef<number | null>(null); // a page whose request failed is not retried until left
  const opener = useRef<HTMLElement | null>(null);
  const current = useRef(state);
  current.current = state;

  const forget = useCallback(() => {
    cache.current.forEach((url) => URL.revokeObjectURL(url));
    cache.current.clear();
  }, []);
  const remember = (page: number, url: string) => {
    cache.current.set(page, url);
    while (cache.current.size > CACHED_PAGES) {
      const [oldest, old] = cache.current.entries().next().value as [number, string];
      cache.current.delete(oldest);
      URL.revokeObjectURL(old);
    }
  };

  const load = useCallback(() => {
    const s = current.current;
    if (!s || openDoc.current !== s.documentId) return;
    const { documentId: did, page } = s;
    const cached = cache.current.get(page);
    if (cached) {
      cache.current.delete(page); // most recently used last
      cache.current.set(page, cached);
      setShown({ page, url: cached });
      setPageError(null);
      return;
    }
    if (inFlight.current || failed.current === page) return;
    inFlight.current = true;
    fetchPageImage(did, page).then((blob) => {
      if (openDoc.current === did && !cache.current.has(page)) remember(page, URL.createObjectURL(blob));
    }, (e) => {
      if (openDoc.current === did && current.current?.page === page) {
        failed.current = page;
        setPageError(e);
      }
    }).finally(() => {
      inFlight.current = false;
      load();
    });
  }, []);

  const open = useCallback((documentId: string, page: number, owner: string) => {
    opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (openDoc.current !== documentId) {
      forget();
      openDoc.current = documentId;
      setDoc(null);
      setShown(null);
      setDocError(null);
    }
    failed.current = null;
    setPageError(null);
    setState({ documentId, page, owner, mode: 'inline' });
  }, [forget]);
  const close = useCallback(() => {
    forget();
    openDoc.current = null;
    setState(null);
    setDoc(null);
    setShown(null);
    setDocError(null);
    setPageError(null);
    if (opener.current?.isConnected) opener.current.focus();
  }, [forget]);
  const setMode = useCallback((mode: Mode) => setState((s) => (s ? { ...s, mode } : s)), []);
  const go = useCallback((page: number) => {
    failed.current = null;
    setPageError(null);
    setState((s) => (s ? { ...s, page } : s));
  }, []);
  const releaseOwner = useCallback((owner: string) => {
    const s = current.current;
    if (s && s.mode === 'inline' && s.owner === owner) close();
  }, [close]);

  useEffect(() => forget, [forget]);

  const did = state?.documentId;
  const page = state?.page;
  useEffect(() => {
    if (!did) return;
    let live = true;
    getDocument(did).then((d) => live && setDoc(d), (e) => live && setDocError(e));
    return () => { live = false; };
  }, [did]);
  useEffect(() => { load(); }, [did, page, load]);

  const value = useMemo(() => ({ state, doc, shown, docError, pageError, open, close, setMode, go, releaseOwner }),
    [state, doc, shown, docError, pageError, open, close, setMode, go, releaseOwner]);
  return (
    <ViewerContext.Provider value={value}>
      {children}
      {state?.mode === 'floating' && <FloatingViewer />}
      {state?.mode === 'minimized' && <MinimizedBar />}
    </ViewerContext.Provider>
  );
}

function usePaging() {
  const v = useViewer();
  const s = v.state!;
  const count = v.doc?.page_count ?? null;
  const canPrev = s.page > 1;
  const canNext = count !== null && s.page < count;
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === 'ArrowLeft' && canPrev) v.go(s.page - 1);
    else if (e.key === 'ArrowRight' && canNext) v.go(s.page + 1);
    else if (e.key === 'Escape' && s.mode === 'floating') v.close();
  };
  const name = v.doc?.filename ?? 'Document';
  return { v, s, count, canPrev, canNext, onKeyDown, name, label: `${name}, page ${s.page} of ${count ?? '...'}` };
}

function PageBody({ tall }: { tall?: boolean }) {
  const { v, s, count, canPrev, canNext, name } = usePaging();
  const loadingNext = !!v.shown && v.shown.page !== s.page && !v.pageError;
  // Moving onto the first or last page disables the button just pressed; keep focus in the viewer instead.
  const step = (e: MouseEvent<HTMLButtonElement>, to: number) => {
    if (to === 1 || to === count) (e.currentTarget.closest('section[aria-label], [role="dialog"]') as HTMLElement | null)?.focus();
    v.go(to);
  };
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <ErrorNotice error={v.docError} />
      <ErrorNotice error={v.pageError} />
      <div className="min-h-0 flex-1 overflow-auto">
        {v.shown ? (
          // the wrapper shrinks to the image, so the badge sits on the page's own corner
          <div className={`relative mx-auto w-fit ${tall ? 'h-full' : ''}`}>
            <img src={v.shown.url} alt={`Page ${v.shown.page} of ${name}`}
              className={`w-auto rounded-lg border border-warm-border bg-white transition-opacity ${tall ? 'max-h-full' : 'max-h-[70vh]'} ${loadingNext ? 'opacity-50' : ''}`} />
            {loadingNext && (
              <div role="status" className="absolute right-3 top-3 inline-flex items-center gap-2 rounded-full bg-surface/90 px-3 py-1 text-sm shadow">
                <Spinner />Loading page {s.page}
              </div>
            )}
          </div>
        ) : !v.pageError && (
          <Loading label={`Loading page ${s.page}`}><Skeleton className="mx-auto aspect-[3/4] w-full max-w-md rounded-lg" /></Loading>
        )}
      </div>
      <div className="flex items-center justify-between">
        <button type="button" className={button} disabled={!canPrev} onClick={(e) => step(e, s.page - 1)}>
          <ChevronLeft aria-hidden="true" className={icon} />Prev
        </button>
        <button type="button" className={button} disabled={!canNext} onClick={(e) => step(e, s.page + 1)}>
          Next<ChevronRight aria-hidden="true" className={icon} />
        </button>
      </div>
    </div>
  );
}

/**
 * The in-place panel, shown only while the open viewer is in place and belongs to `owner`. Mount it with its
 * place (it renders nothing when idle) rather than only once it is open: React StrictMode's extra mount cycle
 * would otherwise close it at once. In a table, pass `colSpan` and it renders its own full-width row.
 */
export function InlineViewer({ owner, colSpan }: { owner: string; colSpan?: number }) {
  const v = useViewer();
  const { releaseOwner } = v;
  useEffect(() => () => releaseOwner(owner), [owner, releaseOwner]);
  if (!v.state || v.state.owner !== owner || v.state.mode !== 'inline') return null;
  return colSpan ? <tr><td colSpan={colSpan} className="pb-3"><InlinePanel /></td></tr> : <InlinePanel />;
}

function InlinePanel() {
  const { v, s, count, onKeyDown, name, label } = usePaging();
  return (
    <section aria-label={label} tabIndex={-1} onKeyDown={onKeyDown}
      className="mt-3 space-y-3 rounded-2xl border border-warm-border bg-surface p-4 shadow-sm outline-none motion-safe:animate-pop">
      <header className="flex flex-wrap items-center gap-3">
        <span className="font-medium">{name}</span>
        <span className="text-sm text-ink/70">Page {s.page} of {count ?? '...'}</span>
        <span className="ml-auto flex gap-2">
          <button type="button" className={button} onClick={() => v.setMode('floating')}>
            <Maximize2 aria-hidden="true" className={icon} />Enlarge
          </button>
          <button type="button" className={button} onClick={v.close}><X aria-hidden="true" className={icon} />Close</button>
        </span>
      </header>
      <PageBody />
    </section>
  );
}

function FloatingViewer() {
  const { v, s, count, onKeyDown, name, label } = usePaging();
  const box = useRef<HTMLDivElement>(null);
  const grab = useRef<{ dx: number; dy: number } | null>(null);
  const [pos, setPos] = useState<{ x: number; y: number } | null>(null);
  // Below the sm breakpoint the window is a full-screen sheet: no dragging, no resizing.
  const wide = typeof window.matchMedia === 'function' ? window.matchMedia('(min-width: 640px)').matches : true;

  useEffect(() => { box.current?.focus(); }, []);
  useEffect(() => {
    const keepInside = () => {
      if (!box.current) return;
      const r = box.current.getBoundingClientRect();
      setPos((p) => p && clampToViewport(p, r, { width: window.innerWidth, height: window.innerHeight }));
    };
    window.addEventListener('resize', keepInside);
    return () => window.removeEventListener('resize', keepInside);
  }, []);

  const down = (e: PointerEvent) => {
    // A press on a title-bar button is a click, not a drag: capturing it would steal the click.
    if (!wide || !box.current || (e.target as Element).closest('button')) return;
    const r = box.current.getBoundingClientRect();
    grab.current = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    if (!grab.current || !box.current) return;
    const r = box.current.getBoundingClientRect();
    setPos(clampToViewport({ x: e.clientX - grab.current.dx, y: e.clientY - grab.current.dy }, r,
      { width: window.innerWidth, height: window.innerHeight }));
  };
  const up = () => { grab.current = null; };

  const style = wide
    ? { left: pos?.x ?? '20vw', top: pos?.y ?? '6vh', width: 'min(60vw, 900px)', height: 'min(85vh, 1100px)' }
    : undefined;
  return (
    <div ref={box} role="dialog" aria-label={label} tabIndex={-1} onKeyDown={onKeyDown} style={style}
      className="fixed inset-0 z-50 flex flex-col gap-3 bg-surface p-4 shadow-2xl outline-none motion-safe:animate-pop sm:inset-auto sm:resize sm:overflow-hidden sm:rounded-2xl sm:border sm:border-warm-border">
      <header onPointerDown={down} onPointerMove={move} onPointerUp={up} style={{ touchAction: 'none' }}
        className="flex cursor-move select-none flex-wrap items-center gap-3">
        <span className="font-medium">{name}</span>
        <span className="text-sm text-ink/70">Page {s.page} of {count ?? '...'}</span>
        <span className="ml-auto flex gap-2">
          <button type="button" className={button} onClick={() => v.setMode('minimized')}>
            <Minus aria-hidden="true" className={icon} />Minimize
          </button>
          <button type="button" className={button} onClick={v.close}><X aria-hidden="true" className={icon} />Close</button>
        </span>
      </header>
      <PageBody tall />
    </div>
  );
}

function MinimizedBar() {
  const { v, s, name } = usePaging();
  const restore = useRef<HTMLButtonElement>(null);
  useEffect(() => { restore.current?.focus(); }, []);
  return (
    <div className="fixed inset-x-0 bottom-0 z-50 flex items-center gap-3 bg-surface px-4 py-3 shadow-lg motion-safe:animate-pop sm:inset-x-auto sm:bottom-4 sm:right-4 sm:rounded-full sm:border sm:border-warm-border">
      <span className="text-sm">{name}, page {s.page}</span>
      <button ref={restore} type="button" className={button} onClick={() => v.setMode('floating')}>
        <Maximize2 aria-hidden="true" className={icon} />Restore
      </button>
      <button type="button" className={button} onClick={v.close}><X aria-hidden="true" className={icon} />Close</button>
    </div>
  );
}
