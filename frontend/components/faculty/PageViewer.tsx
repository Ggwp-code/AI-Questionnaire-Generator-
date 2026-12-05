import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import type { KeyboardEvent, PointerEvent, ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Maximize2, Minus, X } from 'lucide-react';
import { fetchPageImage, getDocument } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { DocumentInfo } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';

type Mode = 'inline' | 'floating' | 'minimized';
export interface ViewerState { documentId: string; page: number; owner: string; mode: Mode }

interface Viewer {
  state: ViewerState | null;
  doc: DocumentInfo | null;
  shown: { page: number; url: string } | null;
  error: ApiError | Error | null;
  open(documentId: string, page: number, owner: string): void;
  close(): void;
  setMode(mode: Mode): void;
  go(page: number): void;
  releaseOwner(owner: string): void;
}

const ViewerContext = createContext<Viewer | null>(null);

export function useViewer(): Viewer {
  const v = useContext(ViewerContext);
  if (!v) throw new Error('useViewer must be used inside ViewerProvider');
  return v;
}

const button = 'inline-flex items-center gap-1 rounded-full border border-warm-border px-3 py-1 text-sm hover:bg-warm-100 disabled:opacity-40';
const icon = 'h-4 w-4';

/** One page viewer for the whole app: in place under what opened it, floating, or minimized. */
export function ViewerProvider({ children }: { children: ReactNode }) {
  const [state, setState] = useState<ViewerState | null>(null);
  const [doc, setDoc] = useState<DocumentInfo | null>(null);
  const [shown, setShown] = useState<{ page: number; url: string } | null>(null);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const cache = useRef(new Map<number, string>()); // page -> object URL, for the open document only
  const openDoc = useRef<string | null>(null);
  const latest = useRef(0); // only the newest page request may show its image
  const current = useRef(state);
  current.current = state;

  const forget = useCallback(() => {
    cache.current.forEach((url) => URL.revokeObjectURL(url));
    cache.current.clear();
  }, []);
  const open = useCallback((documentId: string, page: number, owner: string) => {
    if (openDoc.current !== documentId) {
      forget();
      openDoc.current = documentId;
      setDoc(null);
      setShown(null);
    }
    setError(null);
    setState({ documentId, page, owner, mode: 'inline' });
  }, [forget]);
  const close = useCallback(() => {
    forget();
    openDoc.current = null;
    setState(null);
    setDoc(null);
    setShown(null);
    setError(null);
  }, [forget]);
  const setMode = useCallback((mode: Mode) => setState((s) => (s ? { ...s, mode } : s)), []);
  const go = useCallback((page: number) => setState((s) => (s ? { ...s, page } : s)), []);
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
    getDocument(did).then((d) => live && setDoc(d), (e) => live && setError(e));
    return () => { live = false; };
  }, [did]);
  useEffect(() => {
    if (!did || !page) return;
    const mine = ++latest.current;
    const cached = cache.current.get(page);
    if (cached) {
      setShown({ page, url: cached });
      return;
    }
    fetchPageImage(did, page).then((blob) => {
      if (openDoc.current !== did) return; // the viewer moved to another document meanwhile
      const url = URL.createObjectURL(blob);
      cache.current.set(page, url);
      if (latest.current === mine) {
        setShown({ page, url });
        setError(null);
      }
    }, (e) => { if (latest.current === mine) setError(e); });
  }, [did, page]);

  const value = useMemo(() => ({ state, doc, shown, error, open, close, setMode, go, releaseOwner }),
    [state, doc, shown, error, open, close, setMode, go, releaseOwner]);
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
  const { v, s, canPrev, canNext, name } = usePaging();
  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <ErrorNotice error={v.error} />
      <div className="min-h-0 flex-1 overflow-auto">
        {v.shown && (
          <img src={v.shown.url} alt={`Page ${v.shown.page} of ${name}`}
            className={`mx-auto w-auto rounded-lg border border-warm-border bg-white ${tall ? 'max-h-full' : 'max-h-[70vh]'}`} />
        )}
      </div>
      {v.shown?.page !== s.page && !v.error && <p role="status" className="text-sm text-ink/60">Loading page {s.page}</p>}
      <div className="flex items-center justify-between">
        <button type="button" className={button} disabled={!canPrev} onClick={() => v.go(s.page - 1)}>
          <ChevronLeft aria-hidden="true" className={icon} />Prev
        </button>
        <button type="button" className={button} disabled={!canNext} onClick={() => v.go(s.page + 1)}>
          Next<ChevronRight aria-hidden="true" className={icon} />
        </button>
      </div>
    </div>
  );
}

/** The in-place panel, shown only while the open viewer is in place and belongs to `owner`. */
export function InlineViewer({ owner }: { owner: string }) {
  const v = useViewer();
  const { releaseOwner } = v;
  useEffect(() => () => releaseOwner(owner), [owner, releaseOwner]);
  if (!v.state || v.state.owner !== owner || v.state.mode !== 'inline') return null;
  return <InlinePanel />;
}

function InlinePanel() {
  const { v, s, count, onKeyDown, name, label } = usePaging();
  return (
    <section aria-label={label} onKeyDown={onKeyDown}
      className="mt-3 space-y-3 rounded-2xl border border-warm-border bg-surface p-4 shadow-sm">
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

  const down = (e: PointerEvent) => {
    if (!wide || !box.current) return;
    const r = box.current.getBoundingClientRect();
    grab.current = { dx: e.clientX - r.left, dy: e.clientY - r.top };
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    if (!grab.current || !box.current) return;
    const r = box.current.getBoundingClientRect();
    setPos({
      x: Math.min(Math.max(0, e.clientX - grab.current.dx), Math.max(0, window.innerWidth - r.width)),
      y: Math.min(Math.max(0, e.clientY - grab.current.dy), Math.max(0, window.innerHeight - r.height)),
    });
  };
  const up = () => { grab.current = null; };

  const style = wide
    ? { left: pos?.x ?? '20vw', top: pos?.y ?? '6vh', width: 'min(60vw, 900px)', height: 'min(85vh, 1100px)' }
    : undefined;
  return (
    <div ref={box} role="dialog" aria-label={label} tabIndex={-1} onKeyDown={onKeyDown} style={style}
      className="fixed inset-0 z-50 flex flex-col gap-3 bg-surface p-4 shadow-2xl outline-none sm:inset-auto sm:resize sm:overflow-hidden sm:rounded-2xl sm:border sm:border-warm-border">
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
  return (
    <div className="fixed inset-x-0 bottom-0 z-50 flex items-center gap-3 bg-surface px-4 py-3 shadow-lg sm:inset-x-auto sm:bottom-4 sm:right-4 sm:rounded-full sm:border sm:border-warm-border">
      <span className="text-sm">{name}, page {s.page}</span>
      <button type="button" className={button} onClick={() => v.setMode('floating')}>
        <Maximize2 aria-hidden="true" className={icon} />Restore
      </button>
      <button type="button" className={button} onClick={v.close}><X aria-hidden="true" className={icon} />Close</button>
    </div>
  );
}
