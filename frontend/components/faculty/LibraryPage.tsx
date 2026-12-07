import { Fragment, useCallback, useEffect, useRef, useState } from 'react';
import { listDocuments, options, reprocessDocument, uploadDocument } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { DocumentInfo } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import StatusBadge from './StatusBadge';
import { RowsPlaceholder, Spinner } from './Skeleton';
import { InlineViewer, useViewer } from './PageViewer';
import { seconds } from './seconds';
import { usePolling } from './usePolling';

const busy = (d: DocumentInfo) => d.status === 'queued' || d.status === 'processing';
export const noUsablePages = (d: DocumentInfo) => !!d.page_count && d.excluded_pages.length >= d.page_count;
const button = 'rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50 transition motion-safe:active:scale-[0.98]';

export default function LibraryPage({ sid, onChanged }: { sid: string; onChanged?: () => void }) {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  // A poll must not wipe a refused upload or Open, so list and action errors are kept apart.
  const [listError, setListError] = useState<ApiError | Error | null>(null);
  const [actionError, setActionError] = useState<ApiError | Error | null>(null);
  const [uploading, setUploading] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [fileKey, setFileKey] = useState(0); // remounting the input is how a file input is cleared
  const [languages, setLanguages] = useState('');
  const [placeholder, setPlaceholder] = useState('');
  const viewer = useViewer();

  const [loaded, setLoaded] = useState(false);
  // Topics arrive when processing finishes, so a drop in busy documents is a change the header must see.
  const busyCount = useRef<number | null>(null);
  const changed = useRef(onChanged);
  changed.current = onChanged;

  const refresh = useCallback(async () => {
    try {
      const list = await listDocuments(sid);
      const nowBusy = list.filter(busy).length;
      if (busyCount.current !== null && nowBusy < busyCount.current) changed.current?.();
      busyCount.current = nowBusy;
      setDocs(list);
      setLoaded(true);
      setListError(null);
    } catch (err) {
      setListError(err as Error);
    }
  }, [sid]);

  useEffect(() => { void refresh(); }, [refresh]);
  useEffect(() => {
    options().then((o) => setPlaceholder(o.default_ocr_languages.join(', '))).catch((err) => setActionError(err as Error));
  }, []);
  usePolling(refresh, docs.some(busy));

  const act = async (run: () => Promise<unknown>) => {
    setActionError(null);
    try {
      await run();
      await refresh();
    } catch (err) {
      setActionError(err as Error);
    }
  };

  const upload = (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    const langs = languages.split(',').map((l) => l.trim()).filter(Boolean);
    setUploading(true);
    void act(async () => {
      await uploadDocument(sid, file, langs.length ? langs : undefined);
      onChanged?.();
      setFile(null);
      setLanguages('');
      setFileKey((k) => k + 1);
    }).finally(() => setUploading(false));
  };

  return (
    <div className="space-y-6">
      <form onSubmit={upload} className="flex flex-wrap items-end gap-3">
        <label className="text-sm text-ink">
          PDF file
          <input key={fileKey} type="file" accept="application/pdf" onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            className="mt-1 block text-sm" />
        </label>
        <label className="text-sm text-ink">
          OCR languages
          <input value={languages} placeholder={placeholder} onChange={(e) => setLanguages(e.target.value)}
            className="mt-1 block rounded-lg border border-warm-border px-3 py-2" />
        </label>
        <button type="submit" disabled={!file || uploading} className={`${button} inline-flex items-center gap-1`}>
          {uploading ? <><Spinner />Uploading...</> : 'Upload'}
        </button>
      </form>
      <ErrorNotice error={actionError} />
      <ErrorNotice error={listError} />
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm text-ink">
          <thead>
            <tr className="border-b border-warm-border font-display">
              <th className="py-2 pr-4">File</th><th className="pr-4">Status</th>
              <th className="pr-4">Pages</th><th className="pr-4">Notes</th><th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <Fragment key={d.id}>
              <tr className="border-b border-warm-border align-top transition-colors hover:bg-warm-50">
                <td className="py-2 pr-4">{d.filename}</td>
                <td className="pr-4"><StatusBadge status={d.status} /></td>
                <td className="pr-4">{d.page_count ?? ''}</td>
                <td className="pr-4 space-y-1">
                  {d.searchable_seconds != null && <p>Searchable after {seconds(d.searchable_seconds)} s</p>}
                  {d.error && <p className="text-red-800">{d.error}</p>}
                  {noUsablePages(d) && <p>No usable pages: every page was kept out of evidence.</p>}
                  {d.excluded_pages.length > 0 && <p>Pages kept out of evidence: {d.excluded_pages.join(', ')}</p>}
                </td>
                <td className="space-x-2 whitespace-nowrap">
                  <button type="button" className={button}
                    onClick={() => viewer.open(d.id, 1, `document:${d.id}`)}>Open</button>
                  <button type="button" className={button} disabled={busy(d)}
                    onClick={() => act(() => reprocessDocument(d.id))}>Reprocess</button>
                </td>
              </tr>
              <InlineViewer owner={`document:${d.id}`} colSpan={5} />
              </Fragment>
            ))}
          </tbody>
        </table>
        {!loaded && !listError && <RowsPlaceholder label="Loading documents" />}
        {loaded && !listError && docs.length === 0 && (
          <p className="py-4 text-ink/60">No documents yet. Upload a PDF to start.</p>
        )}
      </div>
    </div>
  );
}
