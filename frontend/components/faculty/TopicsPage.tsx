import { useEffect, useState } from 'react';
import { createTopic, fetchDocumentPdf, listTopics, renameTopic } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Topic } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { openPdf } from './openPdf';

const SOURCE: Record<string, string> = {
  bookmark: 'From bookmarks', heading: 'From headings', faculty: 'Added by faculty',
};
const button = 'rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50';
const field = 'mt-1 block rounded-lg border border-warm px-3 py-2';

export default function TopicsPage({ sid }: { sid: string }) {
  const [topics, setTopics] = useState<Topic[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [editing, setEditing] = useState<{ id: string; title: string } | null>(null);
  const [newTitle, setNewTitle] = useState('');

  useEffect(() => {
    let live = true;
    listTopics(sid).then((t) => { if (live) { setTopics(t); setLoaded(true); } }, (e) => live && setError(e));
    return () => { live = false; };
  }, [sid]);

  const act = async (fn: () => Promise<void>) => {
    try { await fn(); setError(null); } catch (e) { setError(e as Error); }
  };

  const save = () => act(async () => {
    if (!editing) return;
    const updated = await renameTopic(editing.id, editing.title.trim());
    setTopics((ts) => ts.map((t) => (t.id === updated.id ? updated : t)));
    setEditing(null);
  });

  const add = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim()) return;
    void act(async () => {
      const created = await createTopic(sid, newTitle.trim());
      setTopics((ts) => [...ts, created]);
      setNewTitle('');
    });
  };

  return (
    <section className="space-y-4">
      <ErrorNotice error={error} />
      <div className="overflow-x-auto">
        <table className="w-full text-left text-sm text-ink">
          <thead>
            <tr><th className="py-2">Topic</th><th>Source</th><th>Pages</th><th /></tr>
          </thead>
          <tbody>
            {topics.map((t) => (
              <tr key={t.id} className="border-t border-warm align-top">
                <td className="py-2">
                  {editing?.id === t.id ? (
                    <label>
                      Topic title
                      <input value={editing.title} onChange={(e) => setEditing({ id: t.id, title: e.target.value })}
                        className={field} />
                    </label>
                  ) : t.title}
                </td>
                <td>{SOURCE[t.source] ?? t.source}</td>
                <td>{t.page_start != null && t.page_end != null &&
                  (t.page_start === t.page_end ? `Page ${t.page_start}` : `Pages ${t.page_start}-${t.page_end}`)}</td>
                <td className="space-x-2 whitespace-nowrap py-2">
                  {editing?.id === t.id ? (
                    <>
                      <button type="button" className={button} onClick={save}>Save</button>
                      <button type="button" className={button} onClick={() => setEditing(null)}>Cancel</button>
                    </>
                  ) : (
                    <>
                      {t.document_id && t.page_start != null && (
                        <button type="button" className={button}
                          onClick={() => act(() => openPdf(() => fetchDocumentPdf(t.document_id!), t.page_start!))}>
                          Open page
                        </button>
                      )}
                      <button type="button" className={button} onClick={() => setEditing({ id: t.id, title: t.title })}>Rename</button>
                    </>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {loaded && topics.length === 0 && <p className="py-4 text-ink/60">No topics yet.</p>}
      </div>
      <form onSubmit={add} className="flex flex-wrap items-end gap-3">
        <label className="text-sm text-ink">
          New topic
          <input value={newTitle} onChange={(e) => setNewTitle(e.target.value)} className={field} />
        </label>
        <button type="submit" className={button}>Add topic</button>
      </form>
    </section>
  );
}
