import { Fragment, useEffect, useState } from 'react';
import { createTopic, listTopics, renameTopic, setTopicHidden } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Topic } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { RowsPlaceholder } from './Skeleton';
import { InlineViewer, useViewer } from './PageViewer';

const SOURCE: Record<string, string> = {
  bookmark: 'From bookmarks', heading: 'From headings', model: 'Proposed by the model', faculty: 'Added by faculty',
};
const button = 'rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50 transition motion-safe:active:scale-[0.98]';
const field = 'mt-1 block rounded-lg border border-warm-border px-3 py-2';

export default function TopicsPage({ sid, onChanged }: { sid: string; onChanged?: () => void }) {
  const [topics, setTopics] = useState<Topic[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);
  const [editing, setEditing] = useState<{ id: string; title: string } | null>(null);
  const [newTitle, setNewTitle] = useState('');
  const viewer = useViewer();

  useEffect(() => {
    let live = true;
    listTopics(sid, true).then((t) => { if (live) { setTopics(t); setLoaded(true); } }, (e) => live && setError(e));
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

  const toggle = (id: string, hidden: boolean) => act(async () => {
    const updated = await setTopicHidden(id, hidden);
    setTopics((ts) => ts.map((t) => (t.id === updated.id ? updated : t)));
    onChanged?.();
  });

  const visible = topics.filter((t) => !t.hidden);
  const hidden = topics.filter((t) => t.hidden);

  const add = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim()) return;
    void act(async () => {
      const created = await createTopic(sid, newTitle.trim());
      setTopics((ts) => [...ts, created]);
      setNewTitle('');
      onChanged?.();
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
            {visible.map((t) => (
              <Fragment key={t.id}>
              <tr className="border-t border-warm-border align-top transition-colors hover:bg-warm-50">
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
                          onClick={() => viewer.open(t.document_id!, t.page_start!, `topic:${t.id}`)}>
                          Open page
                        </button>
                      )}
                      <button type="button" className={button} onClick={() => setEditing({ id: t.id, title: t.title })}>Rename</button>
                      <button type="button" className={button} onClick={() => toggle(t.id, true)}>Hide</button>
                    </>
                  )}
                </td>
              </tr>
              <InlineViewer owner={`topic:${t.id}`} colSpan={4} />
              </Fragment>
            ))}
          </tbody>
        </table>
        {!loaded && !error && <RowsPlaceholder label="Loading topics" />}
        {loaded && topics.length === 0 && <p className="py-4 text-ink/60">No topics yet. Upload a PDF or add one below.</p>}
      </div>
      {hidden.length > 0 && (
        <details className="text-sm text-ink">
          <summary className="cursor-pointer py-2">Hidden topics ({hidden.length})</summary>
          <ul className="space-y-2">
            {hidden.map((t) => (
              <li key={t.id} className="flex items-center gap-3">
                <span>{t.title}</span>
                <button type="button" className={button} onClick={() => toggle(t.id, false)}>Unhide</button>
              </li>
            ))}
          </ul>
        </details>
      )}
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
