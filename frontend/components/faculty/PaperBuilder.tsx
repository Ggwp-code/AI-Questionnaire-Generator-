import { useEffect, useState } from 'react';
import { createPaper, listDocuments, listTemplates, listTopics } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { DocumentInfo, Template, Topic } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';
import { noUsablePages } from './LibraryPage';
import TemplateForm from './TemplateForm';

const field = 'mt-1 block rounded-lg border border-warm-border px-3 py-2';
const button = 'rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50 transition motion-safe:active:scale-[0.98]';

export default function PaperBuilder({ sid, onCreated }: { sid: string; onCreated: (pid: string) => void }) {
  const [templates, setTemplates] = useState<Template[]>([]);
  const [topics, setTopics] = useState<Topic[]>([]);
  const [books, setBooks] = useState<DocumentInfo[]>([]);
  const [templateId, setTemplateId] = useState('');
  const [topicIds, setTopicIds] = useState<string[]>([]);
  const [bookIds, setBookIds] = useState<string[]>([]);
  const [title, setTitle] = useState('');
  const [examTitle, setExamTitle] = useState('');
  const [newTemplate, setNewTemplate] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | Error | null>(null);

  useEffect(() => {
    let live = true;
    Promise.all([listTemplates(), listTopics(sid), listDocuments(sid)]).then(([tp, tc, docs]) => {
      if (!live) return;
      const ready = docs.filter((d) => d.status === 'ready' && !noUsablePages(d));
      setTemplates(tp);
      setTemplateId((cur) => cur || tp[0]?.id || '');
      setTopics(tc);
      setBooks(ready);
      setBookIds(ready.map((d) => d.id));
    }, (e) => live && setError(e));
    return () => { live = false; };
  }, [sid]);

  const toggle = (list: string[], id: string) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    try {
      const { paper_id } = await createPaper({
        subject_id: sid, template_id: templateId, topic_ids: topicIds, document_ids: bookIds, title: title.trim(),
        ...(examTitle.trim() ? { exam_title: examTitle.trim() } : {}),
      });
      setError(null);
      onCreated(paper_id);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <form onSubmit={submit} className="space-y-4 rounded-xl border border-warm-border p-4">
        <ErrorNotice error={error} />
        <label className="block text-sm text-ink">
          Paper title
          <input value={title} onChange={(e) => setTitle(e.target.value)} className={field} />
        </label>
        <label className="block text-sm text-ink">
          Exam title
          <input value={examTitle} onChange={(e) => setExamTitle(e.target.value)} placeholder="Mid-semester examination, December 2026" className={`${field} w-full`} />
        </label>
        <label className="block text-sm text-ink">
          Template
          <select value={templateId} onChange={(e) => setTemplateId(e.target.value)} className={field}>
            {templates.map((t) => <option key={t.id} value={t.id}>{`${t.name} (version ${t.version})`}</option>)}
          </select>
        </label>
        <fieldset>
          <legend className="text-sm font-medium text-ink">Topics</legend>
          {topics.map((t) => (
            <label key={t.id} className="block text-sm text-ink">
              <input type="checkbox" checked={topicIds.includes(t.id)} onChange={() => setTopicIds((l) => toggle(l, t.id))} /> {t.title}
            </label>
          ))}
        </fieldset>
        <fieldset>
          <legend className="text-sm font-medium text-ink">Books</legend>
          {books.map((d) => (
            <label key={d.id} className="block text-sm text-ink">
              <input type="checkbox" checked={bookIds.includes(d.id)} onChange={() => setBookIds((l) => toggle(l, d.id))} /> {d.filename}
            </label>
          ))}
        </fieldset>
        <button type="submit" className={button} disabled={busy || !templateId || !title.trim()}>Generate paper</button>
      </form>
      {newTemplate ? (
        <TemplateForm onCreated={(t) => {
          setTemplates((l) => [...l, t]);
          setTemplateId(t.id);
          setNewTemplate(false);
        }} />
      ) : (
        <button type="button" className={button} onClick={() => setNewTemplate(true)}>Create a template</button>
      )}
    </div>
  );
}
