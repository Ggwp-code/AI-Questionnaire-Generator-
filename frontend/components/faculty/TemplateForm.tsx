import { useEffect, useState } from 'react';
import { createTemplate, options } from '../../services/tribunalApi';
import type { ApiError } from '../../services/tribunalApi';
import type { Options, Template, TemplateSection } from '../../services/tribunalTypes';
import ErrorNotice from './ErrorNotice';

interface Row {
  title: string; question_type: string; bloom: string; difficulty: string;
  count: string; marks_each: string; answer_any: string; split: boolean; parts: string;
}
const blank = (): Row => ({
  title: '', question_type: '', bloom: '', difficulty: '', count: '1', marks_each: '1',
  answer_any: '', split: false, parts: '',
});
const field = 'mt-1 block rounded-lg border border-warm-border px-3 py-2';
const button = 'rounded-full bg-accent px-4 py-1.5 text-sm font-medium text-white hover:bg-accent-hover disabled:opacity-50 transition motion-safe:active:scale-[0.98]';

const partList = (r: Row) => r.parts.split(',').map((s) => s.trim()).filter(Boolean).map(Number);
const rowTotal = (r: Row) => (Number(r.marks_each) || 0) * (Number(r.answer_any) || Number(r.count) || 0);
// Returns the message for a bad split, or null when the row is fine or not split.
function partsProblem(r: Row): string | null {
  if (!r.split) return null;
  const p = partList(r);
  if (p.length === 0 || p.some((n) => !Number.isInteger(n) || n <= 0)) return 'Part marks must be positive whole numbers separated by commas.';
  const sum = p.reduce((a, b) => a + b, 0);
  return sum === Number(r.marks_each) ? null : `Part marks add up to ${sum} but marks each is ${r.marks_each}.`;
}

export default function TemplateForm({ onCreated }: { onCreated: (t: Template) => void }) {
  const [opts, setOpts] = useState<Options | null>(null);
  const [name, setName] = useState('');
  const [duration, setDuration] = useState('');
  const [instructions, setInstructions] = useState('');
  const [rows, setRows] = useState<Row[]>([blank()]);
  const [error, setError] = useState<ApiError | Error | null>(null);

  useEffect(() => {
    let live = true;
    options().then((o) => live && setOpts(o), (e) => live && setError(e));
    return () => { live = false; };
  }, []);

  const set = (i: number, patch: Partial<Row>) => setRows((rs) => rs.map((r, j) => (j === i ? { ...r, ...patch } : r)));
  const total = rows.reduce((a, r) => a + rowTotal(r), 0);
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState<string | null>(null);
  const invalid = rows.some(partsProblem);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!opts || invalid || busy) return;
    const emptyRow = rows.findIndex((r) => !r.title.trim());
    const problem = !name.trim() ? 'Template name is required.' : emptyRow >= 0 ? `Section ${emptyRow + 1} needs a title.` : null;
    setMissing(problem);
    if (problem) return;
    const sections: TemplateSection[] = rows.map((r) => ({
      title: r.title.trim(),
      question_type: r.question_type || opts.question_types[0]?.key,
      bloom: r.bloom || opts.bloom_levels[0]?.key,
      difficulty: r.difficulty || opts.difficulty_levels[0]?.key,
      count: Number(r.count),
      marks_each: Number(r.marks_each),
      answer_any: r.answer_any ? Number(r.answer_any) : null,
      parts: r.split ? partList(r) : null,
    }));
    const lines = instructions.split('\n').map((s) => s.trim()).filter(Boolean);
    setBusy(true);
    try {
      onCreated(await createTemplate(name.trim(), {
        sections, total_marks: total,
        ...(duration ? { duration_minutes: Number(duration) } : {}),
        ...(lines.length ? { instructions: lines } : {}),
      }));
      setError(null);
    } catch (err) {
      setError(err as Error);
    } finally {
      setBusy(false);
    }
  };

  const select = (label: string, i: number, key: 'question_type' | 'bloom' | 'difficulty', list: { key: string; label: string }[]) => (
    <label className="text-sm text-ink">
      {label}
      <select className={field} value={rows[i][key] || list[0]?.key || ''} onChange={(e) => set(i, { [key]: e.target.value })}>
        {list.map((c) => <option key={c.key} value={c.key}>{c.label}</option>)}
      </select>
    </label>
  );

  return (
    <form onSubmit={submit} className="space-y-4 rounded-xl border border-warm-border p-4">
      <ErrorNotice error={error} />
      {missing && <p role="alert" className="text-sm text-red-800">{missing}</p>}
      <label className="block text-sm text-ink">
        Template name
        <input value={name} onChange={(e) => setName(e.target.value)} className={field} />
      </label>
      <label className="block text-sm text-ink">
        Duration (minutes)
        <input type="number" min={1} value={duration} onChange={(e) => setDuration(e.target.value)} className={`${field} w-24`} />
      </label>
      <label className="block text-sm text-ink">
        Instructions (one per line)
        <textarea rows={3} value={instructions} onChange={(e) => setInstructions(e.target.value)} className={`${field} w-full`} />
      </label>
      {rows.map((r, i) => {
        const problem = partsProblem(r);
        return (
          <fieldset key={i} className="space-y-2 border-t border-warm-border pt-3">
            <legend className="text-sm font-medium text-ink">Section {i + 1}</legend>
            <div className="flex flex-wrap items-end gap-3">
              <label className="text-sm text-ink">
                Section title
                <input value={r.title} onChange={(e) => set(i, { title: e.target.value })} className={field} />
              </label>
              {opts && select('Question type', i, 'question_type', opts.question_types)}
              {opts && select('Bloom level', i, 'bloom', opts.bloom_levels)}
              {opts && select('Difficulty', i, 'difficulty', opts.difficulty_levels)}
              <label className="text-sm text-ink">
                Count
                <input type="number" min={1} value={r.count} onChange={(e) => set(i, { count: e.target.value })} className={`${field} w-24`} />
              </label>
              <label className="text-sm text-ink">
                Marks each
                <input type="number" min={1} value={r.marks_each} onChange={(e) => set(i, { marks_each: e.target.value })} className={`${field} w-24`} />
              </label>
              <label className="text-sm text-ink">
                Answer any
                <input type="number" min={1} value={r.answer_any} onChange={(e) => set(i, { answer_any: e.target.value })} className={`${field} w-24`} />
              </label>
            </div>
            <label className="flex items-center gap-2 text-sm text-ink">
              <input type="checkbox" checked={r.split} onChange={(e) => set(i, { split: e.target.checked })} />
              Split into parts
            </label>
            {r.split && (
              <label className="block text-sm text-ink">
                Part marks
                <input value={r.parts} onChange={(e) => set(i, { parts: e.target.value })} className={field} />
              </label>
            )}
            {problem && <p role="alert" className="text-sm text-red-800">{problem}</p>}
            {rows.length > 1 && (
              <button type="button" className={button} onClick={() => setRows((rs) => rs.filter((_, j) => j !== i))}>Remove section</button>
            )}
          </fieldset>
        );
      })}
      <p className="text-sm font-medium text-ink">Total marks: {total}</p>
      <div className="flex gap-2">
        <button type="button" className={button} onClick={() => setRows((rs) => [...rs, blank()])}>Add section</button>
        <button type="submit" className={button} disabled={!opts || busy}>Save template</button>
      </div>
    </form>
  );
}
