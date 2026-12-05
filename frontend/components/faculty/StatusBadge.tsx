const NEUTRAL = 'bg-warm-100 text-ink'; // the theme's warm has shades only, no plain colour
const BUSY = 'bg-accent/15 text-accent-hover'; // the darker orange keeps small text readable
const GOOD = 'bg-green-100 text-green-800';
const WARN = 'bg-amber-100 text-amber-900';
const BAD = 'bg-red-100 text-red-800';

// Statuses of documents, papers and questions; every label is text, so colour is never the only signal.
const STATUS: Record<string, [string, string]> = {
  queued: ['Queued', NEUTRAL], pending: ['Pending', NEUTRAL],
  processing: ['Processing', BUSY], running: ['Generating', BUSY],
  ready: ['Ready', GOOD], drafted: ['Drafted', GOOD], approved: ['Approved', GOOD],
  needs_review: ['Needs review', WARN], evidence_gap: ['Evidence gap', WARN],
  failed: ['Failed', BAD],
};

export default function StatusBadge({ status }: { status: string }) {
  const [label, tone] = STATUS[status] ?? [status, NEUTRAL];
  return <span className={`inline-block rounded-full px-2.5 py-0.5 text-xs font-medium ${tone}`}>{label}</span>;
}
