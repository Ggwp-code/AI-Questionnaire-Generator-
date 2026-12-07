import type { ReactNode } from 'react';
import { Loader2 } from 'lucide-react';

/** A grey shape standing in for content that is loading; the sweep is in index.html and stops for reduced motion. */
export function Skeleton({ className = '' }: { className?: string }) {
  return <div aria-hidden="true" className={`skeleton rounded-md ${className}`} />;
}

/** Wraps placeholder shapes and announces `label` once to assistive tech. */
export function Loading({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="status">
      <span className="sr-only">{label}</span>
      {children}
    </div>
  );
}

export function Spinner({ className = 'h-4 w-4' }: { className?: string }) {
  return <Loader2 aria-hidden="true" className={`${className} motion-safe:animate-spin`} />;
}

/** Placeholder table rows for a list that is loading. */
export function RowsPlaceholder({ label, rows = 3 }: { label: string; rows?: number }) {
  return (
    <Loading label={label}>
      <div className="space-y-2 py-2">
        {Array.from({ length: rows }, (_, i) => <Skeleton key={i} className="h-9 w-full" />)}
      </div>
    </Loading>
  );
}
