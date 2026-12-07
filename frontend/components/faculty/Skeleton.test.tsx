import { cleanup, render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it } from 'vitest';
import { Loading, Skeleton, Spinner } from './Skeleton';

afterEach(cleanup);

describe('loading primitives', () => {
  it('announce loading once and hide the shapes from assistive tech', () => {
    const { container } = render(<Loading label="Loading documents"><Skeleton className="h-4" /><Skeleton /></Loading>);
    expect(screen.getByRole('status').textContent).toBe('Loading documents');
    const shapes = container.querySelectorAll('.skeleton');
    expect(shapes).toHaveLength(2);
    shapes.forEach((s) => expect(s.getAttribute('aria-hidden')).toBe('true'));
  });

  it('keep the spinner decorative and still when motion is reduced', () => {
    const { container } = render(<Spinner />);
    const svg = container.querySelector('svg')!;
    expect(svg.getAttribute('aria-hidden')).toBe('true');
    expect(svg.getAttribute('class')).toMatch(/motion-safe:animate-spin/);
  });
});
