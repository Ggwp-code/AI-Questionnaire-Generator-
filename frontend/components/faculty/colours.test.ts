import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

// The theme's `warm` has shades only (50-300, border), so a bare `warm` class such as `border-warm` or
// `hover:bg-warm/40` produces no CSS at all.
const BARE_WARM = /-warm(?![-\w])/;

describe('colour classes', () => {
  it('never use the bare warm colour', () => {
    const dir = join(process.cwd(), 'components', 'faculty'); // tests run from frontend/
    const files = readdirSync(dir).filter((f) => f.endsWith('.tsx') && !f.includes('.test.'));
    const found: string[] = [];
    for (const [name, path] of [...files.map((f) => [f, join(dir, f)]), ['App.tsx', join(process.cwd(), 'App.tsx')]]) {
      readFileSync(path, 'utf8').split('\n').forEach((line, i) => { if (BARE_WARM.test(line)) found.push(`${name}:${i + 1}`); });
    }
    expect(found).toEqual([]);
  });
});
