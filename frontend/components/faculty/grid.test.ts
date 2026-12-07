import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

const html = readFileSync(join(process.cwd(), 'index.html'), 'utf8'); // tests run from frontend/

describe('background grid', () => {
  it('centres each 6 px dot on its 1 px line crossing', () => {
    const rule = html.match(/\.pulse-dot\s*\{[^}]*\}/)![0];
    expect(rule).toMatch(/margin:\s*-2\.5px 0 0 -2\.5px/);
  });

  it('stops moving when motion is reduced', () => {
    const block = html.match(/@media \(prefers-reduced-motion: reduce\)\s*\{[\s\S]*?\}\s*\}/)?.[0] ?? '';
    for (const selector of ['.pulse-line::after', '.pulse-line-v::after', '.pulse-dot']) expect(block).toContain(selector);
    expect(block).toMatch(/animation:\s*none/);
  });
});
