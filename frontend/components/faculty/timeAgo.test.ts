import { describe, expect, it } from 'vitest';
import { timeAgo } from './timeAgo';

const now = new Date('2026-12-06T12:00:00Z');
const ago = (ms: number) => new Date(now.getTime() - ms).toISOString();
const MIN = 60_000;
const HOUR = 60 * MIN;
const DAY = 24 * HOUR;

describe('timeAgo', () => {
  it.each([
    [30_000, 'just now'], [MIN, '1 minute ago'], [2 * MIN, '2 minutes ago'], [HOUR, '1 hour ago'],
    [5 * HOUR, '5 hours ago'], [26 * HOUR, 'yesterday'], [3 * DAY, '3 days ago'],
  ])('%i ms ago reads %s', (ms, text) => {
    expect(timeAgo(ago(ms), now)).toBe(text);
  });

  it('reads just now for a time slightly in the future', () => {
    expect(timeAgo(ago(-5_000), now)).toBe('just now');
  });

  it('gives the date after a month', () => {
    const iso = ago(40 * DAY);
    expect(timeAgo(iso, now)).toBe(new Date(iso).toLocaleDateString());
  });
});
