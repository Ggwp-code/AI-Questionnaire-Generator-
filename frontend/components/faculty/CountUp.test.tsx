import { act, cleanup, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import CountUp from './CountUp';

const motion = (reduce: boolean) =>
  vi.stubGlobal('matchMedia', vi.fn(() => ({ matches: reduce, addEventListener: vi.fn(), removeEventListener: vi.fn() })));

beforeEach(() => vi.useFakeTimers({ toFake: ['requestAnimationFrame', 'cancelAnimationFrame', 'performance'] }));
afterEach(() => { cleanup(); vi.useRealTimers(); vi.unstubAllGlobals(); });

describe('CountUp', () => {
  it('counts up from 0 to its value', () => {
    motion(false);
    render(<CountUp value={42} />);
    expect(screen.getByText('0')).toBeTruthy();
    act(() => { vi.advanceTimersByTime(700); });
    expect(screen.getByText('42')).toBeTruthy();
  });

  it('shows the value at once when motion is reduced', () => {
    motion(true);
    render(<CountUp value={42} />);
    expect(screen.getByText('42')).toBeTruthy();
  });

  it('jumps to a later value without counting', () => {
    motion(false);
    const { rerender } = render(<CountUp value={42} />);
    act(() => { vi.advanceTimersByTime(700); });
    rerender(<CountUp value={50} />);
    expect(screen.getByText('50')).toBeTruthy();
  });

  it('never shows a number below 0 when a frame is stamped before the count began', () => {
    motion(false);
    vi.useRealTimers();
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => { frames.push(cb); return frames.length; });
    vi.stubGlobal('cancelAnimationFrame', () => {});
    render(<CountUp value={200} />);
    act(() => { frames.shift()!(performance.now() - 10); });
    expect(Number(screen.getByText(/-?\d+/).textContent)).toBeGreaterThanOrEqual(0);
  });
});
