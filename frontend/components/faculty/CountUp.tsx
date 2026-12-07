import { useEffect, useRef, useState } from 'react';

// No matchMedia (some test environments) is treated like reduced motion: the number shows at once.
const reducedMotion = () =>
  typeof window.matchMedia !== 'function' || window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Counts from 0 up to `value` on first mount; later values show at once. */
export default function CountUp({ value, durationMs = 600 }: { value: number; durationMs?: number }) {
  const animate = useRef(!reducedMotion());
  const [shown, setShown] = useState(animate.current ? 0 : value);

  useEffect(() => {
    if (!animate.current) {
      setShown(value);
      return;
    }
    animate.current = false; // only the first value counts up
    let frame = 0;
    const start = performance.now();
    const tick = (now: number) => {
      const t = Math.max(0, Math.min(1, (now - start) / durationMs)); // a frame may be stamped before start
      setShown(Math.round(value * (1 - (1 - t) ** 3))); // ease-out
      if (t < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [value, durationMs]);

  return <>{shown}</>;
}
