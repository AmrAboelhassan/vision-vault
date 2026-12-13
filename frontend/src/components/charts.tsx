import { useState } from "react";

export type Bar = { label: string; value: number | null; series?: 1 | 2 | 3; note?: string };

/** Horizontal bar chart: one measure, one axis, value labels in text ink, hover tooltip. */
export function HBarChart({ bars, format = (v) => v.toFixed(3), max, unit, ariaLabel }: {
  bars: Bar[];
  format?: (v: number) => string;
  max?: number;
  unit?: string;
  ariaLabel: string;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const vals = bars.map((b) => b.value ?? 0);
  const top = max ?? Math.max(1e-9, ...vals);
  const rowH = 30;
  return (
    <div className="relative" role="img" aria-label={ariaLabel}>
      <div className="space-y-1.5">
        {bars.map((b, i) => {
          const w = b.value == null ? 0 : Math.max(0.5, (b.value / top) * 100);
          return (
            <div
              key={b.label}
              className="grid grid-cols-[minmax(90px,34%)_1fr_4.5rem] items-center gap-3"
              style={{ height: rowH }}
              onMouseEnter={() => setHover(i)}
              onMouseLeave={() => setHover(null)}
            >
              <div className="truncate text-right text-xs text-fg-muted" title={b.label}>{b.label}</div>
              <div className="relative flex h-full items-center">
                <div className="absolute inset-y-[7px] left-0 right-0 rounded-sm bg-ink-850" />
                <div
                  className="relative h-4 rounded-r-[4px] transition-opacity"
                  style={{
                    width: `${w}%`,
                    background: `var(--color-series-${b.series ?? 1})`,
                    opacity: hover == null || hover === i ? 1 : 0.55,
                  }}
                />
              </div>
              <span className="whitespace-nowrap font-mono text-xs text-fg tabular">
                {b.value == null ? "n/a" : format(b.value)}
                {unit && b.value != null ? ` ${unit}` : ""}
              </span>
            </div>
          );
        })}
      </div>
      {hover != null && bars[hover].note && (
        <div className="pointer-events-none absolute right-0 -top-2 z-10 max-w-64 -translate-y-full rounded-lg border border-ink-700 bg-ink-850 px-3 py-2 text-xs shadow-xl">
          <div className="font-medium">{bars[hover].label}</div>
          <div className="mt-0.5 text-fg-muted">{bars[hover].note}</div>
        </div>
      )}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; series: 1 | 2 | 3 }[] }) {
  return (
    <div className="flex flex-wrap gap-3 text-xs text-fg-muted">
      {items.map((it) => (
        <span key={it.label} className="inline-flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: `var(--color-series-${it.series})` }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}
