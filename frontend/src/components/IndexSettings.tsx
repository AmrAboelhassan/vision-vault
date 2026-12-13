import { useEffect, useRef, useState } from "react";
import type { IndexSampling } from "../api";
import { Button, ErrorBanner } from "./ui";

const PRESETS = {
  Balanced: { strategy: "fixed", interval_s: 1, dedup: true },
  "High Detail": { strategy: "fixed", interval_s: 0.5, dedup: false },
  "Storage Efficient": { strategy: "fixed", interval_s: 5, dedup: true },
  Adaptive: { strategy: "hybrid", interval_s: 2, dedup: true },
} satisfies Record<string, IndexSampling>;

export function savedSampling(value: Record<string, unknown> | null | undefined): IndexSampling | undefined {
  if ((value?.strategy === "fixed" || value?.strategy === "hybrid") &&
      typeof value.interval_s === "number" && typeof value.dedup === "boolean") {
    return { strategy: value.strategy, interval_s: value.interval_s, dedup: value.dedup };
  }
}

export function SamplingSummary({ sampling }: { sampling: IndexSampling }) {
  return <>{sampling.strategy === "fixed" ? "Fixed" : "Adaptive"} · {sampling.interval_s} s · pHash {sampling.dedup ? "on" : "off"}</>;
}

export function IndexSettings({ title, initial, action, onSubmit, onClose }: {
  title: string;
  initial?: IndexSampling;
  action: string;
  onSubmit: (sampling: IndexSampling) => Promise<void>;
  onClose: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [sampling, setSampling] = useState<IndexSampling>(initial ?? PRESETS.Balanced);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const preset = Object.entries(PRESETS).find(([, p]) => p.strategy === sampling.strategy &&
    p.interval_s === sampling.interval_s && p.dedup === sampling.dedup)?.[0] ?? "Custom";
  const intervals = [...new Set([0.5, 1, 2, 5, sampling.interval_s])].sort((a, b) => a - b);
  const control = "h-10 w-full rounded-lg border border-ink-700 bg-ink-950 px-3 text-sm";

  useEffect(() => { dialog.current?.showModal(); }, []);

  return (
    <dialog ref={dialog} aria-labelledby="index-settings-title"
      onCancel={(e) => { e.preventDefault(); if (!busy) onClose(); }}
      className="m-auto max-h-[calc(100dvh-2rem)] w-[calc(100%-2rem)] max-w-md overflow-y-auto rounded-2xl border border-ink-700 bg-ink-900 p-5 text-fg backdrop:bg-black/65">
      <h2 id="index-settings-title" className="text-lg font-semibold wrap-anywhere">{title}</h2>
      <form className="mt-4 space-y-4" onSubmit={async (e) => {
        e.preventDefault();
        if (busy) return;
        setBusy(true);
        setError(null);
        try { await onSubmit(sampling); onClose(); }
        catch (e) { setError((e as Error).message); setBusy(false); }
      }}>
        <fieldset disabled={busy} className="space-y-4">
          <label className="block space-y-1 text-sm">Preset
            <select className={control} value={preset} onChange={(e) => setSampling(PRESETS[e.target.value as keyof typeof PRESETS])}>
              <option disabled>Custom</option>
              {Object.keys(PRESETS).map((name) => <option key={name}>{name}</option>)}
            </select>
          </label>
          <div className="grid grid-cols-2 gap-3">
            <label className="min-w-0 space-y-1 text-sm">Strategy
              <select className={control} value={sampling.strategy}
                onChange={(e) => setSampling({ ...sampling, strategy: e.target.value as IndexSampling["strategy"] })}>
                <option value="fixed">Fixed</option><option value="hybrid">Adaptive</option>
              </select>
            </label>
            <label className="min-w-0 space-y-1 text-sm">Frame interval
              <select className={control} value={sampling.interval_s}
                onChange={(e) => setSampling({ ...sampling, interval_s: Number(e.target.value) })}>
                {intervals.map((s) => <option key={s} value={s}>{s} s</option>)}
              </select>
            </label>
          </div>
          <label className="flex items-start gap-2 text-sm">
            <input className="mt-0.5 size-4 accent-accent" type="checkbox" checked={sampling.dedup}
              onChange={(e) => setSampling({ ...sampling, dedup: e.target.checked })} />
            Skip near-duplicate frames (pHash)
          </label>
        </fieldset>
        <p className="text-xs leading-relaxed text-fg-muted">
          {sampling.strategy === "hybrid" && "Adaptive samples on visual changes and uses the interval as its maximum gap. "}
          Shorter intervals and turning off deduplication can increase indexing time, vector count, and storage.
        </p>
        {error && <ErrorBanner message={error} />}
        <div className="flex flex-wrap justify-end gap-2">
          <Button type="button" onClick={onClose} disabled={busy}>Cancel</Button>
          <Button type="submit" variant="primary" disabled={busy}>{action}</Button>
        </div>
      </form>
    </dialog>
  );
}
