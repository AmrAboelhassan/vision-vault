import { BarChart3, RefreshCw } from "lucide-react";
import { useCallback, useEffect, useState, type ReactNode } from "react";
import { api, fmtTime, type Analytics } from "../api";
import { HBarChart, Legend } from "../components/charts";
import { Button, EmptyState, ErrorBanner, PageHeader, Stat } from "../components/ui";

type Row = Record<string, string | number | null>;
type Table = { title?: string; note?: string; split?: string; columns: { key: string; label: string; fmt?: string }[]; rows: Row[] };
type Summary = {
  generated_utc: string;
  corpus: string;
  notes?: string[];
  model_comparison?: Table & { chart_metric?: string };
  sampling?: Table;
  dedup?: Table;
  batching?: Table;
  grouping?: Table;
  baseline_vs_final?: Table;
  categories?: Table;
};

function fmt(v: unknown, f?: string): string {
  if (v == null) return "–";
  if (typeof v !== "number") return String(v);
  if (f === "pct") return `${(v * 100).toFixed(1)}%`;
  if (f === "int") return Math.round(v).toLocaleString();
  if (f === "1") return v.toFixed(1);
  if (f === "2") return v.toFixed(2);
  if (f === "4") return v.toFixed(4);
  return v.toFixed(3);
}

function Section({ title, children, aside }: { title: string; children: ReactNode; aside?: ReactNode }) {
  return (
    <section className="min-w-0 rounded-2xl border border-ink-800 bg-ink-900 p-5">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold">{title}</h2>
        {aside && <div className="text-xs text-fg-subtle">{aside}</div>}
      </div>
      {children}
    </section>
  );
}

function DataTable({ t }: { t: Table }) {
  return (
    <div className="scrollbar-thin overflow-x-auto" role="region" tabIndex={0} aria-label={t.title ?? "Statistics table"}>
      <table className="w-full min-w-[520px] text-sm">
        <thead>
          <tr className="border-b border-ink-700 text-left text-xs text-fg-subtle">
            {t.columns.map((c, i) => (
              <th key={c.key} className={`py-2 pr-4 font-medium ${i ? "text-right" : ""}`}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {t.rows.map((r, i) => (
            <tr key={i} className="border-b border-ink-800 last:border-0">
              {t.columns.map((c, j) => (
                <td key={c.key} className={`py-2 pr-4 tabular ${j ? "text-right font-mono text-xs" : "text-fg"}`}>
                  {fmt(r[c.key], j && typeof r.fmt === "string" ? r.fmt : c.fmt)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      {t.note && <p className="mt-3 text-xs text-fg-subtle">{t.note}</p>}
    </div>
  );
}

export default function AnalyticsPage() {
  const [a, setA] = useState<Analytics | null>(null);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const [an, b] = await Promise.all([api.analytics(), api.benchmarks()]);
      setA(an);
      setSummary((b.reports["summary"] as Summary) ?? null);
      setErr(null);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    load();
  }, [load]);

  const sys = a?.system ?? {};
  const mc = summary?.model_comparison;
  const metric = mc?.chart_metric ?? "seg_map";
  const metricLabel = mc?.columns.find((c) => c.key === metric)?.label ?? metric;

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <PageHeader
        title="Analytics"
        subtitle="Live statistics from this installation, plus the measured benchmark results produced by the evaluation harness."
        actions={<Button onClick={load} disabled={loading}><RefreshCw size={14} /> Refresh</Button>}
      />
      {err && <ErrorBanner message={err} onRetry={load} />}
      {loading && !a && <p role="status" className="text-sm text-fg-muted">Loading analytics…</p>}

      {a && (
        <Section title="This installation" aside={`uptime ${fmtTime(Number(sys.uptime_s ?? 0))}`}>
          <div className="grid grid-cols-2 gap-6 md:grid-cols-4">
            <Stat label="Videos indexed" value={`${a.library.indexed} / ${a.library.videos}`} hint={`${(a.library.hours * 60).toFixed(1)} min of footage`} />
            <Stat label="Indexed frames" value={a.library.vectors.toLocaleString()} hint={`model ${a.config.default_model}`} />
            <Stat label="Searches" value={a.search.count} hint={a.search.p50_ms != null ? `p50 ${a.search.p50_ms} ms · p95 ${a.search.p95_ms} ms` : "no searches yet"} />
            <Stat label="GPU" value={sys.cuda_available ? "CUDA" : "CPU"}
              hint={sys.gpu ? `${sys.gpu} · ${sys.vram_used_mb}/${sys.vram_total_mb} MB in use` : String(sys.platform ?? "")} />
          </div>
          {a.indexing.length > 0 && (
            <div className="mt-6">
              <DataTable
                t={{
                  columns: [
                    { key: "filename", label: "Video" },
                    { key: "duration_s", label: "Duration (s)", fmt: "1" },
                    { key: "n_decoded", label: "Decoded frames", fmt: "int" },
                    { key: "n_vectors", label: "Indexed frames", fmt: "int" },
                    { key: "total_s", label: "Index time (s)", fmt: "2" },
                    { key: "realtime_factor", label: "× real time", fmt: "1" },
                  ],
                  rows: a.indexing.map(({ timings, ...r }) => ({ ...r, total_s: timings?.total_s ?? null })),
                  note: "× real time = video duration / indexing wall time (higher is faster).",
                }}
              />
            </div>
          )}
          <div className="mt-4 text-xs text-fg-subtle">
            Default sampling: {String(a.config.sampling.strategy)} every ≤{String(a.config.sampling.interval_s)} s, dedup{" "}
            {a.config.sampling.dedup ? "on" : "off"} · batch {a.config.batch_size} · torch {String(sys.torch ?? "?")} · data on disk{" "}
            {String(sys.data_disk_mb ?? "?")} MB
          </div>
        </Section>
      )}

      {!summary ? (
        !loading && !err && <EmptyState icon={<BarChart3 size={28} />} title="No benchmark report found"
          body="Run the evaluation harness (see benchmarks/README.md) to generate benchmarks/reports/summary.json." />
      ) : (
        <>
          <p className="text-xs text-fg-subtle">
            Benchmark corpus: {summary.corpus} · generated {summary.generated_utc}.
          </p>
          {summary.baseline_vs_final && (
            <Section title="Original system vs. Vision Vault v2" aside={summary.baseline_vs_final.split && `${summary.baseline_vs_final.split} split`}>
              <DataTable t={summary.baseline_vs_final} />
            </Section>
          )}
          {mc && (
            <Section title="Model comparison" aside={mc.split && `${mc.split} split`}>
              <div className="space-y-6">
                <div className="max-w-2xl">
                  <div className="mb-3 text-xs text-fg-muted">{metricLabel}</div>
                  <HBarChart
                    ariaLabel={`${metricLabel} per model`}
                    bars={mc.rows.map((r) => ({
                      label: String(r.model),
                      value: r[metric] as number | null,
                      series: 1,
                      note: `frames/s ${fmt(r.frames_per_s, "1")} · peak VRAM ${fmt(r.peak_vram_mb, "int")} MB`,
                    }))}
                  />
                </div>
                <DataTable t={mc} />
              </div>
            </Section>
          )}
          <div className="grid gap-6 lg:grid-cols-2">
            {summary.sampling && (
              <Section title="Sampling strategies" aside={summary.sampling.split && `${summary.sampling.split} split`}>
                <DataTable t={summary.sampling} />
              </Section>
            )}
            {summary.batching && (
              <Section title="Batch inference throughput">
                <HBarChart
                  ariaLabel="Frames per second by batch size"
                  format={(v) => v.toFixed(0)}
                  unit="fps"
                  bars={summary.batching.rows.map((r) => ({
                    label: `${r.preprocess} · batch ${r.batch_size}`,
                    value: r.frames_per_s as number,
                    series: r.preprocess === "gpu" ? 2 : 1,
                    note: `peak VRAM ${fmt(r.peak_vram_mb, "int")} MB · mean cosine vs reference ${fmt(r.mean_cos, "4")}`,
                  }))}
                />
                <div className="mt-3">
                  <Legend items={[{ label: "native (CPU/PIL) preprocessing", series: 1 }, { label: "on-GPU preprocessing (default)", series: 2 }]} />
                </div>
                {summary.batching.note && <p className="mt-3 text-xs text-fg-subtle">{summary.batching.note}</p>}
              </Section>
            )}
          </div>
          <div className="grid gap-6 lg:grid-cols-2">
            {summary.dedup && <Section title="Near-duplicate removal"><DataTable t={summary.dedup} /></Section>}
            {summary.grouping && <Section title="Temporal grouping"><DataTable t={summary.grouping} /></Section>}
          </div>
          {summary.categories && <Section title="Quality by query category"><DataTable t={summary.categories} /></Section>}
          {summary.notes && (
            <Section title="Notes and limitations">
              <ul className="list-disc space-y-1 pl-5 text-sm text-fg-muted">
                {summary.notes.map((n) => <li key={n}>{n}</li>)}
              </ul>
            </Section>
          )}
        </>
      )}
    </div>
  );
}
