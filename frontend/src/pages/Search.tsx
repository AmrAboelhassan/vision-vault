import { ImagePlus, Loader2, Play, Search as SearchIcon, SlidersHorizontal, Type, X } from "lucide-react";
import { useEffect, useMemo, useState, type FormEvent, type KeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, fmtTime, thumbUrl, type SearchFilters, type SearchPolicy, type SearchResponse, type Segment } from "../api";
import { Button, EmptyState, ErrorBanner, PageHeader, ScoreBar } from "../components/ui";
import { useStore } from "../store";

const EXAMPLES = ["people riding an escalator", "christmas decorations", "a crowded shopping mall", "a person cooking in a kitchen"];
type QueryMode = "text" | "image";

export default function SearchPage() {
  const { videos, models, defaultModel, lastSearch, setLastSearch } = useStore();
  const [mode, setMode] = useState<QueryMode>(lastSearch?.response.mode ?? "text");
  const [policy, setPolicy] = useState<SearchPolicy>(lastSearch?.response.policy ?? "ranked");
  const [query, setQuery] = useState(lastSearch?.response.mode === "text" ? lastSearch.label : "");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [showFilters, setShowFilters] = useState(false);
  const [selVideos, setSelVideos] = useState<string[]>([]);
  const [tMin, setTMin] = useState("");
  const [tMax, setTMax] = useState("");
  const [threshold, setThreshold] = useState<number | null>(null);
  const [maxResults, setMaxResults] = useState(20);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const result = lastSearch?.response.mode === mode ? lastSearch.response : null;

  const searchable = videos.filter((v) => v.searchable);
  const model = models.find((m) => m.key === defaultModel);
  // Text and image queries live on different cosine scales, so each has its own dev-tuned default and slider range.
  const defThr = (mode === "image" ? model?.image_threshold : model?.default_threshold) ?? 0.2;
  const [thrMin, thrMax] = mode === "image" ? [0.5, 1.0] : [-0.05, 0.45];
  const thr = threshold ?? defThr;

  useEffect(() => {
    if (!file) return setPreview(null);
    const u = URL.createObjectURL(file);
    setPreview(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);

  const activeFilters =
    (selVideos.length ? 1 : 0) + (tMin || tMax ? 1 : 0) + (policy === "strict" && threshold != null ? 1 : 0) + (maxResults !== 20 ? 1 : 0);

  function changeMode(next: QueryMode) {
    if (next === mode) return;
    setMode(next);
    setThreshold(null);
    setError(null);
    setPolicy(next === "text" ? "ranked" : "strict");
  }

  function onModeKey(e: KeyboardEvent<HTMLButtonElement>) {
    let next: QueryMode;
    if (e.key === "Home") next = "text";
    else if (e.key === "End") next = "image";
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") next = mode === "text" ? "image" : "text";
    else return;
    e.preventDefault();
    changeMode(next);
    e.currentTarget.parentElement?.querySelector<HTMLButtonElement>(`#search-${next}-tab`)?.focus();
  }

  async function run(e?: FormEvent, override?: string) {
    e?.preventDefault();
    if (loading) return;
    const q = (override ?? query).trim();
    if (mode === "text" && !q) return setError("Type what you are looking for.");
    if (mode === "image" && !file) return setError("Choose a reference image first.");
    const f: SearchFilters = { max_results: maxResults, policy };
    if (selVideos.length) f.video_ids = selVideos;
    if (tMin) f.t_min = Number(tMin);
    if (tMax) f.t_max = Number(tMax);
    if (f.t_min != null && f.t_max != null && f.t_min > f.t_max) return setError("Start time must be before end time.");
    if (policy === "strict" && threshold != null) f.threshold = threshold;
    setLoading(true);
    setError(null);
    try {
      const res = mode === "text" ? await api.searchText(q, f) : await api.searchImage(file!, f);
      setLastSearch({ label: mode === "text" ? q : file!.name, response: res, at: Date.now() });
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader
        title="Visual Search"
        subtitle="Describe a moment in words or use a reference image. Results are ranked video segments with approximate start and end times."
      />

      <form onSubmit={run} className="rounded-2xl border border-ink-800 bg-ink-900 p-3 sm:p-4" aria-label="Search">
        <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-center">
          <div className="inline-flex shrink-0 rounded-lg border border-ink-700 p-0.5" role="tablist" aria-label="Query type">
            {(["text", "image"] as const).map((m) => (
              <button
                key={m}
                id={`search-${m}-tab`}
                type="button"
                role="tab"
                aria-selected={mode === m}
                aria-controls={`search-${m}-panel`}
                tabIndex={mode === m ? 0 : -1}
                onClick={() => changeMode(m)}
                onKeyDown={onModeKey}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm ${
                  mode === m ? "bg-ink-700 text-fg" : "text-fg-muted hover:text-fg"
                }`}
              >
                {m === "text" ? <Type size={14} /> : <ImagePlus size={14} />}
                {m === "text" ? "Text" : "Image"}
              </button>
            ))}
          </div>

          <div className="min-w-0 flex-1 sm:min-w-48">
          <div role="tabpanel" id="search-text-panel" aria-labelledby="search-text-tab" hidden={mode !== "text"}>
            <div className="flex items-center gap-2 rounded-lg border border-ink-700 bg-ink-950 px-3 focus-within:border-accent">
              <SearchIcon size={16} className="shrink-0 text-fg-subtle" aria-hidden />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. a red car parked next to a tree"
                maxLength={300}
                aria-label="Search query"
                className="h-10 min-w-0 flex-1 bg-transparent text-base outline-none placeholder:text-fg-subtle sm:text-sm"
              />
              {query && (
                <button type="button" onClick={() => setQuery("")} aria-label="Clear query" className="text-fg-subtle hover:text-fg">
                  <X size={14} />
                </button>
              )}
            </div>
          </div>
          <div role="tabpanel" id="search-image-panel" aria-labelledby="search-image-tab" hidden={mode !== "image"}>
            <label className="flex min-h-10 cursor-pointer items-center gap-3 rounded-lg border border-dashed border-ink-600 bg-ink-950 px-3 py-1.5 hover:border-accent focus-within:border-accent focus-within:ring-2 focus-within:ring-accent">
              {preview ? (
                <img src={preview} alt="Reference" className="h-9 w-14 rounded object-cover" />
              ) : (
                <ImagePlus size={18} className="text-fg-subtle" aria-hidden />
              )}
              <span className="min-w-0 flex-1 truncate text-sm text-fg-muted" title={file?.name}>{file ? file.name : "Choose a reference image"}</span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.webp,.bmp"
                className="sr-only"
                aria-label="Reference image"
                data-testid="image-input"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </label>
          </div>
          </div>

          <div className="flex gap-2">
            <Button type="button" onClick={() => setShowFilters((s) => !s)} aria-expanded={showFilters}>
              <SlidersHorizontal size={15} /> Filters{activeFilters ? ` · ${activeFilters}` : ""}
            </Button>
            <Button type="submit" variant="primary" disabled={loading || searchable.length === 0}>
              {loading ? <Loader2 size={15} className="animate-spin" /> : <SearchIcon size={15} />}
              Search
            </Button>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-2 text-xs text-fg-muted">
          <label className="flex items-center gap-2">
            Search mode
            <select value={policy} onChange={(e) => setPolicy(e.target.value as SearchPolicy)}
              className="h-8 rounded-md border border-ink-700 bg-ink-950 px-2 text-fg">
              <option value="ranked">Ranked</option>
              <option value="strict">Strict</option>
            </select>
          </label>
          <span>{policy === "ranked" ? "Shows the closest segments across your selected videos. Candidates may be weak matches."
            : "Returns only segments that reach the similarity threshold."}</span>
        </div>

        {showFilters && (
          <div className="mt-4 grid gap-4 border-t border-ink-800 pt-4 sm:grid-cols-2 lg:grid-cols-4">
            <fieldset className="min-w-0 lg:col-span-2">
              <legend className="mb-2 text-xs font-medium text-fg-muted">Videos ({selVideos.length || "all"})</legend>
              <div className="scrollbar-thin flex max-h-28 flex-wrap gap-1.5 overflow-y-auto">
                {searchable.map((v) => {
                  const on = selVideos.includes(v.id);
                  return (
                    <button
                      type="button"
                      key={v.id}
                      aria-pressed={on}
                      onClick={() => setSelVideos((s) => (on ? s.filter((x) => x !== v.id) : [...s, v.id]))}
                      className={`max-w-48 truncate rounded-full border px-2.5 py-1 text-xs ${
                        on ? "border-accent bg-accent/10 text-accent" : "border-ink-700 text-fg-muted hover:text-fg"
                      }`}
                    >
                      {v.filename}
                    </button>
                  );
                })}
              </div>
            </fieldset>
            <fieldset className="min-w-0">
              <legend className="mb-2 text-xs font-medium text-fg-muted">Time range (seconds)</legend>
              <div className="flex items-center gap-2">
                <input aria-label="From second" type="number" min={0} step="0.1" value={tMin} onChange={(e) => setTMin(e.target.value)}
                  placeholder="from" className="h-9 min-w-0 flex-1 rounded-lg border border-ink-700 bg-ink-950 px-2 text-sm" />
                <span className="text-fg-subtle">–</span>
                <input aria-label="To second" type="number" min={0} step="0.1" value={tMax} onChange={(e) => setTMax(e.target.value)}
                  placeholder="to" className="h-9 min-w-0 flex-1 rounded-lg border border-ink-700 bg-ink-950 px-2 text-sm" />
              </div>
            </fieldset>
            <fieldset>
              {policy === "strict" && <legend className="mb-2 flex w-full justify-between text-xs font-medium text-fg-muted">
                <span>Similarity threshold</span>
                <span className="font-mono tabular">{thr.toFixed(3)}</span>
              </legend>}
              {policy === "strict" && <>
              <input
                type="range"
                min={thrMin}
                max={thrMax}
                step={0.005}
                value={thr}
                aria-label="Similarity threshold"
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full"
              />
              <div className="mt-1 flex justify-between text-[11px] text-fg-subtle">
                <span>model default {defThr.toFixed(3)}</span>
                {threshold != null && (
                  <button type="button" className="underline" onClick={() => setThreshold(null)}>
                    reset
                  </button>
                )}
              </div>
              </>}
              <label className="mt-2 flex items-center justify-between text-xs text-fg-muted">
                Max results
                <select value={maxResults} onChange={(e) => setMaxResults(Number(e.target.value))}
                  className="h-8 rounded-md border border-ink-700 bg-ink-950 px-1.5 text-xs">
                  {[5, 10, 20, 50].map((n) => (
                    <option key={n}>{n}</option>
                  ))}
                </select>
              </label>
            </fieldset>
          </div>
        )}
      </form>

      {mode === "text" && !result && searchable.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-2 text-xs text-fg-subtle">
          Try:
          {EXAMPLES.map((ex) => (
            <button key={ex} onClick={() => { setQuery(ex); run(undefined, ex); }}
              className="rounded-full border border-ink-700 px-2.5 py-1 text-fg-muted hover:text-fg">
              {ex}
            </button>
          ))}
        </div>
      )}

      <div className="mt-6" aria-live="polite">
        {error && <ErrorBanner message={error} />}
        {searchable.length === 0 ? (
          <EmptyState icon={<SearchIcon size={28} />} title="Nothing to search yet"
            body="Index at least one video in the Library. Searches only cover fully indexed videos." />
        ) : loading && !result ? (
          <div className="space-y-3">{[0, 1, 2].map((i) => <div key={i} className="skeleton h-24 rounded-xl" />)}</div>
        ) : result ? (
          <Results result={result} label={lastSearch!.label} loading={loading} />
        ) : null}
      </div>
    </div>
  );
}

function Results({ result, label, loading }: { result: SearchResponse; label: string; loading: boolean }) {
  const nav = useNavigate();
  const groups = useMemo(() => result.segments, [result]);
  return (
    <section className={loading ? "opacity-60 transition-opacity" : ""} aria-label="Search results">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 text-sm">
        <div>
          <span className="text-fg-muted">{result.policy === "ranked" ? "Ranked candidates for" : result.mode === "image" ? "Image query" : "Results for"} </span>
          <span className="font-medium wrap-anywhere">“{label}”</span>
        </div>
        <div className="text-xs text-fg-subtle tabular">
          {groups.length} segment{groups.length === 1 ? "" : "s"} · searched{" "}
          {result.searched_videos} video{result.searched_videos === 1 ? "" : "s"} · {result.latency_ms.toFixed(0)} ms
          {result.threshold != null && <> · {result.n_accepted_frames} matching frames · threshold {result.threshold.toFixed(3)}</>}
        </div>
      </div>

      {result.no_match ? (
        <EmptyState
          icon={<SearchIcon size={28} />}
          title={result.threshold == null ? "No candidates in this range" : "No confident match"}
          body={
            result.threshold == null ? "Try widening the video or time filters." : <>
              No indexed frame reached the similarity threshold ({result.threshold.toFixed(3)}).
              {result.best_score != null && <> The closest frame scored {result.best_score.toFixed(3)}.</>}{" "}
              Switch to Ranked to review the closest segments.
            </>
          }
        />
      ) : (
        <ol className="space-y-3" data-testid="results">
          {groups.map((s, i) => (
            <ResultRow key={`${s.video_id}-${s.start}`} rank={i + 1} s={s} threshold={result.threshold}
              onPlay={() => nav(`/explorer/${s.video_id}?t=${s.peak_t.toFixed(2)}&s=${s.start.toFixed(2)}&e=${s.end.toFixed(2)}`)} />
          ))}
        </ol>
      )}
    </section>
  );
}

function ResultRow({ rank, s, threshold, onPlay }: { rank: number; s: Segment; threshold: number | null; onPlay: () => void }) {
  const frames = [...s.hits].sort((a, b) => a.t - b.t).slice(0, 6);
  return (
    <li className="group flex flex-col gap-3 rounded-xl border border-ink-800 bg-ink-900 p-3 transition-colors hover:border-ink-600 sm:flex-row sm:items-center">
      <div className="flex items-center gap-3 sm:w-64 sm:shrink-0">
        <span className="w-6 text-right font-mono text-xs text-fg-subtle tabular">{rank}</span>
        <button onClick={onPlay} className="relative aspect-video w-36 shrink-0 overflow-hidden rounded-lg bg-ink-850" aria-label={`Play segment ${rank}`}>
          {s.thumb && <img src={thumbUrl(s.thumb)} alt="" className="h-full w-full object-cover" loading="lazy" />}
          <span className="absolute inset-0 flex items-center justify-center bg-black/0 opacity-0 transition group-hover:bg-black/40 group-hover:opacity-100">
            <Play size={22} fill="currentColor" />
          </span>
        </button>
        <div className="min-w-0 sm:hidden">
          <div className="truncate text-sm font-medium">{s.filename}</div>
          <div className="font-mono text-xs text-fg-muted tabular">{fmtTime(s.start)} – {fmtTime(s.end)}</div>
        </div>
      </div>
      <div className="hidden min-w-0 flex-1 sm:block">
        <div className="truncate text-sm font-medium" title={s.filename ?? ""}>{s.filename}</div>
        <div className="mt-0.5 font-mono text-xs text-fg-muted tabular">
          {fmtTime(s.start)} – {fmtTime(s.end)} · best frame at {fmtTime(s.peak_t)} · {s.n_hits} frame{s.n_hits === 1 ? "" : "s"}
        </div>
        <div className="scrollbar-thin mt-2 flex gap-1 overflow-x-auto">
          {frames.map((h) => (
            <img key={h.t} src={thumbUrl(h.thumb)} alt={`frame at ${fmtTime(h.t)}`} title={`${fmtTime(h.t)} · ${h.score.toFixed(3)}`}
              className="h-9 w-16 shrink-0 rounded object-cover opacity-80" loading="lazy" />
          ))}
        </div>
      </div>
      <div className="flex items-center justify-between gap-4 sm:flex-col sm:items-end">
        <ScoreBar score={s.score} threshold={threshold} />
        <Button size="sm" onClick={onPlay}>
          <Play size={13} /> Play segment
        </Button>
      </div>
    </li>
  );
}
