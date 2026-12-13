import { Clapperboard, Loader2, Pause, Play, Repeat, Search as SearchIcon, SkipBack } from "lucide-react";
import { useEffect, useMemo, useRef, useState, type FormEvent, type KeyboardEvent, type MouseEvent } from "react";
import { useNavigate, useParams, useSearchParams } from "react-router-dom";
import { api, fmtTime, streamUrl, thumbUrl, type Segment } from "../api";
import { Button, EmptyState, ErrorBanner, PageHeader, ScoreBar } from "../components/ui";
import { useStore } from "../store";

export default function ExplorerPage() {
  const { videoId } = useParams();
  const [params] = useSearchParams();
  const nav = useNavigate();
  const { videos, videosLoaded, videosError, refreshVideos, lastSearch, setLastSearch } = useStore();
  const searchable = videos.filter((v) => v.searchable);
  const video = videos.find((v) => v.id === videoId) ?? null;

  const vref = useRef<HTMLVideoElement>(null);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(false);
  const [mediaError, setMediaError] = useState<string | null>(null);
  const [active, setActive] = useState<{ start: number; end: number } | null>(null);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const duration = video?.duration_s || 0;

  // Segments for this video come from the most recent search (global or in-video).
  const segments: Segment[] = useMemo(
    () => (lastSearch?.response.segments ?? []).filter((s) => s.video_id === videoId).sort((a, b) => a.start - b.start),
    [lastSearch, videoId],
  );
  const threshold = lastSearch?.response.threshold ?? null;

  // Seek from URL (?t=&s=&e=) once metadata is ready.
  const urlT = params.get("t");
  const urlS = params.get("s");
  const urlE = params.get("e");
  useEffect(() => {
    setMediaError(null);
    if (urlS && urlE) setActive({ start: Number(urlS), end: Number(urlE) });
    else setActive(null);
  }, [videoId, urlS, urlE]);

  useEffect(() => {
    setTime(0);
    setPlaying(false);
    setLoop(false);
  }, [videoId]);

  function onLoaded() {
    const v = vref.current;
    if (v && urlT) {
      v.currentTime = Math.max(0, Number(urlT));
      v.play().catch(() => undefined);
    }
  }

  function seek(t: number, seg?: { start: number; end: number }, play = true) {
    const v = vref.current;
    if (!v) return;
    v.currentTime = Math.max(0, Math.min(t, duration || t));
    if (seg) setActive(seg);
    if (play) v.play().catch(() => undefined);
  }

  function onTime() {
    const v = vref.current;
    if (!v) return;
    setTime(v.currentTime);
    if (active && loop && v.currentTime >= active.end) v.currentTime = active.start;
  }

  function onTimelineClick(e: MouseEvent<HTMLDivElement>) {
    const r = e.currentTarget.getBoundingClientRect();
    seek(((e.clientX - r.left) / r.width) * duration, undefined, false);
  }

  function onTimelineKey(e: KeyboardEvent<HTMLDivElement>) {
    let target: number;
    if (e.key === "ArrowRight" || e.key === "ArrowUp") target = time + 5;
    else if (e.key === "ArrowLeft" || e.key === "ArrowDown") target = time - 5;
    else if (e.key === "Home") target = 0;
    else if (e.key === "End") target = duration;
    else return;
    e.preventDefault();
    seek(target, undefined, false);
  }

  async function searchHere(e: FormEvent) {
    e.preventDefault();
    if (busy || !q.trim() || !videoId) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.searchText(q.trim(), { video_ids: [videoId], max_results: 50, policy: "ranked" });
      setLastSearch({ label: q.trim(), response: res, at: Date.now() });
    } catch (x) {
      setErr((x as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (!videoId) {
    return (
      <div className="mx-auto max-w-6xl">
        <PageHeader title="Video Explorer" subtitle="Choose an indexed video to play it and inspect matching segments on its timeline." />
        {videosError ? (
          <ErrorBanner message={`Could not load the library: ${videosError}`} onRetry={refreshVideos} />
        ) : videosLoaded && searchable.length === 0 ? (
          <EmptyState icon={<Clapperboard size={28} />} title="No indexed videos" body="Index a video in the Library first." />
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {searchable.map((v) => (
              <button key={v.id} onClick={() => nav(`/explorer/${v.id}`)}
                className="flex items-center gap-3 rounded-xl border border-ink-800 bg-ink-900 p-3 text-left hover:border-ink-600">
                <img src={`/api/videos/${v.id}/poster`} alt="" className="aspect-video w-24 rounded-md object-cover" />
                <div className="min-w-0">
                  <div className="truncate text-sm font-medium">{v.filename}</div>
                  <div className="text-xs text-fg-subtle tabular">{fmtTime(v.duration_s)}</div>
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }

  if (videosLoaded && !video) {
    return (
      <div className="mx-auto max-w-6xl">
        <PageHeader title="Video Explorer" />
        {videosError ? <ErrorBanner message={`Could not load the library: ${videosError}`} onRetry={refreshVideos} />
          : <ErrorBanner message="This video is no longer in the library." />}
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader
        title={video?.filename ?? "Loading…"}
        subtitle={video && `${fmtTime(video.duration_s)} · ${video.width}×${video.height} · ${video.index?.n_vectors ?? 0} indexed frames`}
        actions={
          <select
            aria-label="Switch video"
            value={videoId}
            onChange={(e) => nav(`/explorer/${e.target.value}`)}
            className="h-10 max-w-64 rounded-lg border border-ink-700 bg-ink-900 px-2 text-sm"
          >
            {searchable.map((v) => (
              <option key={v.id} value={v.id}>{v.filename}</option>
            ))}
          </select>
        }
      />

      <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(16rem,20rem)]">
        <div className="min-w-0">
          <div className="overflow-hidden rounded-2xl border border-ink-800 bg-black">
            {video && (
              <video
                key={video.id}
                ref={vref}
                src={streamUrl(video.id)}
                className="aspect-video w-full bg-black"
                controls
                preload="metadata"
                data-testid="player"
                onLoadedMetadata={onLoaded}
                onTimeUpdate={onTime}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onError={() => setMediaError("The browser could not play this file (unsupported codec). Search results remain valid.")}
              />
            )}
          </div>
          {mediaError && <div className="mt-3"><ErrorBanner message={mediaError} /></div>}

          {/* Timeline */}
          <div className="mt-4 rounded-2xl border border-ink-800 bg-ink-900 p-4">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-fg-muted">
              <div className="flex items-center gap-2">
                <button aria-label={playing ? "Pause" : "Play"} onClick={() => (playing ? vref.current?.pause() : vref.current?.play())}
                  className="rounded-md border border-ink-700 p-1.5 hover:bg-ink-800">
                  {playing ? <Pause size={14} /> : <Play size={14} />}
                </button>
                <button aria-label="Back to segment start" disabled={!active} onClick={() => active && seek(active.start)}
                  className="rounded-md border border-ink-700 p-1.5 hover:bg-ink-800 disabled:opacity-40">
                  <SkipBack size={14} />
                </button>
                <button aria-label="Loop selected segment" aria-pressed={loop && active !== null} disabled={!active}
                  onClick={() => setLoop((l) => !l)}
                  className={`rounded-md border p-1.5 disabled:opacity-40 ${loop && active ? "border-accent text-accent" : "border-ink-700 hover:bg-ink-800"}`}>
                  <Repeat size={14} />
                </button>
              </div>
              <span className="font-mono tabular" data-testid="current-time">
                {fmtTime(time)} / {fmtTime(duration)}
              </span>
            </div>
            <div className="relative h-10 rounded-lg bg-ink-800" data-testid="timeline">
              <div role="slider" tabIndex={duration > 0 ? 0 : -1} aria-label="Timeline" aria-valuemin={0}
                aria-valuemax={duration} aria-valuenow={Math.min(time, duration)} aria-valuetext={fmtTime(time)}
                aria-disabled={duration <= 0} onClick={onTimelineClick} onKeyDown={onTimelineKey}
                className="absolute inset-0 cursor-pointer rounded-lg" />
              {duration > 0 &&
                segments.map((s) => {
                  const on = active && Math.abs(active.start - s.start) < 1e-3;
                  return (
                    <button
                      key={s.start}
                      title={`${fmtTime(s.start)} – ${fmtTime(s.end)} · ${s.score.toFixed(3)}`}
                      aria-label={`Segment ${fmtTime(s.start)} to ${fmtTime(s.end)}`}
                      onClick={() => seek(s.start, { start: s.start, end: s.end })}
                      className={`absolute top-1.5 bottom-1.5 min-w-[4px] rounded ${on ? "bg-accent" : "bg-accent/45 hover:bg-accent/70"}`}
                      style={{ left: `${(s.start / duration) * 100}%`, width: `${((s.end - s.start) / duration) * 100}%` }}
                    />
                  );
                })}
              {active && duration > 0 && !segments.some((s) => Math.abs(s.start - active.start) < 1e-3) && (
                <div className="pointer-events-none absolute top-1.5 bottom-1.5 rounded bg-accent"
                  style={{ left: `${(active.start / duration) * 100}%`, width: `${((active.end - active.start) / duration) * 100}%` }} />
              )}
              <div className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-fg" style={{ left: `${duration ? (time / duration) * 100 : 0}%` }} />
            </div>
            <div className="mt-1 flex justify-between font-mono text-[11px] text-fg-subtle tabular">
              <span>0:00.0</span>
              <span>{fmtTime(duration / 2)}</span>
              <span>{fmtTime(duration)}</span>
            </div>
            {active && (
              <div className="mt-3 text-sm" data-testid="active-segment">
                Selected segment <span className="font-mono tabular">{fmtTime(active.start)} – {fmtTime(active.end)}</span>
                <span className="text-fg-subtle"> ({(active.end - active.start).toFixed(1)} s, approximate bounds)</span>
              </div>
            )}
          </div>
        </div>

        <aside className="min-w-0">
          <form onSubmit={searchHere} className="flex gap-2">
            <div className="flex min-w-0 flex-1 items-center gap-2 rounded-lg border border-ink-700 bg-ink-900 px-3 focus-within:border-accent">
              <SearchIcon size={15} className="shrink-0 text-fg-subtle" aria-hidden />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find in this video"
                aria-label="Search within this video" className="h-10 min-w-0 flex-1 bg-transparent text-base outline-none sm:text-sm" />
            </div>
            <Button type="submit" variant="primary" disabled={busy || !q.trim()}>
              {busy && <Loader2 size={15} className="animate-spin" />} Find
            </Button>
          </form>
          {err && <div className="mt-2"><ErrorBanner message={err} /></div>}
          <div className="mt-4 text-xs text-fg-muted wrap-anywhere" aria-live="polite">
            {lastSearch ? (
              <>{segments.length} {lastSearch.response.policy === "ranked"
                ? `ranked candidate${segments.length === 1 ? "" : "s"}`
                : `matching segment${segments.length === 1 ? "" : "s"}`} for “{lastSearch.label}” in this video.</>
            ) : (
              "Find ranked candidates in this video and review them on the timeline."
            )}
          </div>
          <ul className="scrollbar-thin mt-2 max-h-[480px] space-y-2 overflow-y-auto pr-1" data-testid="segment-list">
            {segments.map((s) => (
              <li key={s.start}>
                <button onClick={() => seek(s.start, { start: s.start, end: s.end })}
                  className={`flex w-full items-center gap-3 rounded-xl border p-2 text-left ${
                    active && Math.abs(active.start - s.start) < 1e-3 ? "border-accent bg-accent/5" : "border-ink-800 bg-ink-900 hover:border-ink-600"
                  }`}>
                  {s.thumb && <img src={thumbUrl(s.thumb)} alt="" className="aspect-video w-20 rounded object-cover" loading="lazy" />}
                  <div className="min-w-0 flex-1">
                    <div className="font-mono text-xs tabular">{fmtTime(s.start)} – {fmtTime(s.end)}</div>
                    <div className="mt-1"><ScoreBar score={s.score} threshold={threshold} /></div>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        </aside>
      </div>
    </div>
  );
}
