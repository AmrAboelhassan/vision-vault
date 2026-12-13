import { Clapperboard, Film, RefreshCw, Trash2, UploadCloud } from "lucide-react";
import { useRef, useState, type DragEvent } from "react";
import { useNavigate } from "react-router-dom";
import { api, fmtBytes, fmtTime, posterUrl, uploadVideo, type IndexSampling, type Video } from "../api";
import { Button, EmptyState, ErrorBanner, PageHeader, StatusBadge } from "../components/ui";
import { IndexSettings, savedSampling, SamplingSummary } from "../components/IndexSettings";
import { useStore } from "../store";

type Upload = { id: number; name: string; progress: number; error?: string; done?: boolean; note?: string };

const ACCEPT = ".mp4,.mov,.mkv,.webm,.avi,.m4v";

export default function LibraryPage() {
  const { videos, videosLoaded, videosError, refreshVideos } = useStore();
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [drag, setDrag] = useState(false);
  const [pending, setPending] = useState<File[]>([]);
  const input = useRef<HTMLInputElement>(null);

  async function uploadFiles(files: File[], sampling: IndexSampling) {
    for (const f of files) {
      const id = Date.now() + Math.random();
      setUploads((u) => [{ id, name: f.name, progress: 0 }, ...u]);
      const update = (patch: Partial<Upload>) => setUploads((u) => u.map((x) => (x.id === id ? { ...x, ...patch } : x)));
      try {
        const res = await uploadVideo(f, (p) => update({ progress: p }), sampling);
        update({ progress: 1, done: true, note: res.job ? "Uploaded — indexing started" : "Already in library (same content)" });
      } catch (e) {
        update({ error: (e as Error).message });
      }
      refreshVideos();
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDrag(false);
    setPending(Array.from(e.dataTransfer.files));
  }

  const totalDur = videos.reduce((a, v) => a + (v.duration_s || 0), 0);

  return (
    <div className="mx-auto max-w-6xl">
      <PageHeader
        title="Video Library"
        subtitle={
          videos.length
            ? `${videos.length} video${videos.length === 1 ? "" : "s"} · ${fmtTime(totalDur)} total · ${videos.filter((v) => v.searchable).length} searchable`
            : "Upload footage you own or are authorised to process. Everything stays on this machine."
        }
        actions={
          <Button variant="primary" onClick={() => input.current?.click()}>
            <UploadCloud size={16} /> Upload video
          </Button>
        }
      />
      <input
        ref={input}
        type="file"
        accept={ACCEPT}
        multiple
        className="hidden"
        data-testid="upload-input"
        onChange={(e) => {
          setPending(Array.from(e.target.files ?? []));
          e.target.value = "";
        }}
      />

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={onDrop}
        className={`mb-6 flex items-center gap-4 rounded-2xl border border-dashed px-5 py-4 text-sm transition-colors ${
          drag ? "border-accent bg-accent/5" : "border-ink-700"
        }`}
      >
        <UploadCloud size={20} className="shrink-0 text-fg-subtle" aria-hidden />
        <div className="flex-1 text-fg-muted">
          Drop MP4, MOV, MKV, WebM, AVI, or M4V files here.
        </div>
      </div>

      {uploads.length > 0 && (
        <ul className="mb-6 space-y-2" aria-label="Uploads" aria-live="polite">
          {uploads.slice(0, 5).map((u) => (
            <li key={u.id} className="rounded-xl border border-ink-800 bg-ink-900 px-4 py-2.5 text-sm">
              <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                <span className="min-w-0 max-w-full truncate" title={u.name}>{u.name}</span>
                <span className={`min-w-0 text-xs wrap-anywhere ${u.error ? "text-bad" : "text-fg-muted"}`}>
                  {u.error ?? u.note ?? `${Math.round(u.progress * 100)}%`}
                </span>
              </div>
              {!u.done && !u.error && (
                <div className="mt-2 h-1 overflow-hidden rounded-full bg-ink-700">
                  <div className="h-full bg-accent transition-[width]" style={{ width: `${u.progress * 100}%` }} />
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
      {pending.length > 0 && <IndexSettings title={`Index ${pending.length === 1 ? pending[0].name : `${pending.length} videos`}`}
        action="Upload and index" onSubmit={async (sampling) => { void uploadFiles(pending, sampling); }}
        onClose={() => setPending([])} />}

      {videosError && <ErrorBanner message={`Could not load the library: ${videosError}`} onRetry={refreshVideos} />}

      {!videosLoaded ? (
        <div className="video-card-grid">
          {[0, 1, 2].map((i) => (
            <div key={i} className="skeleton aspect-video rounded-2xl" />
          ))}
        </div>
      ) : videos.length === 0 && !videosError ? (
        <EmptyState
          icon={<Film size={28} />}
          title="No videos yet"
          body="Upload a video to index its frames. Once indexing finishes you can search it with text or a reference image."
          action={
            <Button variant="primary" onClick={() => input.current?.click()}>
              <UploadCloud size={16} /> Upload video
            </Button>
          }
        />
      ) : (
        <div className="video-card-grid" data-testid="video-grid">
          {videos.map((v) => (
            <VideoCard key={v.id} v={v} onChanged={refreshVideos} />
          ))}
        </div>
      )}
    </div>
  );
}

function VideoCard({ v, onChanged }: { v: Video; onChanged: () => void }) {
  const nav = useNavigate();
  const [confirm, setConfirm] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [imgOk, setImgOk] = useState(true);
  const [configure, setConfigure] = useState(false);
  const open = v.job && ["queued", "running"].includes(v.job.status);
  const status = open ? (v.job!.status === "running" ? "indexing" : "queued") : v.status;
  const activeSampling = savedSampling(v.index?.sampling);

  async function act(fn: () => Promise<unknown>) {
    setBusy(true);
    setErr(null);
    try {
      await fn();
      onChanged();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
      setConfirm(false);
    }
  }

  return (
    <article className="group flex flex-col overflow-hidden rounded-2xl border border-ink-800 bg-ink-900" data-testid="video-card">
      <button
        className="relative aspect-video w-full overflow-hidden bg-ink-850 text-left"
        onClick={() => v.searchable && nav(`/explorer/${v.id}`)}
        aria-label={`Open ${v.filename} in Explorer`}
        disabled={!v.searchable}
      >
        {v.searchable && imgOk ? (
          <img
            src={`${posterUrl(v.id)}?g=${v.index?.generation_id}`}
            alt=""
            className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
            onError={() => setImgOk(false)}
          />
        ) : (
          <div className="flex h-full items-center justify-center text-fg-subtle">
            <Film size={28} aria-hidden />
          </div>
        )}
        <span className="absolute right-2 bottom-2 rounded-md bg-black/70 px-1.5 py-0.5 font-mono text-[11px] tabular">
          {fmtTime(v.duration_s)}
        </span>
        {open && (
          <div className="absolute inset-x-0 bottom-0 h-1 bg-black/40">
            <div className="h-full bg-accent transition-[width] duration-500" style={{ width: `${(v.job!.progress || 0) * 100}%` }} />
          </div>
        )}
      </button>
      <div className="flex flex-1 flex-col gap-2 p-4">
        <div className="flex items-start justify-between gap-2">
          <h3 className="truncate text-sm font-medium" title={v.filename}>
            {v.filename}
          </h3>
          <StatusBadge status={status} progress={open ? v.job!.progress : undefined} />
        </div>
        <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-fg-subtle tabular">
          <span>
            {v.width}×{v.height}
          </span>
          <span>{v.fps ? `${v.fps.toFixed(v.fps % 1 ? 2 : 0)} fps` : "VFR"}</span>
          <span className="uppercase">{v.codec}</span>
          <span>{fmtBytes(v.size_bytes)}</span>
          {v.index && <span>{v.index.n_vectors} indexed frames</span>}
        </div>
        {v.index && <div className="text-xs text-fg-muted wrap-anywhere" data-testid="active-sampling">
          {activeSampling ? <SamplingSummary sampling={activeSampling} /> : "Legacy indexing settings unavailable"}
          <div className="mt-1 text-fg-subtle">{v.index.model_key}</div>
        </div>}
        {open && v.job && <div className="text-xs text-fg-muted" aria-live="polite">
          {v.job.stage}{v.job.sampling && <div><SamplingSummary sampling={v.job.sampling} /></div>}
          {v.searchable && <div>The active index is available while this runs.</div>}
        </div>}
        {!open && v.last_job?.status === "failed" ? <div role="alert" className="text-xs text-bad wrap-anywhere">
          {v.searchable ? "Re-index failed. Previous index is still active. " : "Indexing failed. "}{v.last_job.message}
        </div> : v.status === "failed" && v.error && <div className="text-xs text-bad wrap-anywhere">{v.error}</div>}
        {!v.browser_playable && (
          <div className="text-xs text-warn">Codec may not play in the browser; search still works.</div>
        )}
        {err && <div className="text-xs text-bad">{err}</div>}
        <div className="mt-auto flex flex-wrap items-center gap-2 pt-2">
          <Button size="sm" disabled={!v.searchable} onClick={() => nav(`/explorer/${v.id}`)}>
            <Clapperboard size={14} /> Explore
          </Button>
          <Button size="sm" disabled={busy || !!open} onClick={() => setConfigure(true)}>
            <RefreshCw size={14} /> {v.searchable ? "Re-index" : "Index video"}
          </Button>
          {confirm ? (
            <span className="ml-auto flex items-center gap-1.5">
              <Button size="sm" variant="danger" disabled={busy} onClick={() => act(() => api.deleteVideo(v.id))}>
                Confirm delete
              </Button>
              <Button size="sm" onClick={() => setConfirm(false)}>
                Cancel
              </Button>
            </span>
          ) : (
            <Button size="sm" variant="danger" className="ml-auto" onClick={() => setConfirm(true)} aria-label="Delete">
              <Trash2 size={14} />
            </Button>
          )}
        </div>
      </div>
      {configure && <IndexSettings title={`${v.searchable ? "Re-index" : "Index"} ${v.filename}`} initial={activeSampling}
        action="Start indexing" onClose={() => setConfigure(false)} onSubmit={async (sampling) => {
          await api.reindex(v.id, sampling);
          onChanged();
        }} />}
    </article>
  );
}
