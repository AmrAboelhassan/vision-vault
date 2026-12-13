export type IndexSampling = { strategy: "fixed" | "hybrid"; interval_s: number; dedup: boolean };

export type Job = {
  id: string;
  video_id: string;
  status: "queued" | "running" | "done" | "failed" | "cancelled";
  progress: number;
  stage: string | null;
  message: string | null;
  model_key: string;
  created_at: number;
  finished_at: number | null;
  sampling: IndexSampling | null;
};

export type Video = {
  id: string;
  filename: string;
  sha256: string;
  size_bytes: number;
  duration_s: number;
  fps: number;
  width: number;
  height: number;
  codec: string;
  status: string;
  error: string | null;
  created_at: number;
  searchable: boolean;
  browser_playable: boolean;
  index: null | {
    generation_id: string;
    model_key: string;
    n_vectors: number;
    n_decoded: number;
    sampling: Record<string, unknown>;
    timings: Record<string, number>;
    finished_at: number;
  };
  job: Job | null;
  last_job?: Job | null;
};

export type Hit = { t: number; score: number; thumb: string | null };
export type Segment = {
  video_id: string;
  filename: string | null;
  duration_s: number | null;
  start: number;
  end: number;
  peak_t: number;
  score: number;
  n_hits: number;
  thumb: string | null;
  hits: Hit[];
};

export type SearchPolicy = "ranked" | "strict";

export type SearchResponse = {
  mode: "text" | "image";
  model_key: string;
  threshold: number | null;
  policy: SearchPolicy;
  segments: Segment[];
  no_match: boolean;
  best_score: number | null;
  n_candidates: number;
  n_accepted_frames: number;
  latency_ms: number;
  timings: Record<string, number>;
  searched_videos: number;
  score_semantics: string;
};

export type ModelInfo = {
  key: string;
  checkpoint: string;
  pretrained: string | null;
  license: string;
  default_threshold: number;
  image_threshold: number;
  extend_margin: number;
  loaded: boolean;
  is_default: boolean;
  notes: string;
};

export type SearchFilters = {
  policy?: SearchPolicy;
  video_ids?: string[];
  t_min?: number;
  t_max?: number;
  threshold?: number;
  max_results?: number;
};

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function handle<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const body = await r.json();
      if (typeof body.detail === "string") msg = body.detail;
      else if (Array.isArray(body.detail)) msg = body.detail.map((d: { msg: string }) => d.msg).join("; ");
    } catch {
      /* non-JSON error */
    }
    throw new ApiError(r.status, msg);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((r) => handle<{ status: string; version: string }>(r)),
  ready: () => fetch("/api/ready").then((r) => r.json() as Promise<{ ready: boolean; default_model: string }>),
  models: () => fetch("/api/models").then((r) => handle<{ models: ModelInfo[]; default: string }>(r)),
  videos: () => fetch("/api/videos").then((r) => handle<{ videos: Video[] }>(r)).then((d) => d.videos),
  video: (id: string) => fetch(`/api/videos/${id}`).then((r) => handle<Video>(r)),
  deleteVideo: (id: string) => fetch(`/api/videos/${id}`, { method: "DELETE" }).then((r) => handle(r)),
  reindex: (id: string, sampling?: IndexSampling) =>
    fetch(`/api/videos/${id}/index`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sampling }),
    }).then((r) => handle<Job>(r)),
  searchText: (query: string, f: SearchFilters) =>
    fetch("/api/search/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, ...f }),
    }).then((r) => handle<SearchResponse>(r)),
  searchImage: (file: File, f: SearchFilters) => {
    const fd = new FormData();
    fd.append("file", file);
    if (f.video_ids?.length) fd.append("video_ids", f.video_ids.join(","));
    if (f.t_min != null) fd.append("t_min", String(f.t_min));
    if (f.t_max != null) fd.append("t_max", String(f.t_max));
    if (f.threshold != null) fd.append("threshold", String(f.threshold));
    if (f.policy) fd.append("policy", f.policy);
    fd.append("max_results", String(f.max_results ?? 20));
    return fetch("/api/search/image", { method: "POST", body: fd }).then((r) => handle<SearchResponse>(r));
  },
  analytics: () => fetch("/api/analytics").then((r) => handle<Analytics>(r)),
  benchmarks: () => fetch("/api/benchmarks").then((r) => handle<{ reports: Record<string, unknown> }>(r)),
};

/** Upload with progress via XHR (fetch has no upload progress). */
export function uploadVideo(
  file: File,
  onProgress: (p: number) => void,
  sampling?: IndexSampling,
): Promise<{ video: Video; created: boolean; job: Job | null }> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/videos");
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    xhr.onload = () => {
      let body: { detail?: string } = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* ignore */
      }
      if (xhr.status >= 200 && xhr.status < 300) resolve(body as never);
      else reject(new ApiError(xhr.status, body.detail ?? `Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new ApiError(0, "Network error during upload"));
    const fd = new FormData();
    fd.append("file", file);
    fd.append("auto_index", "true");
    if (sampling) fd.append("sampling", JSON.stringify(sampling));
    xhr.send(fd);
  });
}

export type Analytics = {
  library: { videos: number; indexed: number; vectors: number; hours: number };
  indexing: {
    video_id: string;
    filename: string;
    model_key: string;
    duration_s: number;
    n_decoded: number;
    n_vectors: number;
    timings: Record<string, number>;
    realtime_factor: number | null;
  }[];
  jobs: Record<string, number>;
  search: { count: number; p50_ms: number | null; p95_ms: number | null; recent: { mode: string; latency_ms: number; n_results: number; ts: number }[] };
  system: Record<string, string | number | boolean>;
  config: { sampling: Record<string, unknown>; retrieval: Record<string, unknown>; batch_size: number; default_model: string };
};

export const thumbUrl = (t: string | null) => (t ? `/api/thumbs/${t}` : undefined);
export const posterUrl = (id: string) => `/api/videos/${id}/poster`;
export const streamUrl = (id: string) => `/api/videos/${id}/stream`;

export function fmtTime(s: number | null | undefined): string {
  if (s == null || !isFinite(s)) return "–";
  const m = Math.floor(s / 60);
  const sec = s - m * 60;
  const h = Math.floor(m / 60);
  const mm = h ? String(m % 60).padStart(2, "0") : String(m);
  return `${h ? h + ":" : ""}${mm}:${sec.toFixed(1).padStart(4, "0")}`;
}

export function fmtBytes(b: number): string {
  if (b < 1024) return `${b} B`;
  const u = ["KB", "MB", "GB"];
  let v = b / 1024;
  let i = 0;
  while (v >= 1024 && i < u.length - 1) {
    v /= 1024;
    i++;
  }
  return `${v.toFixed(v < 10 ? 1 : 0)} ${u[i]}`;
}
