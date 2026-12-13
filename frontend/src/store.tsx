import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { api, type ModelInfo, type SearchResponse, type Video } from "./api";

type LastSearch = { label: string; response: SearchResponse; at: number } | null;

type Store = {
  videos: Video[];
  videosLoaded: boolean;
  videosError: string | null;
  refreshVideos: () => Promise<void>;
  models: ModelInfo[];
  defaultModel: string | null;
  backendOk: boolean | null;
  lastSearch: LastSearch;
  setLastSearch: (s: LastSearch) => void;
};

const Ctx = createContext<Store | null>(null);

export function StoreProvider({ children }: { children: ReactNode }) {
  const [videos, setVideos] = useState<Video[]>([]);
  const [videosLoaded, setLoaded] = useState(false);
  const [videosError, setErr] = useState<string | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [defaultModel, setDefault] = useState<string | null>(null);
  const [backendOk, setOk] = useState<boolean | null>(null);
  const [lastSearch, setLastSearch] = useState<LastSearch>(null);
  const busy = useRef(false);

  const refreshVideos = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    try {
      setVideos(await api.videos());
      setErr(null);
      setOk(true);
    } catch (e) {
      setErr((e as Error).message);
      setOk(false);
    } finally {
      busy.current = false;
      setLoaded(true);
    }
  }, []);

  useEffect(() => {
    refreshVideos();
    api
      .models()
      .then((m) => {
        setModels(m.models);
        setDefault(m.default);
      })
      .catch(() => setOk(false));
  }, [refreshVideos]);

  // Poll faster while any job is open, slower otherwise.
  const active = videos.some((v) => v.job && (v.job.status === "queued" || v.job.status === "running"));
  useEffect(() => {
    const id = setInterval(refreshVideos, active ? 800 : 5000);
    return () => clearInterval(id);
  }, [active, refreshVideos]);

  const value = useMemo(
    () => ({ videos, videosLoaded, videosError, refreshVideos, models, defaultModel, backendOk, lastSearch, setLastSearch }),
    [videos, videosLoaded, videosError, refreshVideos, models, defaultModel, backendOk, lastSearch],
  );
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}

export function useStore() {
  const s = useContext(Ctx);
  if (!s) throw new Error("StoreProvider missing");
  return s;
}
