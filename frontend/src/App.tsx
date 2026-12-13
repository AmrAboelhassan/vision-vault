import { BarChart3, Clapperboard, Library, Search } from "lucide-react";
import { Link, NavLink, Navigate, Route, Routes } from "react-router-dom";
import { StoreProvider, useStore } from "./store";
import LibraryPage from "./pages/Library";
import SearchPage from "./pages/Search";
import ExplorerPage from "./pages/Explorer";
import AnalyticsPage from "./pages/Analytics";

const NAV = [
  { to: "/library", label: "Library", icon: Library },
  { to: "/search", label: "Search", icon: Search },
  { to: "/explorer", label: "Explorer", icon: Clapperboard },
  { to: "/analytics", label: "Analytics", icon: BarChart3 },
];

function Logo() {
  return (
    <Link to="/library" aria-label="Vision Vault home" className="app-brand">
      <svg width="30" height="30" viewBox="0 0 32 32" className="shrink-0" aria-hidden>
        <rect width="32" height="32" rx="8" fill="var(--color-ink-800)" />
        <circle cx="16" cy="16" r="8" fill="none" stroke="var(--color-accent)" strokeWidth="3" />
        <circle cx="16" cy="16" r="2.6" fill="var(--color-accent)" />
      </svg>
      <div className="leading-tight">
        <div className="text-[15px] font-semibold tracking-tight">Vision Vault</div>
        <div className="text-[11px] text-fg-subtle">Local video moment search</div>
      </div>
    </Link>
  );
}

function StatusPill() {
  const { backendOk, defaultModel, videos } = useStore();
  const indexing = videos.filter((v) => v.job && ["queued", "running"].includes(v.job.status)).length;
  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-fg-muted">
      <span className="inline-flex items-center gap-1.5 rounded-full border border-ink-700 px-2.5 py-1">
        <span
          className={`h-1.5 w-1.5 rounded-full ${backendOk === false ? "bg-bad" : backendOk ? "bg-ok" : "bg-fg-subtle"}`}
        />
        {backendOk === false ? "Backend offline" : backendOk ? "Local engine" : "Connecting…"}
      </span>
      {defaultModel && (
        <span className="min-w-0 max-w-full rounded-full border border-ink-700 px-2.5 py-1 font-mono text-[11px] wrap-anywhere" title="Default embedding model">
          {defaultModel}
        </span>
      )}
      {indexing > 0 && (
        <span className="rounded-full bg-accent/10 px-2.5 py-1 text-accent">Indexing {indexing}</span>
      )}
    </div>
  );
}

function Shell() {
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">Skip to content</a>
      <aside className="app-sidebar" aria-label="Vision Vault navigation">
        <Logo />
        <nav className="app-nav" aria-label="Primary">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              aria-label={label}
              className="app-nav-link"
            >
              <Icon size={17} aria-hidden />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>
        <footer className="app-sidebar-footer">
          <p>Inference runs on this machine.</p>
          <p>Scores show cosine similarity.</p>
        </footer>
      </aside>
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex items-center justify-end border-b border-ink-800 px-5 py-2.5">
          <StatusPill />
        </header>
        <main id="main-content" tabIndex={-1} className="min-w-0 flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <Routes>
            <Route path="/" element={<Navigate to="/library" replace />} />
            <Route path="/library" element={<LibraryPage />} />
            <Route path="/search" element={<SearchPage />} />
            <Route path="/explorer" element={<ExplorerPage />} />
            <Route path="/explorer/:videoId" element={<ExplorerPage />} />
            <Route path="/analytics" element={<AnalyticsPage />} />
            <Route path="*" element={<Navigate to="/library" replace />} />
          </Routes>
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <StoreProvider>
      <Shell />
    </StoreProvider>
  );
}
