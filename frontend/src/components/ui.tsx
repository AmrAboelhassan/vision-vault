import { AlertTriangle, CheckCircle2, CircleDashed, Loader2, XCircle } from "lucide-react";
import type { ButtonHTMLAttributes, ReactNode } from "react";

export function PageHeader({ title, subtitle, actions }: { title: string; subtitle?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        <h1 className="text-xl font-semibold tracking-tight wrap-anywhere sm:text-2xl">{title}</h1>
        {subtitle && <p className="mt-1 max-w-2xl text-sm text-fg-muted">{subtitle}</p>}
      </div>
      {actions && <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

type BtnProps = ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "danger"; size?: "sm" | "md" };

export function Button({ variant = "ghost", size = "md", className = "", ...rest }: BtnProps) {
  const base =
    "inline-flex items-center justify-center gap-1.5 rounded-lg font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50";
  const sizes = size === "sm" ? "h-8 px-2.5 text-xs" : "h-10 px-4 text-sm";
  const variants = {
    primary: "bg-accent text-accent-ink hover:bg-accent-strong",
    ghost: "border border-ink-700 text-fg hover:bg-ink-800",
    danger: "border border-bad/40 text-bad hover:bg-bad/10",
  }[variant];
  return <button className={`${base} ${sizes} ${variants} ${className}`} {...rest} />;
}

export function StatusBadge({ status, progress }: { status: string; progress?: number }) {
  const map: Record<string, { icon: ReactNode; label: string; cls: string }> = {
    ready: { icon: <CheckCircle2 size={13} />, label: "Searchable", cls: "text-ok border-ok/30 bg-ok/10" },
    indexing: {
      icon: <Loader2 size={13} className="animate-spin" />,
      label: progress != null ? `Indexing ${Math.round(progress * 100)}%` : "Indexing",
      cls: "text-accent border-accent/30 bg-accent/10",
    },
    queued: { icon: <CircleDashed size={13} />, label: "Queued", cls: "text-fg-muted border-ink-600 bg-ink-800" },
    registered: { icon: <CircleDashed size={13} />, label: "Not indexed", cls: "text-fg-muted border-ink-600 bg-ink-800" },
    failed: { icon: <XCircle size={13} />, label: "Failed", cls: "text-bad border-bad/30 bg-bad/10" },
  };
  const m = map[status] ?? map.registered;
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${m.cls}`}>
      {m.icon}
      {m.label}
    </span>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex items-start gap-3 rounded-xl border border-bad/30 bg-bad/5 px-4 py-3 text-sm">
      <AlertTriangle size={16} className="mt-0.5 shrink-0 text-bad" aria-hidden />
      <div className="min-w-0 flex-1 wrap-anywhere">{message}</div>
      {onRetry && (
        <button onClick={onRetry} className="text-xs font-medium text-fg underline underline-offset-2">
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ icon, title, body, action }: { icon: ReactNode; title: string; body: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center rounded-2xl border border-dashed border-ink-700 px-6 py-14 text-center">
      <div className="mb-3 text-fg-subtle">{icon}</div>
      <div className="text-sm font-medium">{title}</div>
      <div className="mt-1 max-w-md text-sm text-fg-muted">{body}</div>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function ScoreBar({ score, threshold }: { score: number; threshold: number | null }) {
  if (threshold === null) {
    return <span className="font-mono text-xs text-fg-muted tabular" title="Cosine similarity">{score.toFixed(3)}</span>;
  }
  // Visual position of the raw cosine above the acceptance threshold; not a probability.
  // Text-image cosines rarely exceed the threshold by more than ~0.08 (dev data); image-image
  // thresholds sit near 0.8-0.9, leaving ~0.1 of headroom.
  const span = threshold < 0.5 ? 0.08 : 0.1;
  const pct = Math.max(4, Math.min(100, ((score - threshold) / span) * 100));
  return (
    <div className="flex items-center gap-2" title="Cosine similarity between the query and the best frame (not a probability)">
      <div className="h-1.5 w-16 overflow-hidden rounded-full bg-ink-700">
        <div className="h-full rounded-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
      <span className="font-mono text-xs text-fg-muted tabular">{score.toFixed(3)}</span>
    </div>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="text-xs text-fg-subtle">{label}</div>
      <div className="mt-1 text-2xl font-semibold tracking-tight tabular">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-fg-muted wrap-anywhere">{hint}</div>}
    </div>
  );
}
