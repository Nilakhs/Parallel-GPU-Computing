import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { Link } from "react-router-dom";
import { AlertTriangle, Check, ChevronDown, Search, X } from "lucide-react";
import copy from "../data/copy.json";

const PX = "px";
const DEG = "deg";
const PCT = "%";
const MS = "ms";
const RING_R = 7;
const RING_C = 2 * Math.PI * RING_R;

export type SearchItem = {
  id: string;
  title: string;
  category: string;
  subtitle: string;
  to: string;
};

/* ---------------- A. Hold to confirm ---------------- */
export function HoldToConfirmButton({
  label,
  onConfirm,
  disabled,
  icon,
  holdMs = 850,
  className = "",
}: {
  label: string;
  onConfirm: () => void;
  disabled?: boolean;
  icon?: ReactNode;
  holdMs?: number;
  className?: string;
}) {
  const btnRef = useRef<HTMLButtonElement>(null);
  const rafRef = useRef<number>(0);
  const progressRef = useRef<number>(0);
  const [progress, setProgress] = useState(0);
  const [holding, setHolding] = useState(false);
  const [armed, setArmed] = useState(false);

  const syncVar = useCallback((p: number) => {
    progressRef.current = p;
    setProgress(p);
    btnRef.current?.style.setProperty("--hold-progress", p.toFixed(3));
  }, []);

  const stopAnim = useCallback(() => {
    if (rafRef.current) cancelAnimationFrame(rafRef.current);
    rafRef.current = 0;
  }, []);

  const startHold = useCallback(() => {
    if (disabled) return;
    stopAnim();
    setArmed(false);
    setHolding(true);
    const startVal = progressRef.current;
    const t0 = performance.now();
    const step = (now: number) => {
      const next = Math.min(1, startVal + (now - t0) / holdMs);
      syncVar(next);
      if (next >= 1) {
        setHolding(false);
        syncVar(0);
        onConfirm();
        return;
      }
      rafRef.current = requestAnimationFrame(step);
    };
    rafRef.current = requestAnimationFrame(step);
  }, [disabled, holdMs, onConfirm, stopAnim, syncVar]);

  const cancelHold = useCallback(() => {
    setHolding(false);
    stopAnim();
    const startVal = progressRef.current;
    if (startVal <= 0) return;
    const t0 = performance.now();
    const drainMs = 240;
    const drain = (now: number) => {
      const next = Math.max(0, startVal * (1 - (now - t0) / drainMs));
      syncVar(next);
      if (next > 0) rafRef.current = requestAnimationFrame(drain);
    };
    rafRef.current = requestAnimationFrame(drain);
  }, [stopAnim, syncVar]);

  useEffect(() => () => stopAnim(), [stopAnim]);

  useEffect(() => {
    if (!armed) return;
    const timer = window.setTimeout(() => setArmed(false), 4500);
    return () => window.clearTimeout(timer);
  }, [armed]);

  const onKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return;
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (armed) {
        setArmed(false);
        onConfirm();
      } else {
        setArmed(true);
      }
    } else if (e.key === "Escape" && armed) {
      setArmed(false);
    }
  };

  const dashOffset = RING_C * (1 - progress);

  return (
    <div className="origin-menu-wrap">
      <button
        ref={btnRef}
        type="button"
        disabled={disabled}
        className={`btn hold-btn ${className}`}
        onPointerDown={startHold}
        onPointerUp={cancelHold}
        onPointerLeave={cancelHold}
        onPointerCancel={cancelHold}
        onKeyDown={onKeyDown}
        aria-label={armed ? `${label}: ${copy.interactions.holdArmed}` : `${label} (${copy.interactions.holdHint})`}
        title={copy.interactions.holdHint}
      >
        <span className="hold-btn-fill" aria-hidden="true" />
        <span className="hold-btn-content">
          <svg className="hold-ring" viewBox={copy.svg.viewBoxRing} aria-hidden="true">
            <circle className="hold-ring-track" cx={10} cy={10} r={RING_R} />
            <circle
              className="hold-ring-progress"
              cx={10}
              cy={10}
              r={RING_R}
              strokeDasharray={RING_C}
              strokeDashoffset={dashOffset}
            />
          </svg>
          {icon}
          <span>{holding ? copy.interactions.holdHint : label}</span>
        </span>
      </button>
      {armed && (
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => {
            setArmed(false);
            onConfirm();
          }}
        >
          <Check aria-hidden="true" className="btn-icon" />
          {copy.interactions.holdArmed}
        </button>
      )}
    </div>
  );
}

/* ---------------- B. Magnetic button ---------------- */
export function MagneticButton({
  children,
  className = "",
  to,
  onClick,
  type = "button",
  disabled,
  ariaLabel,
}: {
  children: ReactNode;
  className?: string;
  to?: string;
  onClick?: () => void;
  type?: "button" | "submit" | "reset";
  disabled?: boolean;
  ariaLabel?: string;
}) {
  const ref = useRef<HTMLElement>(null);

  const onMove = (e: React.PointerEvent<HTMLElement>) => {
    if (disabled || e.pointerType === "touch") return;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return;
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const nx = ((e.clientX - r.left) / Math.max(1, r.width) - 0.5) * 2;
    const ny = ((e.clientY - r.top) / Math.max(1, r.height) - 0.5) * 2;
    el.style.setProperty("--mag-x", (nx * 5).toFixed(2) + PX);
    el.style.setProperty("--mag-y", (ny * 4).toFixed(2) + PX);
    el.style.setProperty("--mag-label-x", (nx * 8).toFixed(2) + PX);
    el.style.setProperty("--mag-label-y", (ny * 6).toFixed(2) + PX);
  };

  const reset = () => {
    const el = ref.current;
    if (!el) return;
    el.style.setProperty("--mag-x", 0 + PX);
    el.style.setProperty("--mag-y", 0 + PX);
    el.style.setProperty("--mag-label-x", 0 + PX);
    el.style.setProperty("--mag-label-y", 0 + PX);
  };

  if (to) {
    return (
      <Link
        ref={ref as React.RefObject<HTMLAnchorElement>}
        to={to}
        className={`btn magnetic-btn ${className}`}
        onPointerMove={onMove}
        onPointerLeave={reset}
        aria-label={ariaLabel}
      >
        <span className="magnetic-btn-inner">{children}</span>
      </Link>
    );
  }

  return (
    <button
      ref={ref as React.RefObject<HTMLButtonElement>}
      type={type}
      disabled={disabled}
      onClick={onClick}
      className={`btn magnetic-btn ${className}`}
      onPointerMove={onMove}
      onPointerLeave={reset}
      aria-label={ariaLabel}
    >
      <span className="magnetic-btn-inner">{children}</span>
    </button>
  );
}

/* ---------------- C. Tab pill glide ---------------- */
export type GlideTabItem = {
  id: string;
  label: string;
  to?: string;
  dotClass?: string;
};

export function GlideTabs({
  items,
  activeId,
  onSelect,
  ariaLabel,
  className = "",
}: {
  items: GlideTabItem[];
  activeId: string;
  onSelect?: (id: string) => void;
  ariaLabel: string;
  className?: string;
}) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const tabRefs = useRef<Record<string, HTMLElement | null>>({});
  const prevLeftRef = useRef<number | null>(null);

  const updatePill = useCallback(() => {
    const wrap = wrapRef.current;
    const activeEl = tabRefs.current[activeId];
    if (!wrap || !activeEl) return;
    const nextLeft = activeEl.offsetLeft;
    const nextWidth = activeEl.offsetWidth;
    const prevLeft = prevLeftRef.current;
    const fast = 190;
    const catchup = 320;
    if (prevLeft !== null && prevLeft !== nextLeft) {
      const movingRight = nextLeft > prevLeft;
      wrap.style.setProperty("--pill-left-ms", (movingRight ? catchup : fast) + MS);
      wrap.style.setProperty("--pill-width-ms", (movingRight ? fast : catchup) + MS);
    }
    prevLeftRef.current = nextLeft;
    wrap.style.setProperty("--pill-left", nextLeft + PX);
    wrap.style.setProperty("--pill-width", nextWidth + PX);
    wrap.style.setProperty("--pill-opacity", String(1));
  }, [activeId]);

  useLayoutEffect(() => {
    updatePill();
  }, [updatePill, items]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(updatePill);
    ro.observe(wrap);
    return () => ro.disconnect();
  }, [updatePill]);

  return (
    <div ref={wrapRef} className={`glide-tabs ${className}`} role="tablist" aria-label={ariaLabel}>
      <span className="glide-pill" aria-hidden="true" />
      {items.map((item) => {
        const isActive = item.id === activeId;
        const inner = (
          <>
            {item.dotClass && <span className={`policy-dot ${item.dotClass}`} aria-hidden="true" />}
            <span>{item.label}</span>
          </>
        );
        if (item.to) {
          return (
            <Link
              key={item.id}
              ref={(el) => { tabRefs.current[item.id] = el; }}
              to={item.to}
              role="tab"
              aria-selected={isActive}
              className={`glide-tab ${isActive ? "is-active" : ""}`}
            >
              {inner}
            </Link>
          );
        }
        return (
          <button
            key={item.id}
            ref={(el) => { tabRefs.current[item.id] = el; }}
            type="button"
            role="tab"
            aria-selected={isActive}
            onClick={() => onSelect?.(item.id)}
            className={`glide-tab ${isActive ? "is-active" : ""}`}
          >
            {inner}
          </button>
        );
      })}
    </div>
  );
}

/* ---------------- D. Skeleton handoff ---------------- */
export function SkeletonHandoff({
  loading,
  error,
  children,
}: {
  loading: boolean;
  error: string | null;
  children: ReactNode;
}) {
  if (error) {
    return (
      <p className="status status-error" role="alert">
        <AlertTriangle aria-hidden="true" className="label-icon" />
        {error}
      </p>
    );
  }
  if (loading) {
    return (
      <div className="skeleton-stack" aria-busy="true">
        <div className="skeleton-box skeleton-card" />
        <div className="grid-two">
          <div className="skeleton-box skeleton-card" />
          <div className="skeleton-box skeleton-card" />
        </div>
        <div className="skeleton-box" />
      </div>
    );
  }
  return <div className="handoff-reveal">{children}</div>;
}

/* ---------------- E. Button to progress ---------------- */
export function ProgressActionButton({
  busy,
  busyLabel,
  label,
  icon,
  onClick,
  type = "button",
  disabled,
  className = "btn-primary",
}: {
  busy: boolean;
  busyLabel?: string;
  label: string;
  icon?: ReactNode;
  onClick?: () => void;
  type?: "button" | "submit";
  disabled?: boolean;
  className?: string;
}) {
  return (
    <button
      type={type}
      disabled={disabled || busy}
      onClick={onClick}
      aria-busy={busy}
      className={`btn progress-btn ${className} ${busy ? "is-busy" : ""}`}
    >
      {busy && <span className="progress-btn-sweep" aria-hidden="true" />}
      {icon}
      <span>{busy ? (busyLabel ?? copy.interactions.runningLabel) : label}</span>
    </button>
  );
}

/* ---------------- F. Origin-aware menu ---------------- */
export type OriginMenuItem = {
  id: string;
  label: string;
  description?: string;
  onSelect: () => void;
};

export function OriginMenu({
  triggerLabel,
  triggerIcon,
  items,
  className = "",
}: {
  triggerLabel: string;
  triggerIcon?: ReactNode;
  items: OriginMenuItem[];
  className?: string;
}) {
  const [open, setOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  useLayoutEffect(() => {
    if (!open) return;
    const trig = triggerRef.current;
    const panel = panelRef.current;
    if (!trig || !panel) return;
    const tr = trig.getBoundingClientRect();
    const pr = panel.getBoundingClientRect();
    const pad = 16;
    const rawLeft = Math.min(window.innerWidth - pr.width - pad, Math.max(pad, tr.left));
    const spaceBelow = window.innerHeight - tr.bottom - pad;
    const openUp = spaceBelow < pr.height && tr.top > pr.height + pad;
    const top = openUp ? Math.max(pad, tr.top - pr.height - 8) : Math.min(window.innerHeight - pr.height - pad, tr.bottom + 8);
    const originX = ((tr.left + tr.width / 2 - rawLeft) / Math.max(1, pr.width)) * 100;
    const originY = openUp ? 100 : 0;
    panel.style.setProperty("--menu-top", top.toFixed(1) + PX);
    panel.style.setProperty("--menu-left", rawLeft.toFixed(1) + PX);
    panel.style.setProperty("--menu-origin-x", originX.toFixed(1) + PCT);
    panel.style.setProperty("--menu-origin-y", originY + PCT);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (!panelRef.current?.contains(target) && !triggerRef.current?.contains(target)) {
        setOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };
    document.addEventListener("mousedown", onDocDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDocDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  return (
    <div className="origin-menu-wrap">
      <button
        ref={triggerRef}
        type="button"
        className={`btn ${className}`}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={triggerLabel || copy.interactions.menuAria}
        onClick={() => setOpen((v) => !v)}
      >
        {triggerIcon}
        {triggerLabel && <span>{triggerLabel}</span>}
        {triggerLabel && <ChevronDown aria-hidden="true" className="btn-icon" />}
      </button>
      {open &&
        (typeof document !== "undefined" ? (
          createPortal(
            <div ref={panelRef} className="origin-menu-panel" role="menu">
              {items.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="menuitem"
                  className="origin-menu-item"
                  onClick={() => {
                    setOpen(false);
                    item.onSelect();
                  }}
                >
                  <strong>{item.label}</strong>
                  {item.description && <span className="search-hit-sub">{item.description}</span>}
                </button>
              ))}
            </div>,
            document.body,
          )
        ) : (
          <div ref={panelRef} className="origin-menu-panel" role="menu">
            {items.map((item) => (
              <button
                key={item.id}
                type="button"
                role="menuitem"
                className="origin-menu-item"
                onClick={() => {
                  setOpen(false);
                  item.onSelect();
                }}
              >
                <strong>{item.label}</strong>
                {item.description && <span className="search-hit-sub">{item.description}</span>}
              </button>
            ))}
          </div>
        ))}
    </div>
  );
}

/* ---------------- G. Search expand ---------------- */
export function SearchExpand({
  items,
  onNavigate,
}: {
  items: SearchItem[];
  onNavigate: (item: SearchItem) => void;
}) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onGlobalKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isTyping =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        Boolean(target?.isContentEditable);
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen(true);
      } else if (!isTyping && !open && e.key === "/") {
        e.preventDefault();
        setOpen(true);
      }
    };
    window.addEventListener("keydown", onGlobalKey);
    return () => window.removeEventListener("keydown", onGlobalKey);
  }, [open]);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onDocDown = (e: MouseEvent) => {
      if (!wrapRef.current?.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDocDown);
    return () => document.removeEventListener("mousedown", onDocDown);
  }, [open]);

  const trimmed = query.trim().toLowerCase();
  const hits = trimmed
    ? items.filter((it) =>
        it.title.toLowerCase().includes(trimmed) ||
        it.subtitle.toLowerCase().includes(trimmed) ||
        it.category.toLowerCase().includes(trimmed),
      ).slice(0, 8)
    : [];

  return (
    <div ref={wrapRef} className="search-expand">
      <div className={`search-shell ${open ? "is-open" : ""}`}>
        <button
          type="button"
          className="search-toggle-btn"
          aria-label={copy.interactions.searchAria}
          aria-expanded={open}
          onClick={() => {
            if (open && !query) setOpen(false);
            else setOpen(true);
          }}
        >
          <Search aria-hidden="true" className="btn-icon" />
        </button>
        <input
          ref={inputRef}
          type="search"
          className="search-input"
          value={query}
          tabIndex={open ? 0 : -1}
          placeholder={copy.interactions.searchPlaceholder}
          aria-label={copy.interactions.searchAria}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setQuery("");
              setOpen(false);
              inputRef.current?.blur();
            } else if (e.key === "Enter" && hits.length > 0) {
              onNavigate(hits[0]);
              setQuery("");
              setOpen(false);
              inputRef.current?.blur();
            }
          }}
        />
        {open && query && (
          <button
            type="button"
            className="search-toggle-btn"
            aria-label={copy.interactions.holdCancel}
            onClick={() => {
              setQuery("");
              inputRef.current?.focus();
            }}
          >
            <X aria-hidden="true" className="btn-icon" />
          </button>
        )}
      </div>
      {open && trimmed.length > 0 && (
        hits.length === 0 ? (
          <div className="search-results-popover" role="status">
            <p className="search-hit-sub">{copy.interactions.searchEmpty}</p>
          </div>
        ) : (
          <div className="search-results-popover" role="listbox" aria-label={copy.interactions.searchAria}>
            {hits.map((hit) => (
              <button
                key={hit.id}
                type="button"
                role="option"
                aria-selected={false}
                className="search-hit"
                onClick={() => {
                  onNavigate(hit);
                  setQuery("");
                  setOpen(false);
                  inputRef.current?.blur();
                }}
              >
                <span className="search-hit-meta">{hit.category}</span>
                <strong>{hit.title}</strong>
                <span className="search-hit-sub">{hit.subtitle}</span>
              </button>
            ))}
          </div>
        )
      )}
    </div>
  );
}

/* ---------------- H. Velocity tilt ---------------- */
export function VelocityTiltChip({
  label,
  meta,
  dotClass,
  onRemove,
  removeLabel,
}: {
  label: string;
  meta?: string;
  dotClass?: string;
  onRemove?: () => void;
  removeLabel?: string;
}) {
  const chipRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ active: boolean; startX: number; lastX: number; lastT: number }>({
    active: false, startX: 0, lastX: 0, lastT: 0,
  });
  const [dragging, setDragging] = useState(false);

  const onDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { active: true, startX: e.clientX, lastX: e.clientX, lastT: performance.now() };
    setDragging(true);
  };

  const onMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d.active || !chipRef.current) return;
    const now = performance.now();
    const dt = Math.max(8, now - d.lastT);
    const vx = (e.clientX - d.lastX) / dt;
    const dx = Math.max(-42, Math.min(42, e.clientX - d.startX));
    const tilt = Math.max(-11, Math.min(11, vx * 14));
    chipRef.current.style.setProperty("--chip-x", dx.toFixed(1) + PX);
    chipRef.current.style.setProperty("--chip-y", (-Math.abs(tilt) * 0.25).toFixed(1) + PX);
    chipRef.current.style.setProperty("--chip-tilt", tilt.toFixed(2) + DEG);
    d.lastX = e.clientX;
    d.lastT = now;
  };

  const settle = () => {
    if (!dragRef.current.active) return;
    dragRef.current.active = false;
    setDragging(false);
    const el = chipRef.current;
    if (!el) return;
    el.style.setProperty("--chip-x", 0 + PX);
    el.style.setProperty("--chip-y", 0 + PX);
    el.style.setProperty("--chip-tilt", 0 + DEG);
  };

  return (
    <div
      ref={chipRef}
      className={`velocity-chip ${dragging ? "is-dragging" : ""}`}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={settle}
      onPointerCancel={settle}
    >
      {dotClass && <span className={`policy-dot ${dotClass}`} aria-hidden="true" />}
      <span className="code">{label}</span>
      {meta && <span className="text-muted">{meta}</span>}
      {onRemove && (
        <button
          type="button"
          className="search-toggle-btn"
          aria-label={removeLabel ?? label}
          onClick={onRemove}
        >
          <X aria-hidden="true" className="btn-icon" />
        </button>
      )}
    </div>
  );
}

/* ---------------- I. Liquid heart ---------------- */
const FAV_STORAGE_KEY = "pgc-cosmic-favs";

function readFavs(): Record<string, boolean> {
  try {
    return JSON.parse(localStorage.getItem(FAV_STORAGE_KEY) || "{}") as Record<string, boolean>;
  } catch {
    return {};
  }
}

export function LiquidHeartButton({
  itemId,
  label,
}: {
  itemId: string;
  label?: string;
}) {
  const btnRef = useRef<HTMLButtonElement>(null);
  const [liked, setLiked] = useState<boolean>(() => Boolean(readFavs()[itemId]));
  const [sloshing, setSloshing] = useState(false);

  useLayoutEffect(() => {
    btnRef.current?.style.setProperty("--heart-fill-y", (liked ? 0 : 24) + PX);
  }, [liked]);

  const toggle = () => {
    const next = !liked;
    setLiked(next);
    if (next) {
      setSloshing(true);
      window.setTimeout(() => setSloshing(false), 700);
    }
    try {
      const current = readFavs();
      current[itemId] = next;
      localStorage.setItem(FAV_STORAGE_KEY, JSON.stringify(current));
    } catch {
      /* ignore storage restrictions */
    }
  };

  const clipId = `heart-clip-${itemId}`;

  return (
    <button
      ref={btnRef}
      type="button"
      className={`liquid-heart-btn ${liked ? "is-liked" : ""} ${sloshing ? "is-sloshing" : ""}`}
      aria-pressed={liked}
      aria-label={label ? `${copy.interactions.favoriteAria}: ${label}` : copy.interactions.favoriteAria}
      onClick={toggle}
    >
      <svg className="liquid-heart-svg" viewBox={copy.svg.viewBoxSquare} aria-hidden="true">
        <defs>
          <clipPath id={clipId}>
            <path d={copy.svg.heartPath} />
          </clipPath>
        </defs>
        <g clipPath={`url(#${clipId})`}>
          <path className="liquid-heart-wave" d={copy.svg.wavePath} fill="currentColor" />
        </g>
        <path
          d={copy.svg.heartPath}
          fill="none"
          stroke="currentColor"
          strokeWidth={1.8}
        />
      </svg>
    </button>
  );
}
