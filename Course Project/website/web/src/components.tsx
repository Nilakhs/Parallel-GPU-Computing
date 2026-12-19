// Shared building blocks (DESIGN_WEB 12.3). Layout only: words and numbers come from API or verified JSON data modules (S2).
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  AlertTriangle,
  ArrowUpToLine,
  BarChart3,
  BookOpen,
  CircleCheck,
  Compass,
  Cpu,
  Database,
  FlaskConical,
  Menu,
  Orbit,
  RotateCcw,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import canvasCfg from "./data/canvas.json";
import copy from "./data/copy.json";
import industry from "./data/industry.json";
import { BigBangIntro, clearIntroSeen, getInitialIntroStage, type IntroStage } from "./components/BigBangIntro";
import { CosmicBackground } from "./components/CosmicBackground";
import { OriginMenu, SearchExpand, type SearchItem } from "./components/interactions";
import type { Card as CardT, Figure, Label as LabelT, Table as TableT } from "./types";

const PX = "px";
const MS = "ms";
const REVEAL_BUFFER_PX = 120;

const ICONS: Record<string, LucideIcon> = {
  measured: Cpu, simulated: FlaskConical, helios: Database, upper_bound: ArrowUpToLine,
  not_fair: AlertTriangle, validation: CircleCheck,
};

const NAV_ICONS: Record<string, LucideIcon> = {
  "/": Compass,
  "/policies": Orbit,
  "/simulator": Cpu,
  "/results": BarChart3,
  "/industry": BookOpen,
};

/** D13: a label is words plus an icon, never colour alone. */
export function Label({ label }: { label: LabelT }) {
  const Icon = ICONS[label.id] ?? FlaskConical;
  return (
    <span className={`label label-${label.id.replace("_", "-")}`} data-testid="label">
      <Icon aria-hidden="true" className="label-icon" />
      {label.words}
    </span>
  );
}

/** D5: code columns (Job, Seed) in the code font; numbers right-aligned with tabular figures. */
export function DataTable({ table, caption }: { table: TableT; caption?: string }) {
  return (
    <div className="table-wrap">
      <table className="data-table">
        {caption && <caption>{caption}</caption>}
        <thead>
          <tr>{table.columns.map((c) => <th key={c.name} className={c.numeric ? "num" : undefined} scope="col">{c.name}</th>)}</tr>
        </thead>
        <tbody>
          {table.rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) => {
                const c = table.columns[j];
                return <td key={j} className={[c.numeric && "num", c.code && "code"].filter(Boolean).join(" ") || undefined}>{cell}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A1: a figure built in Python, drawn by plotly.js (loaded only when a chart is shown). */
export function Chart({ figure, title }: { figure: Figure; title: string }) {
  const el = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const node = el.current;
    let gone = false;
    let purge: ((n: HTMLElement) => void) | null = null;
    import("plotly.js-dist-min").then(({ default: Plotly }) => {
      if (gone || !node) return;
      purge = Plotly.purge;
      Plotly.react(node, figure.data as object[], figure.layout as object, { displayModeBar: false, responsive: true });
    });
    return () => { gone = true; if (node && purge) purge(node); };
  }, [figure]);
  return (
    <div className="chart-surface">
      <div ref={el} className="chart" role="img" aria-label={title} />
    </div>
  );
}

export function Card({ card }: { card: CardT }) {
  return (
    <section className={`card card-${card.kind}`} aria-labelledby={card.title ? `h-${card.key}` : undefined}>
      {(card.title || card.label) && (
        <header className="card-head">
          {card.title && <h2 id={`h-${card.key}`}>{card.title}</h2>}
          {card.label && <Label label={card.label} />}
        </header>
      )}
      {card.body.map((p, i) => (
        <p key={i}>{p.lead && <strong>{p.lead} </strong>}{p.text}</p>
      ))}
      {card.tables.map((t) => <DataTable key={t.key} table={t} />)}
      {card.chart && <Chart figure={card.chart} title={card.title ?? ""} />}
      {card.limits && <p className="limits">{card.limits}</p>}
    </section>
  );
}

/** D18: each page sets its own browser title. */
export function useTitle(title: string | undefined) {
  useEffect(() => {
    if (title) document.title = title;
  }, [title]);
}

function activeNavId(pathname: string): string {
  if (pathname === "/schedulers" || pathname === "/policies") return "/policies";
  if (pathname === "/simulator") return "/simulator";
  if (pathname === "/results" || pathname === "/lab") return "/results";
  if (pathname === "/industry") return "/industry";
  return "/";
}

type NavTabItem = {
  id: string;
  label: string;
  to: string;
  icon?: LucideIcon;
};

function NavGlideTabs({
  items,
  activeId,
  ariaLabel,
}: {
  items: NavTabItem[];
  activeId: string;
  ariaLabel: string;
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
    Object.values(tabRefs.current).forEach((el) => {
      if (el) ro.observe(el);
    });
    return () => ro.disconnect();
  }, [updatePill, items]);

  return (
    <div ref={wrapRef} className="glide-tabs" role="tablist" aria-label={ariaLabel}>
      <span className="glide-pill" aria-hidden="true" />
      {items.map((item) => {
        const isActive = item.id === activeId;
        const Icon = item.icon;
        return (
          <Link
            key={item.id}
            ref={(el) => { tabRefs.current[item.id] = el; }}
            to={item.to}
            role="tab"
            aria-selected={isActive}
            className={`glide-tab ${isActive ? "is-active" : ""}`}
          >
            {Icon && <Icon aria-hidden="true" className="nav-tab-icon" />}
            <span>{item.label}</span>
          </Link>
        );
      })}
    </div>
  );
}

function OrbitalEmblem() {
  return (
    <span className="brand-emblem" aria-hidden="true">
      <svg className="orbital-emblem-svg" viewBox={canvasCfg.emblemViewBox}>
        <circle className="orbital-emblem-ring" cx={18} cy={18} r={13} />
        <ellipse className="orbital-emblem-tilt" cx={18} cy={18} rx={14} ry={5.5} />
        <circle className="orbital-emblem-sat" cx={31} cy={18} r={2.2} />
        <circle className="orbital-emblem-core" cx={18} cy={18} r={3.6} />
      </svg>
    </span>
  );
}

export function Header({
  site,
  links,
  onReplayBigBang,
}: {
  site?: string;
  links?: { to: string; text: string }[];
  onReplayBigBang?: () => void;
}) {
  const { pathname } = useLocation();
  const navigate = useNavigate();

  const navItems: NavTabItem[] = useMemo(() => {
    const base = copy.nav.map((n) => ({
      id: n.to,
      label: n.label,
      to: n.to,
      icon: NAV_ICONS[n.to],
    }));
    if (links && links.length > 0 && pathname === "/legacy-header") {
      return links.map((l) => ({
        id: l.to,
        label: l.text,
        to: l.to,
        icon: NAV_ICONS[l.to],
      }));
    }
    return base;
  }, [links, pathname]);

  const searchItems: SearchItem[] = useMemo(() => {
    const navHits: SearchItem[] = copy.overview.cards.map((c) => ({
      id: `nav-${c.to}`,
      title: c.title,
      category: c.badge,
      subtitle: c.text,
      to: c.to,
    }));
    const sysHits: SearchItem[] = industry.industrySystems.map((s) => ({
      id: `sys-${s.id}`,
      title: s.name,
      category: s.status,
      subtitle: s.projectModel,
      to: "/industry",
    }));
    const paperHits: SearchItem[] = industry.papers.map((p) => ({
      id: `paper-${p.id}`,
      title: `${p.id} · ${p.name}`,
      category: `${p.group} · ${p.venue}`,
      subtitle: p.finding,
      to: "/industry",
    }));
    return [...navHits, ...sysHits, ...paperHits];
  }, []);

  const currentId = activeNavId(pathname);

  return (
    <header className="cosmic-header">
      <div className="cosmic-header-inner">
        <Link to="/" className="brand-link">
          <OrbitalEmblem />
          <span className="brand-text-group">
            <span className="brand-title">{site ?? copy.siteTitle}</span>
            <span className="brand-sub">
              <span className="brand-live-dot" aria-hidden="true" />
              <span>{copy.siteSubtitle}</span>
            </span>
          </span>
        </Link>

        <nav className="desktop-nav" aria-label="Main">
          <NavGlideTabs items={navItems} activeId={currentId} ariaLabel="Main" />
        </nav>

        <div className="header-actions">
          {onReplayBigBang && (
            <button
              type="button"
              className="btn bigbang-trigger-btn"
              aria-label={copy.bigBang.replayAria}
              onClick={onReplayBigBang}
            >
              <Sparkles aria-hidden="true" className="btn-icon" />
              <span className="bigbang-trigger-label">{copy.bigBang.replayLabel}</span>
            </button>
          )}
          <SearchExpand items={searchItems} onNavigate={(hit) => navigate(hit.to)} />
          <div className="mobile-nav-trigger">
            <OriginMenu
              triggerLabel=""
              triggerIcon={<Menu aria-hidden="true" className="btn-icon" />}
              items={copy.nav.map((n) => ({
                id: n.to,
                label: n.label,
                onSelect: () => navigate(n.to),
              }))}
            />
          </div>
        </div>
      </div>
      {/* Hidden semantic NavLink fallback for assistive compatibility when needed */}
      <div hidden>
        {links?.map((l) => <NavLink key={l.to} to={l.to}>{l.text}</NavLink>)}
      </div>
    </header>
  );
}

export function CosmicShell({ children, site }: { children: ReactNode; site?: string }) {
  const { pathname } = useLocation();
  const shellRef = useRef<HTMLDivElement>(null);
  const [introStage, setIntroStage] = useState<IntroStage>(() => getInitialIntroStage());
  const [postBang, setPostBang] = useState<boolean>(false);

  useEffect(() => {
    window.scrollTo?.(0, 0);
  }, [pathname]);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const root = document.documentElement;
    const updateScroll = () => {
      const maxScroll = Math.max(1, root.scrollHeight - window.innerHeight);
      const ratio = root.scrollHeight <= window.innerHeight ? 0 : Math.min(1, Math.max(0, window.scrollY / maxScroll));
      root.style.setProperty("--scroll-progress", ratio.toFixed(3));
    };
    updateScroll();
    window.addEventListener("scroll", updateScroll, { passive: true });
    window.addEventListener("resize", updateScroll, { passive: true });
    const ro = typeof ResizeObserver === "function" ? new ResizeObserver(updateScroll) : null;
    ro?.observe(root);
    return () => {
      window.removeEventListener("scroll", updateScroll);
      window.removeEventListener("resize", updateScroll);
      ro?.disconnect();
    };
  }, [pathname, introStage]);

  useEffect(() => {
    const shell = shellRef.current;
    if (!shell || typeof window === "undefined") return;
    const selector = ".card, .editorial-band, .kpi-tile";
    const reduced =
      typeof IntersectionObserver === "undefined" ||
      window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;
    const targets = Array.from(shell.querySelectorAll(selector));
    if (reduced) {
      targets.forEach((el) => el.classList.add("is-inview"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-inview");
            io.unobserve(entry.target);
          }
        }
      },
      { threshold: 0.01 },
    );
    const watch = (el: Element) => {
      if (el.classList.contains("is-inview")) return;
      const rect = el.getBoundingClientRect();
      if (rect.top < window.innerHeight + REVEAL_BUFFER_PX) {
        el.classList.add("reveal-watch", "is-inview");
        io.unobserve(el);
        return;
      }
      if (!el.classList.contains("reveal-watch")) {
        el.classList.add("reveal-watch");
        io.observe(el);
      }
    };
    const sweepVisible = () => {
      shell.querySelectorAll(".reveal-watch:not(.is-inview)").forEach(watch);
    };
    targets.forEach(watch);
    const rafCheck = window.requestAnimationFrame(sweepVisible);
    const mo =
      typeof MutationObserver === "function"
        ? new MutationObserver((mutations) => {
            for (const m of mutations) {
              m.addedNodes.forEach((node) => {
                if (!(node instanceof Element)) return;
                if (node.matches(selector)) watch(node);
                node.querySelectorAll(selector).forEach(watch);
              });
            }
          })
        : null;
    mo?.observe(shell, { childList: true, subtree: true });
    window.addEventListener("scroll", sweepVisible, { passive: true });
    return () => {
      window.cancelAnimationFrame(rafCheck);
      window.removeEventListener("scroll", sweepVisible);
      mo?.disconnect();
      io.disconnect();
    };
  }, [pathname, introStage]);

  const handleStartBang = useCallback(() => {
    setPostBang(false);
    window.scrollTo?.(0, 0);
    setIntroStage("exploding");
  }, []);

  const handleBangDone = useCallback(() => {
    setIntroStage("done");
    setPostBang(true);
  }, []);

  useEffect(() => {
    if (!postBang) return;
    const timer = window.setTimeout(() => setPostBang(false), 780);
    return () => window.clearTimeout(timer);
  }, [postBang]);

  const replayBang = useCallback(() => {
    setPostBang(false);
    window.scrollTo?.(0, 0);
    setIntroStage("exploding");
  }, []);

  const resetToStartGate = useCallback(() => {
    clearIntroSeen();
    setPostBang(false);
    window.scrollTo?.(0, 0);
    setIntroStage("gate");
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches) return;
    if (window.matchMedia?.("(pointer: coarse)")?.matches) return;

    const root = document.documentElement;
    const onMove = (e: PointerEvent) => {
      root.style.setProperty("--aura-x", e.clientX + PX);
      root.style.setProperty("--aura-y", e.clientY + PX);
      const target = e.target as HTMLElement | null;
      const card = target?.closest(".card, .kpi-tile, .diag-strip") as HTMLElement | null;
      if (card) {
        const rect = card.getBoundingClientRect();
        card.style.setProperty("--spot-x", Math.round(e.clientX - rect.left) + PX);
        card.style.setProperty("--spot-y", Math.round(e.clientY - rect.top) + PX);
      }
    };

    window.addEventListener("pointermove", onMove, { passive: true });
    return () => window.removeEventListener("pointermove", onMove);
  }, []);

  return (
    <>
      <BigBangIntro stage={introStage} onStart={handleStartBang} onDone={handleBangDone} />
      <CosmicBackground />
      {introStage === "done" && <div className="cosmic-scroll-bar" aria-hidden="true" />}
      <div className="cosmic-cursor-aura" aria-hidden="true" />
      <div
        ref={shellRef}
        className={`app-shell ${introStage !== "done" ? "is-behind-bang" : ""} ${postBang ? "is-post-bang" : ""}`}
      >
        <Header site={site} onReplayBigBang={replayBang} />
        <main className="page">
          <div key={pathname} className="page-transition-stage">
            {children}
          </div>
        </main>
        <footer className="cosmic-footer">
          <div className="cosmic-footer-inner">
            <span className="text-muted">{copy.footerNote}</span>
            <div className="row">
              {copy.nav.map((item) => (
                <Link key={item.to} to={item.to} className="footer-nav-link">
                  {item.label}
                </Link>
              ))}
            </div>
          </div>
        </footer>
      </div>
      {introStage === "done" && (
        <button
          type="button"
          className="btn corner-reset-btn"
          aria-label={copy.bigBang.cornerResetAria}
          onClick={resetToStartGate}
        >
          <RotateCcw aria-hidden="true" className="btn-icon" />
          <span>{copy.bigBang.cornerResetLabel}</span>
        </button>
      )}
    </>
  );
}

export function Status({ error, loading }: { error: string | null; loading: boolean }) {
  if (error) return <p className="status status-error" role="alert"><AlertTriangle aria-hidden="true" className="label-icon" />{error}</p>;
  if (loading) return <div className="status status-loading skeleton-box" aria-busy="true" />;
  return null;
}
