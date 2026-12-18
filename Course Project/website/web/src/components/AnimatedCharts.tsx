import { useEffect, useMemo, useRef, useState } from "react";
import { Activity, Cpu, Orbit, Pause, Play, SkipBack, SkipForward } from "lucide-react";
import copy from "../data/copy.json";
import { fmt } from "../format";
import type { Home, SchedulerTab, SchedulersResponse, Table } from "../types";

const ZERO = 0;
const HALF = 0.5;
const ONE = 1;
const TWO = 2;
const THREE = 3;
const FOUR = 4;
const FIVE = 5;
const SIX = 6;
const EIGHT = 8;
const TEN = 10;
const TWELVE = 12;
const FOURTEEN = 14;
const TWENTY = 20;
const TWENTY_FOUR = 24;
const FORTY = 40;
const FIFTY = 50;
const SIXTY_FIVE = 65;
const HUNDRED = 100;
const HUNDRED_FORTY = 140;
const HUNDRED_EIGHTY = 180;
const THOUSAND = 1000;
const PCT = "%";
const PCT_FIFTY = FIFTY + PCT;
const PCT_ZERO = ZERO + PCT;
const PCT_SIXTY_FIVE = SIXTY_FIVE + PCT;
const PCT_HUNDRED = HUNDRED + PCT;
const PCT_NEG_TWENTY = -TWENTY + PCT;
const PCT_NEG_FORTY = -FORTY + PCT;
const PCT_HUNDRED_FORTY = HUNDRED_FORTY + PCT;
const PCT_HUNDRED_EIGHTY = HUNDRED_EIGHTY + PCT;

const ANIM_MS = 560;
const ORBIT_ANIM_MS = 820;

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function useEntranceProgress(triggerKey: string, durationMs = ANIM_MS): number {
  const [progress, setProgress] = useState<number>(() => (prefersReducedMotion() ? ONE : ZERO));

  useEffect(() => {
    if (prefersReducedMotion()) {
      setProgress(ONE);
      return;
    }
    setProgress(ZERO);
    let rafId = ZERO;
    let t0: number | null = null;
    const step = (now: number) => {
      if (t0 === null) t0 = now;
      const elapsed = Math.min(ONE, (now - t0) / durationMs);
      const eased = ONE - Math.pow(ONE - elapsed, THREE);
      setProgress(eased);
      if (elapsed < ONE) {
        rafId = window.requestAnimationFrame(step);
      }
    };
    rafId = window.requestAnimationFrame(step);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [triggerKey, durationMs]);

  return progress;
}

function policyVisualClasses(policyName: string): { fill: string; dot: string } {
  const lower = policyName.toLowerCase();
  if (lower.includes("besteffort") || lower.includes("befifo")) {
    return { fill: "gantt-fill-befifo", dot: "policy-dot-befifo" };
  }
  if (lower.includes("qssf_be") || lower.includes("qssf-be")) {
    return { fill: "gantt-fill-qssf-be", dot: "policy-dot-qssf-be" };
  }
  if (lower.includes("qssf")) {
    return { fill: "gantt-fill-qssf", dot: "policy-dot-qssf" };
  }
  if (lower.includes("pbf")) {
    return { fill: "gantt-fill-pbf", dot: "policy-dot-pbf" };
  }
  if (lower.includes("backfill")) {
    return { fill: "gantt-fill-backfill", dot: "policy-dot-backfill" };
  }
  if (lower.includes("sjf")) {
    return { fill: "gantt-fill-sjf", dot: "policy-dot-sjf" };
  }
  return { fill: "gantt-fill-fifo", dot: "policy-dot-fifo" };
}

function shortPolicyLabel(policyName: string): string {
  const lower = policyName.toLowerCase();
  if (lower.includes("besteffort")) {
    return copy.resultsPage.heliosPolicies.find((p) => p.match === "BestEffortFIFO")?.short ?? policyName;
  }
  return policyName;
}

/* ---------------- 1. Fair Means Animated Chart ---------------- */
const FAIR_W = 680;
const FAIR_H = 260;
const FAIR_PAD_L = 58;
const FAIR_PAD_R = 28;
const FAIR_PAD_T = 34;
const FAIR_PAD_B = 46;
const FAIR_PLOT_W = FAIR_W - FAIR_PAD_L - FAIR_PAD_R;
const FAIR_PLOT_H = FAIR_H - FAIR_PAD_T - FAIR_PAD_B;
const FAIR_TICKS = [ZERO, 0.25, HALF, 0.75, ONE];

export function AnimatedFairMeansChart({
  table,
  rows: rawRows,
}: {
  table?: Table;
  rows?: string[][];
}) {
  const metrics = copy.resultsPage.fairMetrics;
  const [metricId, setMetricId] = useState(metrics[ZERO].id);
  const activeMetric = metrics.find((m) => m.id === metricId) ?? metrics[ZERO];
  const progress = useEntranceProgress(metricId, ANIM_MS);

  const sourceRows = table?.rows ?? rawRows ?? [];

  const bars = useMemo(() => {
    return sourceRows.map((row) => {
      const policy = String(row[ZERO] ?? "");
      const num = Number(row[activeMetric.colIndex] ?? ZERO);
      const safeVal = Number.isFinite(num) ? num : ZERO;
      return {
        policy,
        shortName: shortPolicyLabel(policy),
        value: safeVal,
        classes: policyVisualClasses(policy),
      };
    });
  }, [sourceRows, activeMetric.colIndex]);

  if (bars.length === ZERO) return null;

  const maxRaw = Math.max(ONE, ...bars.map((b) => b.value));
  const yMax = Math.ceil((maxRaw * 1.16) / TEN) * TEN;
  const minVal = Math.min(...bars.map((b) => b.value));

  const slotW = FAIR_PLOT_W / bars.length;
  const barW = Math.min(84, slotW * 0.46);
  const viewBox = [ZERO, ZERO, FAIR_W, FAIR_H].join(" ");
  const baselineY = FAIR_PAD_T + FAIR_PLOT_H;
  const dashPattern = [FOUR, FOUR].join(" ");

  return (
    <div className="stack">
      <div className="card-head">
        <div>
          <h3>{copy.resultsPage.fairChartTitle}</h3>
          <p className="text-muted">{copy.resultsPage.fairChartSubtitle}</p>
        </div>
        <div className="row" role="group" aria-label={copy.resultsPage.fairMetricAria}>
          {metrics.map((m) => {
            const active = m.id === activeMetric.id;
            return (
              <button
                key={m.id}
                type="button"
                className={active ? "btn btn-primary" : "btn"}
                aria-pressed={active}
                onClick={() => setMetricId(m.id)}
              >
                {m.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="gantt-wrap">
        <svg
          className="gantt-svg"
          viewBox={viewBox}
          role="img"
          aria-label={`${copy.resultsPage.fairChartTitle} — ${activeMetric.label}`}
        >
          <defs>
            <filter id="cosmic-fair-glow" x={PCT_NEG_TWENTY} y={PCT_NEG_TWENTY} width={PCT_HUNDRED_FORTY} height={PCT_HUNDRED_FORTY}>
              <feDropShadow dx={ZERO} dy={ZERO} stdDeviation={FOUR} floodColor="var(--cosmic-cyan)" floodOpacity={0.28} />
            </filter>
          </defs>

          {FAIR_TICKS.map((frac) => {
            const tickVal = Math.round(yMax * frac);
            const y = baselineY - frac * FAIR_PLOT_H;
            return (
              <g key={frac}>
                <line
                  className="gantt-grid-line"
                  x1={FAIR_PAD_L}
                  y1={y}
                  x2={FAIR_W - FAIR_PAD_R}
                  y2={y}
                  strokeDasharray={frac === ZERO ? undefined : dashPattern}
                />
                <text className="gantt-axis-text" x={FAIR_PAD_L - TEN} y={y + FOUR} textAnchor="end">
                  {tickVal}
                </text>
              </g>
            );
          })}

          {bars.map((bar, idx) => {
            const cx = FAIR_PAD_L + slotW * (idx + HALF);
            const bx = cx - barW * HALF;
            const targetH = (bar.value / yMax) * FAIR_PLOT_H;
            const animH = Math.max(TWO, targetH * progress);
            const by = baselineY - animH;
            const isBest = bar.value === minVal;

            return (
              <g key={bar.policy}>
                <title>{`${bar.policy}: ${fmt(bar.value)} ${activeMetric.unit}`}</title>
                <rect
                  className="gantt-lane-bg"
                  x={bx - SIX}
                  y={FAIR_PAD_T}
                  width={barW + TWELVE}
                  height={FAIR_PLOT_H}
                  rx={EIGHT}
                />
                <rect
                  className={bar.classes.fill}
                  x={bx}
                  y={by}
                  width={barW}
                  height={animH}
                  rx={SIX}
                  filter="url(#cosmic-fair-glow)"
                />
                {isBest && (
                  <rect
                    x={bx}
                    y={by}
                    width={barW}
                    height={THREE}
                    rx={TWO}
                    fill="var(--cosmic-text)"
                    opacity={0.85}
                  />
                )}
                <text
                  className="gantt-axis-text"
                  x={cx}
                  y={Math.max(FOURTEEN, by - TEN)}
                  textAnchor="middle"
                  fill="var(--cosmic-text)"
                  fontWeight={SIX * HUNDRED}
                >
                  {fmt(bar.value)} {activeMetric.unit}
                </text>
                <text className="gantt-axis-text" x={cx} y={baselineY + TWENTY_FOUR} textAnchor="middle">
                  {bar.shortName}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="row">
        {bars.map((bar) => (
          <span key={bar.policy} className="source-tag">
            <span className={`policy-dot ${bar.classes.dot}`} aria-hidden="true" />
            <span>{bar.shortName}</span>
            {bar.value === minVal && <strong>· {copy.resultsPage.fairBestLabel}</strong>}
          </span>
        ))}
      </div>
    </div>
  );
}

/* ---------------- 2. Helios E14 Animated Chart ---------------- */
export type HeliosRow = {
  policy: string;
  runtime: string;
  jun: number;
  jul: number;
  aug: number;
  sep: number;
};

export type HeliosE14Data = {
  months: string[];
  rows: HeliosRow[];
};

const HELIOS_W = 880;
const HELIOS_H = 310;
const HELIOS_PAD_L = 56;
const HELIOS_PAD_R = 24;
const HELIOS_PAD_T = 30;
const HELIOS_PAD_B = 46;
const HELIOS_PLOT_W = HELIOS_W - HELIOS_PAD_L - HELIOS_PAD_R;
const HELIOS_PLOT_H = HELIOS_H - HELIOS_PAD_T - HELIOS_PAD_B;
const HELIOS_TICKS = [ZERO, 0.25, HALF, 0.75, ONE];

function resolveHeliosMeta(policy: string) {
  const ordered = [...copy.resultsPage.heliosPolicies].sort((a, b) => b.match.length - a.match.length);
  const found = ordered.find((p) => policy.includes(p.match));
  if (found) return found;
  const vis = policyVisualClasses(policy);
  return { match: policy, short: policy, dot: vis.dot, fill: vis.fill };
}

export function AnimatedHeliosChart({ data }: { data: HeliosE14Data }) {
  const progress = useEntranceProgress(data.months.join("-"), ANIM_MS);
  const monthKeys = ["jun", "jul", "aug", "sep"] as const;

  const allValues = data.rows.flatMap((r) => [r.jun, r.jul, r.aug, r.sep]);
  const maxRaw = Math.max(THOUSAND, ...allValues);
  const yMax = Math.ceil((maxRaw * 1.1) / (TEN * THOUSAND)) * (TEN * THOUSAND);
  const baselineY = HELIOS_PAD_T + HELIOS_PLOT_H;
  const viewBox = [ZERO, ZERO, HELIOS_W, HELIOS_H].join(" ");
  const dashPattern = [FOUR, FOUR].join(" ");

  const groupW = HELIOS_PLOT_W / Math.max(ONE, data.months.length);
  const innerGroupW = groupW * 0.84;
  const barSlot = innerGroupW / Math.max(ONE, data.rows.length);
  const barW = Math.max(TWENTY, barSlot * 0.74);

  return (
    <div className="stack">
      <div className="card-head">
        <div>
          <h3>{copy.resultsPage.heliosChartTitle}</h3>
          <p className="text-muted">{copy.resultsPage.heliosChartSubtitle}</p>
        </div>
      </div>

      <div className="row">
        {data.rows.map((r) => {
          const meta = resolveHeliosMeta(r.policy);
          return (
            <span key={r.policy} className="source-tag">
              <span className={`policy-dot ${meta.dot}`} aria-hidden="true" />
              <span>{meta.short}</span>
            </span>
          );
        })}
      </div>

      <div className="gantt-wrap">
        <svg
          className="gantt-svg"
          viewBox={viewBox}
          role="img"
          aria-label={copy.resultsPage.heliosChartTitle}
        >
          <defs>
            <filter id="cosmic-helios-glow" x={PCT_NEG_TWENTY} y={PCT_NEG_TWENTY} width={PCT_HUNDRED_FORTY} height={PCT_HUNDRED_FORTY}>
              <feDropShadow dx={ZERO} dy={ZERO} stdDeviation={THREE} floodColor="var(--cosmic-violet)" floodOpacity={0.3} />
            </filter>
          </defs>

          {HELIOS_TICKS.map((frac) => {
            const val = yMax * frac;
            const y = baselineY - frac * HELIOS_PLOT_H;
            const label =
              val === ZERO
                ? String(ZERO)
                : `${Math.round(val / THOUSAND)}${copy.resultsPage.heliosThousandSuffix}`;
            return (
              <g key={frac}>
                <line
                  className="gantt-grid-line"
                  x1={HELIOS_PAD_L}
                  y1={y}
                  x2={HELIOS_W - HELIOS_PAD_R}
                  y2={y}
                  strokeDasharray={frac === ZERO ? undefined : dashPattern}
                />
                <text className="gantt-axis-text" x={HELIOS_PAD_L - TEN} y={y + FOUR} textAnchor="end">
                  {label}
                </text>
              </g>
            );
          })}

          {data.months.map((month, mIdx) => {
            const key = monthKeys[mIdx] ?? "jun";
            const groupStartX = HELIOS_PAD_L + mIdx * groupW + (groupW - innerGroupW) * HALF;
            const groupCenterX = HELIOS_PAD_L + (mIdx + HALF) * groupW;
            const stagger = Math.max(
              ZERO,
              Math.min(ONE, progress * 1.3 - mIdx * 0.1),
            );

            return (
              <g key={month}>
                <rect
                  className="gantt-lane-bg"
                  x={groupStartX - SIX}
                  y={HELIOS_PAD_T}
                  width={innerGroupW + TWELVE}
                  height={HELIOS_PLOT_H}
                  rx={EIGHT}
                />
                {data.rows.map((row, pIdx) => {
                  const meta = resolveHeliosMeta(row.policy);
                  const val = row[key];
                  const targetH = (val / yMax) * HELIOS_PLOT_H;
                  const animH = Math.max(TWO, targetH * stagger);
                  const bx = groupStartX + pIdx * barSlot + (barSlot - barW) * HALF;
                  const by = baselineY - animH;
                  const kLabel = `${(val / THOUSAND).toFixed(ONE)}${copy.resultsPage.heliosThousandSuffix}`;

                  return (
                    <g key={row.policy}>
                      <title>{`${meta.short} · ${month}: ${kLabel} ${copy.resultsPage.fairUnitSeconds}`}</title>
                      <rect
                        className={meta.fill}
                        x={bx}
                        y={by}
                        width={barW}
                        height={animH}
                        rx={FOUR}
                        filter="url(#cosmic-helios-glow)"
                      />
                      <text
                        className="gantt-axis-text"
                        x={bx + barW * HALF}
                        y={Math.max(TWELVE, by - SIX)}
                        textAnchor="middle"
                        fontSize={TEN}
                      >
                        {kLabel}
                      </text>
                    </g>
                  );
                })}
                <text
                  className="gantt-axis-text"
                  x={groupCenterX}
                  y={baselineY + TWENTY_FOUR}
                  textAnchor="middle"
                  fill="var(--cosmic-text)"
                >
                  {month}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

/* ---------------- 3. Overview Live Cluster Preview & Telemetry ---------------- */
const SOLAR_W = 460;
const SOLAR_H = 290;
const SOLAR_CX = 230;
const SOLAR_CY = 145;
const SOLAR_TILT_DEG = -11;
const SOLAR_TILT_RAD = (SOLAR_TILT_DEG * Math.PI) / HUNDRED_EIGHTY;
const SOLAR_COS_T = Math.cos(SOLAR_TILT_RAD);
const SOLAR_SIN_T = Math.sin(SOLAR_TILT_RAD);
const ELLIPSE_SQUASH = 0.52;
const SUN_R = 38;
const SUN_RING_R = 46;
const SUN_CORONA_R = 60;
const SOLAR_NODE_R = 14;
const ORBIT_RADII = [80, 110, 140, 170];
const ORBIT_SPEEDS = [0.46, 0.34, 0.25, 0.18];
const ORBIT_PHASES = [0.55, 2.25, 3.85, 5.25];
const WAKE_SPAN_RAD = 0.62;
const BOW_MIN = 26;
const BOW_RATIO = 0.36;
const MOON_SPEED = 1.45;
const MOON_R = 2.6;
const COUNT_ANIM_MS = 920;
const PREVIEW_STEP_MS = 1400;
const PREVIEW_POLICY_IDS = ["fifo", "pbf", "befifo"];

const STAR_SEEDS = [
  { x: 34, y: 36, r: 1.1, op: 0.48 },
  { x: 96, y: 24, r: 0.85, op: 0.32 },
  { x: 392, y: 30, r: 1.2, op: 0.52 },
  { x: 428, y: 78, r: 0.9, op: 0.36 },
  { x: 44, y: 244, r: 1.0, op: 0.4 },
  { x: 118, y: 268, r: 1.15, op: 0.45 },
  { x: 356, y: 262, r: 0.95, op: 0.38 },
  { x: 422, y: 226, r: 1.25, op: 0.5 },
  { x: 26, y: 146, r: 0.9, op: 0.34 },
  { x: 438, y: 148, r: 1.0, op: 0.42 },
];

function useOrbitalElapsed(active: boolean): number {
  const [elapsed, setElapsed] = useState<number>(ZERO);
  const accRef = useRef<number>(ZERO);

  useEffect(() => {
    if (!active || prefersReducedMotion()) return;
    let rafId = ZERO;
    let last: number | null = null;
    const tick = (now: number) => {
      if (last !== null) {
        accRef.current += Math.min(0.1, (now - last) / THOUSAND);
        setElapsed(accRef.current);
      }
      last = now;
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [active]);

  return elapsed;
}

function projectOrbitPoint(rx: number, ry: number, theta: number) {
  const lx = rx * Math.cos(theta);
  const ly = ry * Math.sin(theta);
  const x = SOLAR_CX + lx * SOLAR_COS_T - ly * SOLAR_SIN_T;
  const y = SOLAR_CY + lx * SOLAR_SIN_T + ly * SOLAR_COS_T;
  return { x, y, depth: Math.sin(theta) };
}

function buildCurvedGangArc(
  ax: number,
  ay: number,
  bx: number,
  by: number,
): string {
  const mx = (ax + bx) * HALF;
  const my = (ay + by) * HALF;
  const chord = Math.hypot(bx - ax, by - ay) || ONE;
  const rx = mx - SOLAR_CX;
  const ry = my - SOLAR_CY;
  const rLen = Math.hypot(rx, ry);
  const dirX = rLen > TEN ? rx / rLen : -(by - ay) / chord;
  const dirY = rLen > TEN ? ry / rLen : (bx - ax) / chord;
  const bow = Math.max(BOW_MIN, chord * BOW_RATIO);
  const cx = mx + dirX * bow;
  const cy = my + dirY * bow;
  return [
    "M",
    ax.toFixed(ONE),
    ay.toFixed(ONE),
    "Q",
    cx.toFixed(ONE),
    cy.toFixed(ONE),
    bx.toFixed(ONE),
    by.toFixed(ONE),
  ].join(" ");
}

export function useAnimatedCount(target: number, durationMs = COUNT_ANIM_MS): number {
  const [value, setValue] = useState<number>(() => (prefersReducedMotion() ? target : ZERO));

  useEffect(() => {
    if (prefersReducedMotion()) {
      setValue(target);
      return;
    }
    setValue(ZERO);
    let rafId = ZERO;
    let t0: number | null = null;
    const step = (now: number) => {
      if (t0 === null) t0 = now;
      const elapsed = Math.min(ONE, (now - t0) / durationMs);
      const eased = ONE - Math.pow(ONE - elapsed, THREE);
      setValue(elapsed >= ONE ? target : Math.round(target * eased));
      if (elapsed < ONE) {
        rafId = window.requestAnimationFrame(step);
      }
    };
    rafId = window.requestAnimationFrame(step);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
    };
  }, [target, durationMs]);

  return value;
}

function TelemetryKpiGrid({ home }: { home: Home }) {
  const fairCard = home.cards.find((c) => c.key === "fair");
  const heliosCard = home.cards.find((c) => c.key === "helios");

  const labCount = useAnimatedCount(copy.overview.telemetry.labTarget);
  const heliosCount = useAnimatedCount(copy.overview.telemetry.heliosTarget);
  const policiesCount = useAnimatedCount(copy.overview.telemetry.policiesTarget);
  const jobsCount = useAnimatedCount(copy.overview.telemetry.jobsTarget);

  return (
    <div className="grid-two">
      <div className="kpi-tile module-card">
        <span className="kpi-value">
          {labCount}
          {copy.overview.telemetry.labSuffix}
        </span>
        <span className="kpi-label">
          <Activity aria-hidden="true" className="label-icon" />{" "}
          {fairCard?.title ?? copy.overview.telemetry.labLabel}
        </span>
      </div>
      <div className="kpi-tile module-card">
        <span className="kpi-value">
          {heliosCount}
          {copy.overview.telemetry.heliosSuffix}
        </span>
        <span className="kpi-label">
          {heliosCard?.title ?? copy.overview.telemetry.heliosLabel}
        </span>
      </div>
      <div className="kpi-tile module-card">
        <span className="kpi-value">
          {policiesCount}
          {copy.overview.telemetry.policiesSuffix}
        </span>
        <span className="kpi-label">{copy.overview.telemetry.policiesLabel}</span>
      </div>
      <div className="kpi-tile module-card">
        <span className="kpi-value">{jobsCount.toLocaleString("en-US")}</span>
        <span className="kpi-label">{copy.overview.telemetry.jobsLabel}</span>
      </div>
    </div>
  );
}

type PreviewGpuSlot = {
  gpu: string;
  job: string;
  busy: boolean;
};

type PreviewQueueItem = {
  id: string;
  ngpu: string;
};

function parsePreviewFrame(tab: SchedulerTab, stepIdx: number): {
  gpus: PreviewGpuSlot[];
  queue: PreviewQueueItem[];
  clock: string;
  captions: string[];
  totalSteps: number;
  safeStep: number;
} {
  const frames = tab.animation.figure.frames ?? [];
  const totalSteps = Math.max(ONE, tab.animation.times.length);
  const safeStep = Math.min(Math.max(ZERO, stepIdx), totalSteps - ONE);
  const frame = frames[safeStep];

  const gpuCells = frame?.data?.[ONE]?.cells?.values;
  const gpuNames = (gpuCells?.[ZERO] ?? []) as (string | number)[];
  const gpuJobs = (gpuCells?.[ONE] ?? []) as (string | number)[];
  const idleWord = copy.overview.telemetry.idleLabel;
  const gpus: PreviewGpuSlot[] = gpuNames.map((g, i) => {
    const jobStr = String(gpuJobs[i] ?? idleWord);
    return {
      gpu: String(g),
      job: jobStr,
      busy: jobStr !== idleWord && jobStr !== "",
    };
  });

  const queueCells = frame?.data?.[ZERO]?.cells?.values;
  const qIds = (queueCells?.[ZERO] ?? []) as (string | number)[];
  const qNgpus = (queueCells?.[ONE] ?? []) as (string | number)[];
  const queue: PreviewQueueItem[] = qIds.map((id, i) => ({
    id: String(id),
    ngpu: String(qNgpus[i] ?? ""),
  }));

  const clock = tab.animation.heads[safeStep] ?? "";
  const captions = tab.animation.captions[safeStep] ?? [];

  return { gpus, queue, clock, captions, totalSteps, safeStep };
}

interface OrbitalSlotVisual {
  id: string;
  label: string;
  centerText: string;
  busy: boolean;
  fillClass?: string;
  jobKey?: string;
}

function SolarOrbitalStage({
  slots,
  coreSubtitle,
  progress,
  animateOrbit,
  ariaLabel,
}: {
  slots: OrbitalSlotVisual[];
  coreSubtitle: string;
  progress: number;
  animateOrbit: boolean;
  ariaLabel: string;
}) {
  const elapsed = useOrbitalElapsed(animateOrbit);
  const viewBox = [ZERO, ZERO, SOLAR_W, SOLAR_H].join(" ");
  const dashCoord = [FOUR, SIX].join(" ");
  const dashSunRing = [TWO, FIVE].join(" ");
  const dashIdle = [THREE, THREE].join(" ");
  const ringScale = 0.78 + 0.22 * progress;
  const tiltTransform = ["rotate(", SOLAR_TILT_DEG, SOLAR_CX, SOLAR_CY, ")"].join(" ");
  const pillHalfW = TWENTY_FOUR;
  const pillH = FOURTEEN;
  const pillRx = FOUR;
  const specPct = TEN * THREE + FOUR + PCT;
  const twentyEightPct = TWENTY + EIGHT + PCT;
  const seventyPct = FIFTY + TWENTY + PCT;

  const planets = slots
    .map((slot, idx) => {
      const tier = Math.floor(idx / ORBIT_RADII.length);
      const rx = (ORBIT_RADII[idx % ORBIT_RADII.length] + tier * TWENTY_FOUR) * ringScale;
      const ry = rx * ELLIPSE_SQUASH;
      const speed = ORBIT_SPEEDS[idx % ORBIT_SPEEDS.length];
      const phase = ORBIT_PHASES[idx % ORBIT_PHASES.length];
      const theta = phase + elapsed * speed;
      const pos = projectOrbitPoint(rx, ry, theta);
      const tail = projectOrbitPoint(rx, ry, theta - WAKE_SPAN_RAD);
      const frontNorm = (pos.depth + ONE) * HALF;
      const nodeR = SOLAR_NODE_R * (0.88 + 0.18 * frontNorm);
      const depthOpacity = 0.7 + 0.3 * frontNorm;
      const moonAngle = theta * THREE + elapsed * MOON_SPEED;
      const moonR = nodeR + EIGHT;
      const wakePath = [
        "M",
        tail.x.toFixed(ONE),
        tail.y.toFixed(ONE),
        "A",
        rx.toFixed(ONE),
        ry.toFixed(ONE),
        SOLAR_TILT_DEG,
        ZERO,
        ONE,
        pos.x.toFixed(ONE),
        pos.y.toFixed(ONE),
      ].join(" ");

      return {
        ...slot,
        idx,
        rx,
        ry,
        nx: pos.x,
        ny: pos.y,
        depth: pos.depth,
        nodeR,
        depthOpacity,
        wakePath,
        moonX: pos.x + Math.cos(moonAngle) * moonR,
        moonY: pos.y + Math.sin(moonAngle) * moonR * 0.72,
      };
    });

  const gangArcs: { key: string; d: string }[] = [];
  const groupedJobs = new Map<string, typeof planets>();
  for (const planet of planets) {
    if (!planet.busy || !planet.jobKey) continue;
    const list = groupedJobs.get(planet.jobKey);
    if (list) list.push(planet);
    else groupedJobs.set(planet.jobKey, [planet]);
  }
  for (const [jobKey, group] of groupedJobs.entries()) {
    for (let i = ZERO; i < group.length - ONE; i++) {
      const a = group[i];
      const b = group[i + ONE];
      gangArcs.push({
        key: [jobKey, a.id, b.id].join("-"),
        d: buildCurvedGangArc(a.nx, a.ny, b.nx, b.ny),
      });
    }
  }

  const backPlanets = planets
    .filter((p) => p.depth < ZERO)
    .sort((a, b) => a.depth - b.depth);
  const frontPlanets = planets
    .filter((p) => p.depth >= ZERO)
    .sort((a, b) => a.depth - b.depth);

  const renderPlanet = (node: (typeof planets)[number]) => (
    <g key={node.id} opacity={node.depthOpacity * progress}>
      {node.busy && (
        <circle
          className="solar-planet-halo"
          cx={node.nx}
          cy={node.ny}
          r={node.nodeR + FIVE}
        />
      )}
      <circle
        className={node.busy ? node.fillClass : undefined}
        cx={node.nx}
        cy={node.ny}
        r={node.nodeR}
        fill={node.busy ? undefined : "var(--cosmic-panel-solid)"}
        stroke={node.busy ? "var(--cosmic-text)" : "var(--cosmic-border-strong)"}
        strokeOpacity={node.busy ? 0.88 : 0.7}
        strokeWidth={node.busy ? 1.5 : ONE}
        strokeDasharray={node.busy ? undefined : dashIdle}
        filter={node.busy ? "url(#orbital-node-glow)" : undefined}
      />
      {node.busy && (
        <>
          <circle
            cx={node.nx}
            cy={node.ny}
            r={node.nodeR}
            fill="url(#solar-planet-sheen)"
          />
          <circle
            cx={node.moonX}
            cy={node.moonY}
            r={MOON_R}
            fill="var(--cosmic-cyan)"
          />
        </>
      )}
      <text
        className={node.busy ? "gantt-bar-text" : "gantt-axis-text"}
        x={node.nx}
        y={node.ny + FOUR}
        textAnchor="middle"
      >
        {node.centerText}
      </text>
      <rect
        x={node.nx - pillHalfW}
        y={node.ny + node.nodeR + FOUR}
        width={pillHalfW * TWO}
        height={pillH}
        rx={pillRx}
        fill="var(--cosmic-bg)"
        fillOpacity={0.84}
        stroke="var(--cosmic-border)"
        strokeWidth={0.75}
      />
      <text
        className="gantt-axis-text"
        x={node.nx}
        y={node.ny + node.nodeR + FOURTEEN}
        textAnchor="middle"
        fontSize={TEN}
        fill={node.busy ? "var(--cosmic-text)" : undefined}
      >
        {node.label}
      </text>
    </g>
  );

  const outerRx = (ORBIT_RADII[ORBIT_RADII.length - ONE] + TEN) * ringScale;
  const sunR = SUN_R * ringScale;

  return (
    <div className="gantt-wrap solar-orbit-stage">
      <svg viewBox={viewBox} role="img" aria-label={ariaLabel}>
        <defs>
          <radialGradient id="orbital-core-grad" cx={PCT_FIFTY} cy={PCT_FIFTY} r={PCT_FIFTY}>
            <stop offset={PCT_ZERO} stopColor="var(--cosmic-cyan)" stopOpacity={0.42} />
            <stop offset={PCT_SIXTY_FIVE} stopColor="var(--cosmic-violet)" stopOpacity={0.18} />
            <stop offset={PCT_HUNDRED} stopColor="var(--cosmic-bg)" stopOpacity={ZERO} />
          </radialGradient>
          <radialGradient id="solar-sun-grad" cx={PCT_FIFTY} cy={PCT_FIFTY} r={PCT_FIFTY}>
            <stop offset={PCT_ZERO} stopColor="var(--cosmic-violet)" stopOpacity={0.55} />
            <stop offset={PCT_SIXTY_FIVE} stopColor="var(--cosmic-blue)" stopOpacity={0.28} />
            <stop offset={PCT_HUNDRED} stopColor="var(--cosmic-panel-solid)" stopOpacity={0.96} />
          </radialGradient>
          <radialGradient id="solar-planet-sheen" cx={specPct} cy={twentyEightPct} r={seventyPct}>
            <stop offset={PCT_ZERO} stopColor="var(--cosmic-text)" stopOpacity={0.46} />
            <stop offset={PCT_SIXTY_FIVE} stopColor="var(--cosmic-text)" stopOpacity={0.05} />
            <stop offset={PCT_HUNDRED} stopColor="var(--cosmic-bg)" stopOpacity={0.28} />
          </radialGradient>
          <filter id="orbital-node-glow" x={PCT_NEG_FORTY} y={PCT_NEG_FORTY} width={PCT_HUNDRED_EIGHTY} height={PCT_HUNDRED_EIGHTY}>
            <feDropShadow dx={ZERO} dy={ZERO} stdDeviation={FOUR} floodColor="var(--cosmic-cyan)" floodOpacity={0.62} />
          </filter>
        </defs>

        {STAR_SEEDS.map((s, idx) => (
          <circle
            key={idx}
            cx={s.x}
            cy={s.y}
            r={s.r}
            fill="var(--cosmic-text)"
            opacity={s.op}
          />
        ))}

        <circle cx={SOLAR_CX} cy={SOLAR_CY} r={SUN_CORONA_R * TWO * ringScale} fill="url(#orbital-core-grad)" />

        <ellipse
          className="solar-coord-ring"
          cx={SOLAR_CX}
          cy={SOLAR_CY}
          rx={outerRx}
          ry={outerRx * ELLIPSE_SQUASH}
          strokeDasharray={dashCoord}
          transform={tiltTransform}
        />

        {planets.map((p) => (
          <g key={`track-${p.id}`}>
            <ellipse
              className={p.idx === ZERO ? "solar-orbit-track solar-orbit-track-inner" : "solar-orbit-track"}
              cx={SOLAR_CX}
              cy={SOLAR_CY}
              rx={p.rx}
              ry={p.ry}
              transform={tiltTransform}
            />
            {p.busy && (
              <path
                className="solar-wake-arc"
                d={p.wakePath}
                stroke="var(--cosmic-cyan)"
                strokeOpacity={0.34}
              />
            )}
          </g>
        ))}

        {backPlanets.map(renderPlanet)}

        {gangArcs.map((arc) => (
          <g key={arc.key}>
            <path className="solar-arc-glow" d={arc.d} />
            <path className="solar-arc-flow" d={arc.d} />
          </g>
        ))}

        <circle
          className="solar-corona-ring"
          cx={SOLAR_CX}
          cy={SOLAR_CY}
          r={SUN_CORONA_R * ringScale}
        />
        <circle
          cx={SOLAR_CX}
          cy={SOLAR_CY}
          r={SUN_RING_R * ringScale}
          fill="none"
          stroke="var(--cosmic-cyan)"
          strokeOpacity={0.42}
          strokeWidth={ONE}
          strokeDasharray={dashSunRing}
        />
        <circle
          className="solar-sun-core"
          cx={SOLAR_CX}
          cy={SOLAR_CY}
          r={sunR}
        />
        <circle
          cx={SOLAR_CX}
          cy={SOLAR_CY}
          r={sunR - ONE}
          fill="url(#solar-sun-grad)"
        />
        <text
          className="gantt-axis-text"
          x={SOLAR_CX}
          y={SOLAR_CY - FOUR}
          textAnchor="middle"
          fill="var(--cosmic-text)"
          fontWeight={SIX * HUNDRED}
        >
          {copy.overview.telemetry.coreTitle}
        </text>
        <text
          className="gantt-axis-text"
          x={SOLAR_CX}
          y={SOLAR_CY + TWELVE}
          textAnchor="middle"
          fontSize={TEN}
          fill="var(--cosmic-cyan)"
        >
          {coreSubtitle}
        </text>

        {frontPlanets.map(renderPlanet)}
      </svg>
    </div>
  );
}

export function LiveHeroClusterPreview({
  home,
  schedulers,
}: {
  home: Home;
  schedulers: SchedulersResponse;
}) {
  const previewTabs = useMemo(() => {
    const selected = PREVIEW_POLICY_IDS.map((id) => schedulers.tabs.find((t) => t.id === id)).filter(
      (t): t is SchedulerTab => Boolean(t),
    );
    return selected.length > ZERO ? selected : schedulers.tabs.slice(ZERO, THREE);
  }, [schedulers.tabs]);

  const [policyId, setPolicyId] = useState<string>(() => {
    const pbf = previewTabs.find((t) => t.id === "pbf");
    return pbf?.id ?? previewTabs[ZERO]?.id ?? "fifo";
  });
  const [step, setStep] = useState<number>(ZERO);
  const [playing, setPlaying] = useState<boolean>(() => !prefersReducedMotion());

  const activeTab = useMemo(
    () => previewTabs.find((t) => t.id === policyId) ?? previewTabs[ZERO],
    [previewTabs, policyId],
  );

  const progress = useEntranceProgress(activeTab?.id ?? home.title, ORBIT_ANIM_MS);
  const parsed = useMemo(
    () => (activeTab ? parsePreviewFrame(activeTab, step) : null),
    [activeTab, step],
  );

  const totalSteps = parsed?.totalSteps ?? ONE;

  useEffect(() => {
    if (!playing || prefersReducedMotion() || totalSteps <= ONE) return;
    const id = window.setInterval(() => {
      setStep((s) => (s + ONE >= totalSteps ? ZERO : s + ONE));
    }, PREVIEW_STEP_MS);
    return () => window.clearInterval(id);
  }, [playing, totalSteps]);

  if (!activeTab || !parsed) {
    return <FallbackOrbitalTelemetry home={home} />;
  }

  const vis = policyVisualClasses(activeTab.id);
  const activeCount = parsed.gpus.filter((g) => g.busy).length;
  const visibleCaptions = parsed.captions.slice(-THREE);
  const coreSubtitle = `${activeCount}/${parsed.gpus.length} ${copy.overview.telemetry.activeSuffix}`;
  const orbitalSlots: OrbitalSlotVisual[] = parsed.gpus.map((slot) => ({
    id: slot.gpu,
    label: slot.gpu,
    centerText: slot.busy ? slot.job : "·",
    busy: slot.busy,
    fillClass: vis.fill,
    jobKey: slot.busy ? slot.job : undefined,
  }));

  return (
    <aside className="card card-highlight handoff-reveal" aria-label={copy.overview.telemetry.previewTitle}>
      <div className="card-head">
        <span className="hero-eyebrow">
          <Orbit aria-hidden="true" className="btn-icon" />
          {copy.overview.telemetry.eyebrow}
        </span>
        <span className="source-tag">
          <Cpu aria-hidden="true" className="label-icon" />
          {copy.overview.telemetry.liveBadge}
        </span>
      </div>

      <div className="row" role="group" aria-label={copy.overview.telemetry.policyGroupAria}>
        {previewTabs.map((t) => {
          const active = t.id === activeTab.id;
          const dotCls = policyVisualClasses(t.id).dot;
          return (
            <button
              key={t.id}
              type="button"
              className={active ? "btn btn-primary" : "btn"}
              aria-pressed={active}
              onClick={() => {
                setPolicyId(t.id);
                setStep(ZERO);
              }}
            >
              <span className={`policy-dot ${dotCls}`} aria-hidden="true" />
              <span>{t.name}</span>
            </button>
          );
        })}
      </div>

      <div className="card-head">
        <div className="row">
          <button
            type="button"
            className="btn"
            aria-label={playing ? copy.overview.telemetry.pauseLabel : copy.overview.telemetry.playLabel}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? <Pause aria-hidden="true" className="btn-icon" /> : <Play aria-hidden="true" className="btn-icon" />}
            <span>{playing ? copy.overview.telemetry.pauseLabel : copy.overview.telemetry.playLabel}</span>
          </button>
          <button
            type="button"
            className="btn"
            aria-label={copy.overview.telemetry.prevLabel}
            onClick={() => {
              setPlaying(false);
              setStep((s) => (s - ONE < ZERO ? totalSteps - ONE : s - ONE));
            }}
          >
            <SkipBack aria-hidden="true" className="btn-icon" />
          </button>
          <button
            type="button"
            className="btn"
            aria-label={copy.overview.telemetry.nextLabel}
            onClick={() => {
              setPlaying(false);
              setStep((s) => (s + ONE >= totalSteps ? ZERO : s + ONE));
            }}
          >
            <SkipForward aria-hidden="true" className="btn-icon" />
          </button>
        </div>
        <span className="clock" data-testid="overview-sim-clock">
          {parsed.clock}
        </span>
      </div>

      <SolarOrbitalStage
        slots={orbitalSlots}
        coreSubtitle={coreSubtitle}
        progress={progress}
        animateOrbit={playing}
        ariaLabel={copy.overview.telemetry.ringLabel}
      />

      <div className="gpus">
        {parsed.gpus.map((slot) => (
          <div key={slot.gpu} className={slot.busy ? "gpu gpu-busy" : "gpu"}>
            <span className="gpu-id">{slot.gpu}</span>
            <span className={slot.busy ? "gpu-job" : "empty"}>{slot.job}</span>
          </div>
        ))}
      </div>

      <div className="row">
        <span className="text-muted">{copy.overview.telemetry.queueLabel}:</span>
        {parsed.queue.length === ZERO ? (
          <span className="empty">{copy.overview.telemetry.queueEmpty}</span>
        ) : (
          parsed.queue.map((q) => (
            <span key={q.id} className="source-tag">
              <strong className="code">{q.id}</strong>
              <span>
                {q.ngpu} {copy.overview.telemetry.gpuSuffix}
              </span>
            </span>
          ))
        )}
      </div>

      <div className="caption-box" aria-live="polite">
        {visibleCaptions.length === ZERO ? (
          <span className="empty">{parsed.clock}</span>
        ) : (
          visibleCaptions.map((line, i) => <span key={i}>{line}</span>)
        )}
      </div>

      <TelemetryKpiGrid home={home} />
    </aside>
  );
}

function FallbackOrbitalTelemetry({ home }: { home: Home }) {
  const progress = useEntranceProgress(home.title, ORBIT_ANIM_MS);
  const fallbackSlots: OrbitalSlotVisual[] = [
    { id: "pbf", label: "PBF", centerText: "P", busy: true, fillClass: "gantt-fill-pbf", jobKey: "pbf" },
    { id: "befifo", label: "BE-FIFO", centerText: "B", busy: true, fillClass: "gantt-fill-befifo", jobKey: "befifo" },
    { id: "qssf", label: "QSSF", centerText: "Q", busy: true, fillClass: "gantt-fill-qssf", jobKey: "qssf" },
    { id: "fifo", label: "FIFO", centerText: "F", busy: false, fillClass: "gantt-fill-fifo" },
  ];

  return (
    <aside className="card card-highlight handoff-reveal" aria-label={copy.overview.telemetry.ringLabel}>
      <div className="card-head">
        <span className="hero-eyebrow">
          <Orbit aria-hidden="true" className="btn-icon" />
          {copy.overview.telemetry.eyebrow}
        </span>
        <span className="source-tag">
          <Cpu aria-hidden="true" className="label-icon" />
          {copy.overview.telemetry.badge}
        </span>
      </div>

      <SolarOrbitalStage
        slots={fallbackSlots}
        coreSubtitle={copy.overview.telemetry.coreSubtitle}
        progress={progress}
        animateOrbit={true}
        ariaLabel={copy.overview.telemetry.ringLabel}
      />

      <TelemetryKpiGrid home={home} />
    </aside>
  );
}

export function OrbitalTelemetryCard({
  home,
  schedulers,
}: {
  home: Home;
  schedulers?: SchedulersResponse | null;
}) {
  if (schedulers && schedulers.tabs.length > ZERO) {
    return <LiveHeroClusterPreview home={home} schedulers={schedulers} />;
  }
  return <FallbackOrbitalTelemetry home={home} />;
}
