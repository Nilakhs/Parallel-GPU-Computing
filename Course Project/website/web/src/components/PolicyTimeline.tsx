import { useEffect, useMemo, useState } from "react";
import { Pause, Play, RotateCcw, SkipBack, SkipForward } from "lucide-react";
import copy from "../data/copy.json";
import { fmt } from "../format";
import type { AnimationData, JobRec, PlotlyTrace } from "../types";

const SVG_W = 760;
const PAD_L = 74;
const PAD_R = 24;
const PAD_T = 20;
const CHART_W = SVG_W - PAD_L - PAD_R;
const LANE_H = 34;
const LANE_GAP = 8;
const FRAME_MS = 850;
const ZERO = 0;
const ONE = 1;

type ParsedQueueRow = {
  id: string;
  ngpu: string;
  sortVal: string;
};

type ParsedGpuRow = {
  gpu: string;
  job: string;
};

type ParsedBar = {
  id: string;
  gpuIndex: number;
  start: number;
  width: number;
  changed: boolean;
  hover: string;
};

function policyFillClass(policyId: string): string {
  const clean = policyId.replace("_", "-");
  return `gantt-fill-${clean}`;
}

function parseGanttTrace(trace: PlotlyTrace | undefined, nGpusHint: number): {
  bars: ParsedBar[];
  nGpus: number;
  maxEnd: number;
} {
  if (!trace) return { bars: [], nGpus: nGpusHint, maxEnd: 1 };
  const bases = trace.base ?? [];
  const xs = (trace.x as number[] | undefined) ?? [];
  const ys = (trace.y as string[] | undefined) ?? [];
  const texts = trace.text ?? [];
  const hovers = trace.hovertext ?? [];
  const widths = trace.marker?.line?.width ?? [];

  let maxGpu = nGpusHint - 1;
  let maxEnd = 1;
  const bars: ParsedBar[] = [];

  for (let i = 0; i < bases.length; i++) {
    const yLabel = String(ys[i] ?? "");
    const gpuNum = Number(yLabel.replace(/\D/g, ""));
    const gpuIndex = Number.isFinite(gpuNum) ? gpuNum : 0;
    if (gpuIndex > maxGpu) maxGpu = gpuIndex;
    const start = Number(bases[i] ?? 0);
    const width = Number(xs[i] ?? 0);
    if (start + width > maxEnd) maxEnd = start + width;
    const hover = String(hovers[i] ?? "");
    const idFromHover = hover.split(":")[0] || String(texts[i] ?? "");
    bars.push({
      id: String(texts[i] || idFromHover),
      gpuIndex,
      start,
      width,
      changed: Number(widths[i] ?? 1) > 1,
      hover,
    });
  }
  return { bars, nGpus: Math.max(1, maxGpu + 1), maxEnd };
}

function parseQueueTrace(trace: PlotlyTrace | undefined): {
  sortCol: string;
  rows: ParsedQueueRow[];
} {
  const vals = trace?.cells?.values;
  if (!vals || vals.length < 3) return { sortCol: copy.policiesPage.keyArrival, rows: [] };
  const ids = vals[0] ?? [];
  const ngpus = vals[1] ?? [];
  const sorts = vals[2] ?? [];
  const rows: ParsedQueueRow[] = ids.map((id, i) => ({
    id: String(id),
    ngpu: String(ngpus[i] ?? ""),
    sortVal: String(sorts[i] ?? ""),
  }));
  return { sortCol: copy.policiesPage.keyArrival, rows };
}

function parseGpuTrace(trace: PlotlyTrace | undefined): ParsedGpuRow[] {
  const vals = trace?.cells?.values;
  if (!vals || vals.length < 2) return [];
  const gpus = vals[0] ?? [];
  const jobs = vals[1] ?? [];
  return gpus.map((g, i) => ({ gpu: String(g), job: String(jobs[i] ?? copy.policiesPage.idle) }));
}

function SvgGantt({
  bars,
  nGpus,
  maxEnd,
  currentTime,
  policyId,
  title,
  onScrubTime,
}: {
  bars: ParsedBar[];
  nGpus: number;
  maxEnd: number;
  currentTime: number;
  policyId: string;
  title: string;
  onScrubTime?: (t: number) => void;
}) {
  const safeMax = Math.max(1, maxEnd, currentTime);
  const bodyH = nGpus * (LANE_H + LANE_GAP);
  const svgH = PAD_T + bodyH + 34;
  const viewBox = [ZERO, ZERO, SVG_W, svgH].join(" ");
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Number((safeMax * f).toFixed(1)));
  const xPos = (t: number) => PAD_L + (t / safeMax) * CHART_W;
  const nowX = xPos(Math.min(safeMax, Math.max(0, currentTime)));

  const handleSvgClick = (e: React.MouseEvent<SVGSVGElement>) => {
    if (!onScrubTime) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= ZERO) return;
    const svgX = ((e.clientX - rect.left) / rect.width) * SVG_W;
    const frac = Math.min(ONE, Math.max(ZERO, (svgX - PAD_L) / CHART_W));
    const clampedT = frac * safeMax;
    onScrubTime(Number(clampedT.toFixed(ONE)));
  };

  return (
    <div className="gantt-wrap">
      <svg
        className={onScrubTime ? "gantt-svg gantt-svg-scrubbable" : "gantt-svg"}
        viewBox={viewBox}
        role="img"
        aria-label={title}
        onClick={handleSvgClick}
      >
        {ticks.map((tk) => {
          const x = xPos(tk);
          return (
            <g key={tk}>
              <line className="gantt-grid-line" x1={x} y1={PAD_T - 4} x2={x} y2={PAD_T + bodyH} />
              <text className="gantt-axis-text" x={x} y={PAD_T + bodyH + 20} textAnchor="middle">
                {fmt(tk)}
              </text>
            </g>
          );
        })}

        {Array.from({ length: nGpus }, (_, g) => {
          const y = PAD_T + g * (LANE_H + LANE_GAP);
          return (
            <g key={g}>
              <rect className="gantt-lane-bg" x={PAD_L} y={y} width={CHART_W} height={LANE_H} rx={6} />
              <text className="gantt-axis-text" x={PAD_L - 10} y={y + LANE_H / 2 + 4} textAnchor="end">
                {copy.policiesPage.gpuPrefix} {g}
              </text>
            </g>
          );
        })}

        {bars.map((b, i) => {
          if (b.width <= 0) return null;
          const y = PAD_T + b.gpuIndex * (LANE_H + LANE_GAP) + 4;
          const x = xPos(b.start);
          const w = Math.max(3, (b.width / safeMax) * CHART_W);
          return (
            <g key={`${b.id}-${b.gpuIndex}-${i}`}>
              <title>{b.hover}</title>
              <rect
                x={x}
                y={y}
                width={w}
                height={LANE_H - 8}
                rx={5}
                className={`${policyFillClass(policyId)} gantt-bar-pop ${b.changed ? "gantt-bar-changed" : "gantt-bar-idle"}`}
              />
              {w > 22 && (
                <text className="gantt-bar-text" x={x + w / 2} y={y + (LANE_H - 8) / 2 + 4} textAnchor="middle">
                  {b.id}
                </text>
              )}
            </g>
          );
        })}

        <line className="gantt-now-glow" x1={nowX} y1={PAD_T - 6} x2={nowX} y2={PAD_T + bodyH + 2} />
        <line className="gantt-now-line" x1={nowX} y1={PAD_T - 6} x2={nowX} y2={PAD_T + bodyH + 2} />
      </svg>
    </div>
  );
}

/** Single-policy interactive step-by-step animation stage backed strictly by API frames. */
export function PolicyStepPlayer({
  animation,
  policyId,
  policyName,
  nGpus = 4,
}: {
  animation: AnimationData;
  policyId: string;
  policyName: string;
  nGpus?: number;
}) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const frames = animation.figure.frames ?? [];
  const totalSteps = Math.max(1, animation.times.length);
  const safeStep = Math.min(step, totalSteps - 1);

  useEffect(() => {
    setStep(0);
    setPlaying(false);
  }, [animation]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => Math.min(totalSteps - 1, s + 1));
    }, FRAME_MS);
    return () => window.clearInterval(id);
  }, [playing, totalSteps]);

  useEffect(() => {
    if (playing && safeStep >= totalSteps - 1) setPlaying(false);
  }, [playing, safeStep, totalSteps]);

  const currentFrame = frames[safeStep];
  const queue = useMemo(() => parseQueueTrace(currentFrame?.data?.[0]), [currentFrame]);
  const gpuRows = useMemo(() => parseGpuTrace(currentFrame?.data?.[1]), [currentFrame]);
  const finalGantt = useMemo(
    () => parseGanttTrace(frames[frames.length - 1]?.data?.[2], nGpus),
    [frames, nGpus],
  );
  const stepGantt = useMemo(
    () => parseGanttTrace(currentFrame?.data?.[2], nGpus),
    [currentFrame, nGpus],
  );

  const currentT = Number(animation.times[safeStep] ?? 0);
  const stepCaptions = animation.captions[safeStep] ?? [];
  const totalMax = Math.max(finalGantt.maxEnd, Number(animation.times[totalSteps - 1] ?? 1));
  const totalGpus = gpuRows.length;
  const busyGpus = gpuRows.filter((g) => g.job !== copy.policiesPage.idle).length;
  const freeGpus = Math.max(0, totalGpus - busyGpus);
  const queuedDemand = queue.rows.reduce<number>((sum, row) => sum + (Number(row.ngpu) || ZERO), ZERO);
  const headJob = queue.rows[0];
  const zeroCount = 0;

  return (
    <div className="timeline-stage">
      <div className="card-head">
        <div className="row">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              if (!playing && safeStep >= totalSteps - 1) setStep(0);
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause aria-hidden="true" className="btn-icon" /> : <Play aria-hidden="true" className="btn-icon" />}
            {playing ? copy.policiesPage.pause : copy.policiesPage.play}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep <= 0}
            onClick={() => { setPlaying(false); setStep((s) => Math.max(0, s - 1)); }}
          >
            <SkipBack aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.prev}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep >= totalSteps - 1}
            onClick={() => { setPlaying(false); setStep((s) => Math.min(totalSteps - 1, s + 1)); }}
          >
            <SkipForward aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.next}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep === 0 && !playing}
            onClick={() => { setPlaying(false); setStep(0); }}
          >
            <RotateCcw aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.reset}
          </button>
        </div>
        <span className="clock" data-testid="policy-clock">
          {animation.heads[safeStep] ?? `t = ${fmt(currentT)} s`}
        </span>
      </div>

      <div>
        <input
          type="range"
          min={0}
          max={Math.max(0, totalSteps - 1)}
          value={safeStep}
          aria-label={copy.policiesPage.timeline}
          className="range-scrubber"
          onChange={(e) => {
            setPlaying(false);
            setStep(Number(e.target.value));
          }}
        />
      </div>

      <div className="diag-strip step-diag-strip">
        <div className="row">
          <span className="source-tag">
            {copy.policiesPage.stepStatusGpu}: {busyGpus}/{totalGpus} ({freeGpus} {copy.policiesPage.stepFreeWord})
          </span>
          <span className="source-tag">
            {copy.policiesPage.stepStatusQueue}: {queue.rows.length} ({queuedDemand} {copy.policiesPage.gpuPrefix})
          </span>
        </div>
        <span className="text-muted">
          {headJob
            ? `${copy.policiesPage.stepHeadBlocked} ${headJob.id} (${headJob.ngpu} ${copy.policiesPage.gpuPrefix})`
            : busyGpus > zeroCount
              ? copy.policiesPage.stepPacked
              : copy.policiesPage.stepIdleAll}
        </span>
      </div>

      <div className="timeline-lanes">
        <div>
          <h3>{copy.policiesPage.queueTitle}</h3>
          <div className="queue-strip">
            {queue.rows.length === 0 ? (
              <span className="empty">{copy.policiesPage.noQueue}</span>
            ) : (
              queue.rows.map((r, idx) => {
                const headCls = idx === 0 ? "is-head" : "";
                return (
                <div key={r.id} className={`queue-card queue-card-enter ${headCls}`}>
                  <strong className="code">{r.id}</strong>
                  <span className="text-muted">
                    {r.ngpu} {copy.policiesPage.gpuPrefix}
                  </span>
                  <span className="source-tag">{r.sortVal}</span>
                </div>
                );
              })
            )}
          </div>
        </div>

        <div>
          <h3>{copy.policiesPage.gpusTitle}</h3>
          <div className="gpus">
            {gpuRows.map((g) => {
              const busy = g.job !== copy.policiesPage.idle;
              return (
                <div key={g.gpu} className={busy ? "gpu gpu-busy" : "gpu"}>
                  <span className="gpu-id">{g.gpu}</span>
                  <span className={busy ? "gpu-job" : "empty"}>{g.job}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      <div>
        <h3>{copy.policiesPage.ganttTitle}</h3>
        <SvgGantt
          bars={stepGantt.bars}
          nGpus={finalGantt.nGpus}
          maxEnd={totalMax}
          currentTime={currentT}
          policyId={policyId}
          title={`${policyName} ${copy.policiesPage.ganttTitle}`}
        />
      </div>

      <div className="caption-box" aria-live="polite">
        <strong>{copy.policiesPage.captionTitle}</strong>
        {stepCaptions.length === 0 ? (
          <span className="empty">{animation.heads[safeStep]}</span>
        ) : (
          stepCaptions.map((line, i) => (
            <span key={`${safeStep}-${i}`} className="caption-line-enter">
              {line}
            </span>
          ))
        )}
      </div>
    </div>
  );
}

/** Multi-policy synchronized compare / replay player (used by Policies Compare & Lab Measured Replay). */
export function MultiPolicyComparePlayer({
  animation,
  policies,
  nGpus = 4,
}: {
  animation: AnimationData;
  policies: { id: string; name: string }[];
  nGpus?: number;
}) {
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const frames = animation.figure.frames ?? [];
  const totalSteps = Math.max(1, animation.times.length);
  const safeStep = Math.min(step, totalSteps - 1);

  useEffect(() => {
    setStep(0);
    setPlaying(false);
  }, [animation]);

  useEffect(() => {
    if (!playing) return;
    const id = window.setInterval(() => {
      setStep((s) => Math.min(totalSteps - 1, s + 1));
    }, FRAME_MS);
    return () => window.clearInterval(id);
  }, [playing, totalSteps]);

  useEffect(() => {
    if (playing && safeStep >= totalSteps - 1) setPlaying(false);
  }, [playing, safeStep, totalSteps]);

  const currentT = Number(animation.times[safeStep] ?? 0);
  const lastFrame = frames[frames.length - 1];
  const currentFrame = frames[safeStep];
  const totalMax = useMemo(() => {
    const ends = (lastFrame?.data ?? []).map((tr) => parseGanttTrace(tr, nGpus).maxEnd);
    return Math.max(1, ...ends, Number(animation.times[totalSteps - 1] ?? 1));
  }, [lastFrame, nGpus, animation.times, totalSteps]);

  const stepCaptions = animation.captions[safeStep] ?? [];

  return (
    <div className="timeline-stage">
      <div className="card-head">
        <div className="row">
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              if (!playing && safeStep >= totalSteps - 1) setStep(0);
              setPlaying((p) => !p);
            }}
          >
            {playing ? <Pause aria-hidden="true" className="btn-icon" /> : <Play aria-hidden="true" className="btn-icon" />}
            {playing ? copy.policiesPage.pause : copy.policiesPage.play}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep <= 0}
            onClick={() => { setPlaying(false); setStep((s) => Math.max(0, s - 1)); }}
          >
            <SkipBack aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.prev}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep >= totalSteps - 1}
            onClick={() => { setPlaying(false); setStep((s) => Math.min(totalSteps - 1, s + 1)); }}
          >
            <SkipForward aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.next}
          </button>
          <button
            type="button"
            className="btn"
            disabled={safeStep === 0 && !playing}
            onClick={() => { setPlaying(false); setStep(0); }}
          >
            <RotateCcw aria-hidden="true" className="btn-icon" />
            {copy.policiesPage.reset}
          </button>
        </div>
        <span className="clock">{animation.heads[safeStep] ?? `t = ${fmt(currentT)} s`}</span>
      </div>

      <input
        type="range"
        min={0}
        max={Math.max(0, totalSteps - 1)}
        value={safeStep}
        aria-label={copy.policiesPage.timeline}
        className="range-scrubber"
        onChange={(e) => {
          setPlaying(false);
          setStep(Number(e.target.value));
        }}
      />

      {policies.map((pol, idx) => {
        const trace = currentFrame?.data?.[idx];
        const parsed = parseGanttTrace(trace, nGpus);
        return (
          <div key={`${pol.id}-${idx}`}>
            <div className="card-head">
              <h3 className="row">
                <span className={`policy-dot policy-dot-${pol.id.replace("_", "-")}`} aria-hidden="true" />
                {pol.name}
              </h3>
            </div>
            <SvgGantt
              bars={parsed.bars}
              nGpus={nGpus}
              maxEnd={totalMax}
              currentTime={currentT}
              policyId={pol.id}
              title={pol.name}
            />
          </div>
        );
      })}

      <div className="caption-box" aria-live="polite">
        <strong>{copy.policiesPage.captionTitle}</strong>
        {stepCaptions.length === 0 ? (
          <span className="empty">{animation.heads[safeStep]}</span>
        ) : (
          stepCaptions.slice(0, 6).map((line, i) => <span key={i}>{line}</span>)
        )}
      </div>
    </div>
  );
}

/** Live SVG Gantt chart driven directly by Simulator JobRec[] records at clock t. */
export function LiveGantt({
  records,
  nGpus,
  t,
  policyId,
  title,
  onScrubTime,
}: {
  records: JobRec[];
  nGpus: number;
  t: number;
  policyId: string;
  title: string;
  onScrubTime?: (t: number) => void;
}) {
  const maxEnd = useMemo(
    () => Math.max(1, t, ...records.map((r) => r.end)),
    [records, t],
  );
  const bars: ParsedBar[] = useMemo(() => {
    const out: ParsedBar[] = [];
    for (const r of records) {
      if (r.start > t) continue;
      const w = Math.max(0, Math.min(r.end, t) - r.start);
      for (const g of r.gpus) {
        out.push({
          id: r.id,
          gpuIndex: g,
          start: r.start,
          width: w,
          changed: r.start === t || r.end === t,
          hover: `${r.id}: ${fmt(r.start)}–${fmt(r.end)} s`,
        });
      }
    }
    return out;
  }, [records, t]);

  return (
    <SvgGantt
      bars={bars}
      nGpus={nGpus}
      maxEnd={maxEnd}
      currentTime={t}
      policyId={policyId}
      title={title}
      onScrubTime={onScrubTime}
    />
  );
}
