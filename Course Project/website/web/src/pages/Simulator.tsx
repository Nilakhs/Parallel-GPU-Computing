// v3 Simulator page (REQUIREMENTS_WEB 5b, V1-V4). Words from GET /api/setup; schedule from POST /api/simulate.
import { useCallback, useEffect, useMemo, useState } from "react";
import { BarChart3, Download, Eraser, ListPlus, Pause, Play, Plus, RotateCcw, StepForward, Wand2 } from "lucide-react";
import { getSetup, simulate } from "../api";
import { CosmicShell, DataTable, Label, Status, useTitle } from "../components";
import { LiveGantt } from "../components/PolicyTimeline";
import {
  HoldToConfirmButton,
  OriginMenu,
  ProgressActionButton,
  SkeletonHandoff,
  VelocityTiltChip,
} from "../components/interactions";
import copy from "../data/copy.json";
import { fmt } from "../format";
import { eventTimes, nextEvent, viewAt } from "../sim";
import type { JobIn, JobRec, Policy, Setup, SimOut, Table } from "../types";

const TICK_MS = 100;
const SPEEDS = [1, 5, 25, 100];
const ZERO = 0;
const ONE = 1;
const HUNDRED = 100;
const FOUR = 4;
const FIVE = 5;
const METER_W = 320;
const METER_H = 10;
const METER_R = 5;
const BAR_W = 140;
const BAR_H = 10;
const BAR_R = 5;
const MIN_BAR_W = 4;

type Cfg = { servers: number; gpus_per_server: number; policy: string };
type BenchmarkRow = {
  policy: Policy;
  meanJct: number;
  meanWait: number;
  makespan: number;
  utilPct: number;
  deltaVsFifoPct: number;
};
type BenchmarkState = {
  rows: BenchmarkRow[];
  sig: string;
};

export default function Simulator() {
  const [setup, setSetup] = useState<Setup | null>(null);
  const [cfg, setCfg] = useState<Cfg>({ servers: 1, gpus_per_server: 4, policy: "fifo" });
  const [jobs, setJobs] = useState<JobIn[]>([]);
  const [run, setRun] = useState<{ out: SimOut; cfg: Cfg } | null>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(SPEEDS[0]);
  const [form, setForm] = useState({ user: "", ngpu: ONE, duration: FIVE });
  const [drafts, setDrafts] = useState({
    servers: String(ONE),
    gpus_per_server: String(FOUR),
    ngpu: String(ONE),
    duration: String(FIVE),
  });
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [bench, setBench] = useState<BenchmarkState | null>(null);
  const [benchBusy, setBenchBusy] = useState(false);

  useEffect(() => {
    getSetup().then(setSetup, (e: Error) => setError(e.message));
  }, []);
  useTitle(setup?.text.doc_title);

  const rerun = useCallback(async (nextJobs: JobIn[], nextCfg: Cfg) => {
    setBusy(true);
    try {
      const out = await simulate({ ...nextCfg, jobs: nextJobs });
      setJobs(nextJobs);
      setRun({ out, cfg: nextCfg });
      setError(null);
      return true;
    } catch (e) {
      setError((e as Error).message);
      return false;
    } finally {
      setBusy(false);
    }
  }, []);

  const recs = run?.out.records ?? [];
  const last = useMemo(() => {
    const ts = eventTimes(recs);
    return ts.length ? ts[ts.length - 1] : 0;
  }, [recs]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setT((x) => Math.min(last, x + (speed * TICK_MS) / 1000));
    }, TICK_MS);
    return () => clearInterval(id);
  }, [playing, speed, last]);

  useEffect(() => {
    if (playing && t >= last) setPlaying(false);
  }, [playing, t, last]);

  useEffect(() => {
    if (run && t > last) setT(last);
  }, [run, t, last]);

  if (!setup) {
    return (
      <CosmicShell>
        <SkeletonHandoff loading={!error} error={error}>
          <Status error={error} loading={!error} />
        </SkeletonHandoff>
      </CosmicShell>
    );
  }

  const W = setup.text.words;
  const L = setup.limits;
  const policy = setup.policies.find((p) => p.id === cfg.policy)!;
  const v = viewAt(recs, t);
  const next = nextEvent(recs, t);

  const changeCfg = (patch: Partial<Cfg>) => {
    const c = { ...cfg, ...patch };
    setCfg(c);
    if (jobs.length) rerun(jobs, c);
  };

  const makeUniqueId = (existing: JobIn[]) => {
    const ids = new Set(existing.map((j) => j.id));
    let idx = existing.length + 1;
    while (ids.has(`J${idx}`)) idx += 1;
    return `J${idx}`;
  };

  const addJob = async (e: React.FormEvent) => {
    e.preventDefault();
    const job: JobIn = {
      id: makeUniqueId(jobs),
      user: form.user.trim() || W.user.toLowerCase(),
      arrival: t,
      ngpu: form.ngpu,
      duration: form.duration,
    };
    await rerun([...jobs, job], cfg);
  };

  const loadExample = async () => {
    setPlaying(false);
    if (await rerun(setup.example, cfg)) setT(0);
  };

  const loadPreset = async (presetJobs: { user: string; ngpu: number; duration: number }[]) => {
    setPlaying(false);
    const created: JobIn[] = [];
    for (const pj of presetJobs) {
      const id = makeUniqueId([...jobs, ...created]);
      created.push({ id, user: pj.user, arrival: t, ngpu: Math.min(pj.ngpu, L.job_gpus), duration: pj.duration });
    }
    await rerun([...jobs, ...created], cfg);
  };

  const removeJob = async (id: string) => {
    const remaining = jobs.filter((j) => j.id !== id);
    if (remaining.length === 0) {
      clear();
      return;
    }
    await rerun(remaining, cfg);
  };

  const clear = () => {
    setPlaying(false);
    setJobs([]);
    setRun(null);
    setBench(null);
    setT(0);
    setError(null);
  };

  const currentBenchSig = `${cfg.servers}:${cfg.gpus_per_server}:${JSON.stringify(jobs)}`;
  const isBenchStale = bench !== null && bench.sig !== currentBenchSig;

  const runBenchmark = async () => {
    if (!jobs.length) return;
    setBenchBusy(true);
    const snapJobs = jobs;
    const snapCfg = { servers: cfg.servers, gpus_per_server: cfg.gpus_per_server };
    const snapSig = `${snapCfg.servers}:${snapCfg.gpus_per_server}:${JSON.stringify(snapJobs)}`;
    try {
      const results = await Promise.all(
        setup.policies.map((p) =>
          simulate({ ...snapCfg, policy: p.id, jobs: snapJobs }).then((out) => ({ policy: p, out })),
        ),
      );
      const raw = results.map(({ policy: p, out }) => {
        const meanJct = out.means.jct;
        const meanWait = out.means.wait;
        const makespan = out.records.length ? Math.max(...out.records.map((r) => r.end)) : ZERO;
        const gpuSeconds = out.records.reduce((s, r) => s + r.dur * r.gpus.length, ZERO);
        const utilPct = makespan > ZERO && out.n_gpus > ZERO ? (gpuSeconds / (makespan * out.n_gpus)) * HUNDRED : ZERO;
        return { policy: p, meanJct, meanWait, makespan, utilPct };
      });
      const fifoJct = raw.find((r) => r.policy.id === "fifo")?.meanJct ?? ZERO;
      const rows: BenchmarkRow[] = raw
        .map((r) => ({
          ...r,
          deltaVsFifoPct: fifoJct > ZERO ? ((r.meanJct - fifoJct) / fifoJct) * HUNDRED : ZERO,
        }))
        .sort((a, b) => a.meanJct - b.meanJct);
      setBench({ rows, sig: snapSig });
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBenchBusy(false);
    }
  };

  const n = (x: number) => fmt(x);
  const table = (key: string, cols: [string, boolean, boolean][], rows: string[][]): Table => ({
    key,
    columns: cols.map(([name, numeric, code]) => ({ name, numeric, code })),
    rows,
  });
  const job: [string, boolean, boolean] = [W.col_job, false, true];
  const user: [string, boolean, boolean] = [W.col_user, false, false];
  const gpus: [string, boolean, boolean] = [W.col_gpus, true, false];
  const pd = (r: JobRec) => [n(r.pred), n(r.dur)];
  const lists: { title: string; t: Table }[] = [
    {
      title: W.queue,
      t: table(
        "queue",
        [job, user, gpus, [W.col_arrival, true, false], [W.col_pred, true, false], [W.col_dur, true, false]],
        v.queue.map((r) => [r.id, r.user, String(r.ngpu), n(r.arrival), ...pd(r)]),
      ),
    },
    {
      title: W.running,
      t: table(
        "running",
        [job, user, [W.col_gpu_ids, false, true], [W.col_start, true, false], [W.col_end, true, false]],
        v.running.map((r) => [r.id, r.user, r.gpus.join(", "), n(r.start), n(r.end)]),
      ),
    },
    {
      title: W.finished,
      t: table(
        "finished",
        [job, user, gpus, [W.col_wait, true, false], [W.col_jct, true, false], [W.col_pred, true, false], [W.col_dur, true, false]],
        v.finished.map((r) => [r.id, r.user, String(r.ngpu), n(r.wait), n(r.jct), ...pd(r)]),
      ),
    },
    {
      title: W.upcoming,
      t: table(
        "upcoming",
        [job, user, gpus, [W.col_arrival, true, false]],
        v.upcoming.map((r) => [r.id, r.user, String(r.ngpu), n(r.arrival)]),
      ),
    },
  ];
  const rejected = run?.out.rejected ?? [];
  const G = run?.cfg.gpus_per_server ?? cfg.gpus_per_server;
  const servers = run ? Array.from({ length: run.cfg.servers }, (_, s) => s) : [];

  const allocatedGpus = Object.keys(v.gpuJob).length;
  const totalGpus = servers.length * G;
  const diagUtilPct = totalGpus > ZERO ? (allocatedGpus / totalGpus) * HUNDRED : ZERO;
  const idleGpus = Math.max(ZERO, totalGpus - allocatedGpus);
  const queueDemand = (r: JobRec) => r.ngpu || r.gpus.length;
  const minWaitGpu = v.queue.length ? Math.min(...v.queue.map(queueDemand)) : ZERO;
  const maxWaitGpu = v.queue.length ? Math.max(...v.queue.map(queueDemand)) : ZERO;
  const diagFillW = totalGpus > ZERO ? Math.max(ZERO, Math.min(METER_W, (allocatedGpus / totalGpus) * METER_W)) : ZERO;
  const meterViewBox = [ZERO, ZERO, METER_W, METER_H].join(" ");
  const benchBarViewBox = [ZERO, ZERO, BAR_W, BAR_H].join(" ");
  const maxBenchJct = bench?.rows.length ? Math.max(ONE, ...bench.rows.map((r) => r.meanJct)) : ONE;
  const activePolicyFill = `gantt-fill-${(run?.cfg.policy ?? cfg.policy).replace("_", "-")}`;
  const diagStatus =
    allocatedGpus === totalGpus && totalGpus > ZERO
      ? copy.simulatorPage.diagSaturated
      : idleGpus > ZERO && v.queue.length > ZERO
        ? minWaitGpu > idleGpus
          ? `${idleGpus} ${copy.simulatorPage.diagIdleBlocked} ${minWaitGpu} ${copy.simulatorPage.diagIdleBlockedSuffix}`
          : maxWaitGpu > idleGpus
            ? `${idleGpus} ${copy.simulatorPage.diagIdleHolBlocked} ${maxWaitGpu} ${copy.simulatorPage.diagIdleBlockedSuffix}`
            : `${idleGpus} ${copy.simulatorPage.diagIdleWaiting}`
        : copy.simulatorPage.diagIdleEmpty;

  return (
    <CosmicShell>
      <section className="page-hero" aria-labelledby="sim-title">
        <div className="card-head">
          <span className="hero-eyebrow">
            <span className="eyebrow-dot" aria-hidden="true" />
            {copy.simulatorPage.eyebrow}
          </span>
          <Label label={setup.text.label} />
        </div>
        <h1 id="sim-title" className="hero-title">
          {setup.text.title}
        </h1>
        <p className="hero-lead">{setup.text.intro}</p>
      </section>

      <div className="sim-workspace">
        <div className="stack">
          <section className="card" aria-labelledby="h-setup">
            <h2 id="h-setup">{W.setup}</h2>
            <div className="row">
              <label className="field field-narrow">
                {W.servers}
                <input
                  type="number"
                  min={1}
                  max={L.servers}
                  value={drafts.servers}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((d) => ({ ...d, servers: raw }));
                    const v = Number(raw);
                    if (raw.trim() !== "" && Number.isFinite(v) && v >= ONE) {
                      changeCfg({ servers: Math.min(L.servers, Math.round(v)) });
                    }
                  }}
                  onBlur={() => setDrafts((d) => ({ ...d, servers: String(cfg.servers) }))}
                />
              </label>
              <label className="field field-narrow">
                {W.gpus_per_server}
                <input
                  type="number"
                  min={1}
                  max={L.gpus_per_server}
                  value={drafts.gpus_per_server}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((d) => ({ ...d, gpus_per_server: raw }));
                    const v = Number(raw);
                    if (raw.trim() !== "" && Number.isFinite(v) && v >= ONE) {
                      changeCfg({ gpus_per_server: Math.min(L.gpus_per_server, Math.round(v)) });
                    }
                  }}
                  onBlur={() => setDrafts((d) => ({ ...d, gpus_per_server: String(cfg.gpus_per_server) }))}
                />
              </label>
            </div>
            <label className="field">
              {W.policy}
              <select value={cfg.policy} onChange={(e) => changeCfg({ policy: e.target.value })}>
                {setup.policies.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            </label>
            <p className="rule">{policy.rule}</p>
            <p className="limits">{W.pred_note}</p>
          </section>

          <section className="card" aria-labelledby="h-jobs">
            <div className="card-head">
              <h2 id="h-jobs">{W.jobs}</h2>
              <OriginMenu
                triggerLabel={copy.simulatorPage.presetsLabel}
                triggerIcon={<Wand2 aria-hidden="true" className="btn-icon" />}
                items={copy.simulatorPage.presets.map((pr, idx) => ({
                  id: `preset-${idx}`,
                  label: pr.label,
                  description: pr.description,
                  onSelect: () => loadPreset(pr.jobs),
                }))}
              />
            </div>
            <form className="row" onSubmit={addJob}>
              <label className="field">
                {W.user}
                <input
                  value={form.user}
                  maxLength={L.user_chars}
                  onChange={(e) => setForm({ ...form, user: e.target.value })}
                />
              </label>
              <label className="field field-narrow">
                {W.ngpu}
                <input
                  type="number"
                  min={1}
                  max={L.job_gpus}
                  value={drafts.ngpu}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((d) => ({ ...d, ngpu: raw }));
                    const v = Number(raw);
                    if (raw.trim() !== "" && Number.isFinite(v) && v >= ONE) {
                      setForm((f) => ({ ...f, ngpu: Math.min(L.job_gpus, Math.round(v)) }));
                    }
                  }}
                  onBlur={() => setDrafts((d) => ({ ...d, ngpu: String(form.ngpu) }))}
                />
              </label>
              <label className="field field-narrow">
                {W.duration}
                <input
                  type="number"
                  min={1}
                  max={L.duration_s}
                  step="any"
                  value={drafts.duration}
                  onChange={(e) => {
                    const raw = e.target.value;
                    setDrafts((d) => ({ ...d, duration: raw }));
                    const v = Number(raw);
                    if (raw.trim() !== "" && Number.isFinite(v) && v >= ONE) {
                      setForm((f) => ({ ...f, duration: Math.min(L.duration_s, v) }));
                    }
                  }}
                  onBlur={() => setDrafts((d) => ({ ...d, duration: String(form.duration) }))}
                />
              </label>
              <ProgressActionButton
                busy={busy}
                label={W.add}
                type="submit"
                icon={<Plus aria-hidden="true" className="btn-icon" />}
              />
            </form>
            <p className="limits">{W.add_note}</p>
            <div className="row">
              <ProgressActionButton
                busy={busy}
                className=""
                label={W.example}
                icon={<ListPlus aria-hidden="true" className="btn-icon" />}
                onClick={loadExample}
              />
              <HoldToConfirmButton
                label={W.clear}
                onConfirm={clear}
                disabled={busy || !jobs.length}
                icon={<Eraser aria-hidden="true" className="btn-icon" />}
              />
            </div>

            {jobs.length > 0 && (
              <div className="stack">
                <div>
                  <h3>{copy.simulatorPage.chipsTitle}</h3>
                  <p className="text-muted">{copy.simulatorPage.chipsHint}</p>
                </div>
                <div className="row">
                  {jobs.map((j) => (
                    <VelocityTiltChip
                      key={j.id}
                      label={j.id}
                      meta={`${j.ngpu} GPU · ${fmt(j.duration)} s`}
                      dotClass={`policy-dot-${cfg.policy.replace("_", "-")}`}
                      onRemove={() => removeJob(j.id)}
                      removeLabel={j.id}
                    />
                  ))}
                </div>
              </div>
            )}
          </section>
        </div>

        <div className="stack">
          <Status error={error} loading={false} />

          {!run ? (
            <section className="card">
              <p className="empty">{W.empty}</p>
            </section>
          ) : (
            <>
              <section className="card" aria-labelledby="h-cluster">
                <div className="card-head">
                  <h2 id="h-cluster">{W.cluster}</h2>
                  <span className="clock" data-testid="clock" data-t={t}>
                    {W.clock}: {n(t)} {W.unit}
                  </span>
                </div>
                <div className="row">
                  <button
                    className="btn btn-primary"
                    type="button"
                    onClick={() => setPlaying(!playing)}
                    disabled={!playing && next === null}
                  >
                    {playing ? (
                      <Pause aria-hidden="true" className="btn-icon" />
                    ) : (
                      <Play aria-hidden="true" className="btn-icon" />
                    )}
                    {playing ? W.pause : W.play}
                  </button>
                  <button
                    className="btn"
                    type="button"
                    onClick={() => {
                      setPlaying(false);
                      if (next !== null) setT(next);
                    }}
                    disabled={next === null}
                  >
                    <StepForward aria-hidden="true" className="btn-icon" />
                    {W.step}
                  </button>
                  <button
                    className="btn"
                    type="button"
                    onClick={() => {
                      setPlaying(false);
                      setT(0);
                    }}
                  >
                    <RotateCcw aria-hidden="true" className="btn-icon" />
                    {W.reset}
                  </button>
                  <label className="field">
                    {W.speed}
                    <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                      {SPEEDS.map((s) => (
                        <option key={s} value={s}>
                          {s}
                          {W.speed_unit}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>

                {last > 0 && (
                  <input
                    type="range"
                    min={0}
                    max={last}
                    step="any"
                    value={Math.min(t, last)}
                    aria-label={W.clock}
                    className="range-scrubber"
                    onChange={(e) => {
                      setPlaying(false);
                      setT(Number(e.target.value));
                    }}
                  />
                )}

                <div className="diag-strip stack" aria-live="polite">
                  <div className="card-head">
                    <div className="row">
                      <span className="module-index">{copy.simulatorPage.diagCode}</span>
                      <strong>{copy.simulatorPage.diagUtilLabel}</strong>
                    </div>
                    <span className="source-tag">
                      {allocatedGpus} / {totalGpus} {copy.simulatorPage.diagGpuUnit} · {n(diagUtilPct)}
                      {copy.simulatorPage.pctUnit} {copy.simulatorPage.diagActiveLabel} · {v.queue.length}{" "}
                      {copy.simulatorPage.diagQueuedLabel}
                    </span>
                  </div>
                  <svg
                    className="diag-meter-svg"
                    viewBox={meterViewBox}
                    role="img"
                    aria-label={copy.simulatorPage.diagUtilLabel}
                  >
                    <rect className="gantt-lane-bg" x={ZERO} y={ZERO} width={METER_W} height={METER_H} rx={METER_R} />
                    {diagFillW > ZERO && (
                      <rect
                        className={activePolicyFill}
                        x={ZERO}
                        y={ZERO}
                        width={diagFillW}
                        height={METER_H}
                        rx={METER_R}
                      />
                    )}
                  </svg>
                  <p className="text-muted">{diagStatus}</p>
                </div>

                <div className="servers" data-testid="gpus">
                  {servers.map((s) => (
                    <div key={s}>
                      <div className="server-name">
                        {W.server} {s + 1}
                      </div>
                      <div className="gpus">
                        {Array.from({ length: G }, (_, k) => s * G + k).map((g) => (
                          <div key={g} data-testid="gpu" className={v.gpuJob[g] ? "gpu gpu-busy" : "gpu"}>
                            <span className="gpu-id">
                              {W.gpu} {g}
                            </span>
                            <span className={v.gpuJob[g] ? "gpu-job" : "empty"}>{v.gpuJob[g] ?? W.idle}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>

                <div className="grid-four">
                  <div className="kpi-tile">
                    <span className="kpi-value">{n(run.out.means.jct)}</span>
                    <span className="kpi-label">{W.mean_jct}</span>
                  </div>
                  <div className="kpi-tile">
                    <span className="kpi-value">{n(run.out.means.wait)}</span>
                    <span className="kpi-label">{W.mean_wait}</span>
                  </div>
                  <div className="kpi-tile">
                    <span className="kpi-value">{v.running.length}</span>
                    <span className="kpi-label">{W.running}</span>
                  </div>
                  <div className="kpi-tile">
                    <span className="kpi-value">{v.finished.length}</span>
                    <span className="kpi-label">{W.finished}</span>
                  </div>
                </div>

                <div>
                  <div className="card-head">
                    <h3>{copy.simulatorPage.ganttTitle}</h3>
                    <span className="text-muted">{copy.simulatorPage.ganttScrubHint}</span>
                  </div>
                  <LiveGantt
                    records={recs}
                    nGpus={run.out.n_gpus}
                    t={t}
                    policyId={run.cfg.policy}
                    title={copy.simulatorPage.ganttTitle}
                    onScrubTime={(nextT) => {
                      setPlaying(false);
                      setT(nextT);
                    }}
                  />
                </div>
              </section>

              <div className="stack">
                {lists.map((x) => (
                  <section key={x.t.key} className="card">
                    <h3>{x.title}</h3>
                    {x.t.rows.length ? <DataTable table={x.t} /> : <p className="empty">{W.none}</p>}
                  </section>
                ))}
              </div>

              {rejected.length > 0 && (
                <section className="card">
                  <h3>{W.rejected}</h3>
                  <DataTable
                    table={table(
                      "rejected",
                      [job, [W.col_reason, false, false]],
                      rejected.map((r) => [r.id, r.reason]),
                    )}
                  />
                </section>
              )}
            </>
          )}
        </div>
      </div>

      <section className="editorial-band section-block stack" aria-labelledby="h-benchmark">
        <div className="card-head">
          <div className="stack">
            <span className="module-index">{copy.simulatorPage.benchmarkCode}</span>
            <h2 id="h-benchmark">{copy.simulatorPage.benchmarkTitle}</h2>
            <p className="text-muted">{copy.simulatorPage.benchmarkLead}</p>
          </div>
          <div className="row">
            {bench && (
              <button
                type="button"
                className="btn"
                onClick={() => {
                  const quote = (v: string) => `"${v.replace(/"/g, '""')}"`;
                  const rows = bench.rows.map((r) => [
                    quote(r.policy.name),
                    fmt(r.meanJct),
                    fmt(r.meanWait),
                    fmt(r.makespan),
                    n(r.utilPct),
                    r.policy.id === "fifo" ? copy.simulatorPage.benchmarkBaseline : n(r.deltaVsFifoPct),
                  ].join(","));
                  const csv = [copy.simulatorPage.benchmarkCsvHeader, ...rows].join("\n");
                  const blob = new Blob([csv], { type: "text/csv" });
                  const url = URL.createObjectURL(blob);
                  const a = document.createElement("a");
                  a.href = url;
                  a.download = copy.simulatorPage.benchmarkExportFile;
                  document.body.appendChild(a);
                  a.click();
                  document.body.removeChild(a);
                  URL.revokeObjectURL(url);
                }}
              >
                <Download aria-hidden="true" className="btn-icon" />
                <span>{copy.simulatorPage.benchmarkExportBtn}</span>
              </button>
            )}
            <ProgressActionButton
              busy={benchBusy}
              disabled={busy || jobs.length === ZERO}
              label={copy.simulatorPage.benchmarkBtn}
              icon={<BarChart3 aria-hidden="true" className="btn-icon" />}
              onClick={runBenchmark}
            />
          </div>
        </div>

        {!bench ? (
          <p className="empty">{copy.simulatorPage.benchmarkEmptyNote}</p>
        ) : (
          <div className="stack">
            {isBenchStale && <p className="limits">{copy.simulatorPage.benchmarkStaleNote}</p>}
            <p className="text-muted">{copy.simulatorPage.benchmarkClickHint}</p>
            <div className="table-wrap">
              <table className="data-table benchmark-table">
                <thead>
                  <tr>
                    <th scope="col">{copy.simulatorPage.benchmarkColRank}</th>
                    <th scope="col">{copy.simulatorPage.benchmarkColPolicy}</th>
                    <th scope="col" className="num">
                      {copy.simulatorPage.benchmarkColJct}
                    </th>
                    <th scope="col" className="num">
                      {copy.simulatorPage.benchmarkColWait}
                    </th>
                    <th scope="col" className="num">
                      {copy.simulatorPage.benchmarkColMakespan}
                    </th>
                    <th scope="col" className="num">
                      {copy.simulatorPage.benchmarkColUtil}
                    </th>
                    <th scope="col" className="num">
                      {copy.simulatorPage.benchmarkColDelta}
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {bench.rows.map((row, idx) => {
                    const isBest = idx === ZERO;
                    const isSelected = row.policy.id === cfg.policy;
                    const cleanId = row.policy.id.replace("_", "-");
                    const barW = Math.max(MIN_BAR_W, Math.min(BAR_W, (row.meanJct / maxBenchJct) * BAR_W));
                    const sign = row.deltaVsFifoPct > ZERO ? copy.simulatorPage.plusSign : "";
                    const deltaLabel =
                      row.policy.id === "fifo"
                        ? copy.simulatorPage.benchmarkBaseline
                        : `${sign}${n(row.deltaVsFifoPct)}${copy.simulatorPage.pctUnit}`;
                    return (
                      <tr
                        key={row.policy.id}
                        className={`benchmark-row ${isSelected ? "is-selected" : ""} ${isBest ? "is-best" : ""}`}
                        onClick={() => changeCfg({ policy: row.policy.id })}
                      >
                        <td className="code">
                          {isBest ? (
                            <span className="source-tag">{copy.simulatorPage.benchmarkBest}</span>
                          ) : (
                            idx + ONE
                          )}
                        </td>
                        <td>
                          <div className="benchmark-policy-cell stack">
                            <button
                              type="button"
                              className="btn benchmark-policy-btn"
                              onClick={(e) => {
                                e.stopPropagation();
                                changeCfg({ policy: row.policy.id });
                              }}
                            >
                              <span className={`policy-dot policy-dot-${cleanId}`} aria-hidden="true" />
                              <span>{row.policy.name}</span>
                            </button>
                            <svg
                              className="benchmark-bar-svg"
                              viewBox={benchBarViewBox}
                              aria-hidden="true"
                            >
                              <rect
                                className="gantt-lane-bg"
                                x={ZERO}
                                y={ZERO}
                                width={BAR_W}
                                height={BAR_H}
                                rx={BAR_R}
                              />
                              <rect
                                className={`gantt-fill-${cleanId}`}
                                x={ZERO}
                                y={ZERO}
                                width={barW}
                                height={BAR_H}
                                rx={BAR_R}
                              />
                            </svg>
                          </div>
                        </td>
                        <td className="num code">{n(row.meanJct)}</td>
                        <td className="num code">{n(row.meanWait)}</td>
                        <td className="num code">{n(row.makespan)}</td>
                        <td className="num code">
                          {n(row.utilPct)}
                          {copy.simulatorPage.pctUnit}
                        </td>
                        <td className="num code">{deltaLabel}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </CosmicShell>
  );
}
