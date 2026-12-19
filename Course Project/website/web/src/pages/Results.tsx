import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Database, Sparkles, XCircle } from "lucide-react";
import { getResults, replayLab } from "../api";
import { Card, CosmicShell, DataTable, Label, useTitle } from "../components";
import { AnimatedFairMeansChart, AnimatedHeliosChart } from "../components/AnimatedCharts";
import { MultiPolicyComparePlayer } from "../components/PolicyTimeline";
import { GlideTabs, LiquidHeartButton, ProgressActionButton, SkeletonHandoff } from "../components/interactions";
import copy from "../data/copy.json";
import research from "../data/research.json";
import { fmt } from "../format";
import type { AnimationData, Results } from "../types";

export default function ResultsPage() {
  const [data, setData] = useState<Results | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState(copy.resultsPage.tabs[0].id);

  const [seed, setSeed] = useState<number>(1);
  const [replayPols, setReplayPols] = useState<string[]>(["befifo", "qssf", "pbf"]);
  const [replayAnim, setReplayAnim] = useState<AnimationData | null>(null);
  const [replayBusy, setReplayBusy] = useState(false);
  const [replayError, setReplayError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getResults().then(
      (res) => {
        if (cancelled) return;
        setData(res);
        if (res.lab.replay) {
          setSeed(res.lab.replay.seeds[0] ?? 1);
          setReplayPols(res.lab.replay.default);
        }
      },
      (e: Error) => {
        if (!cancelled) setError(e.message);
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    if (!data?.lab.replay || tab !== "fair" || replayPols.length === 0) return;
    let cancelled = false;
    setReplayBusy(true);
    setReplayError(null);
    replayLab(seed, replayPols)
      .then(
        (res) => {
          if (!cancelled) setReplayAnim(res);
        },
        (e: Error) => {
          if (!cancelled) setReplayError(e.message);
        },
      )
      .finally(() => {
        if (!cancelled) setReplayBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [data, tab, seed, replayPols]);

  useTitle(data?.lab.doc_title);

  const togglePolicy = (id: string, max: number) => {
    setReplayPols((prev) => {
      if (prev.includes(id)) return prev.filter((p) => p !== id);
      if (prev.length >= max) return prev;
      return [...prev, id];
    });
  };

  return (
    <CosmicShell>
      <SkeletonHandoff loading={!data && !error} error={error}>
        {data && (
          <>
            <section className="page-hero" aria-labelledby="results-title">
              <div className="card-head">
                <span className="hero-eyebrow">
                  <Sparkles aria-hidden="true" className="btn-icon" />
                  {copy.resultsPage.eyebrow}
                </span>
                <Label label={{ id: "measured", words: research.provenanceLegend[0].label }} />
              </div>
              <h1 id="results-title" className="hero-title">
                {data.lab.title}
              </h1>
              <p className="hero-lead">{copy.resultsPage.lead}</p>

              <div className="grid-four">
                {research.provenanceLegend.map((p) => (
                  <div key={p.type} className="kpi-tile">
                    <span className="source-tag">{p.type}</span>
                    <span className="kpi-label">{p.desc}</span>
                  </div>
                ))}
              </div>
            </section>

            <section className="card">
              <GlideTabs
                items={copy.resultsPage.tabs}
                activeId={tab}
                onSelect={setTab}
                ariaLabel={copy.resultsPage.title}
              />

              {tab === "fair" && (
                <div key={tab} className="stack subtab-panel-enter">
                  <p className="limits">{data.lab.intro}</p>
                  <div className="grid-two">
                    {data.lab.cards
                      .filter((c) => c.key === "fair_setup" || c.key === "fair_extra")
                      .map((c) => (
                        <Card key={c.key} card={c} />
                      ))}
                  </div>

                  <div className="stack">
                    {data.lab.cards
                      .filter((c) => c.key !== "replay" && c.key !== "fair_setup" && c.key !== "fair_extra")
                      .map((c) => {
                        if (c.key === "fair_means") {
                          const fairCard = { ...c, chart: null };
                          return (
                            <section
                              key={c.key}
                              className={`card card-${fairCard.kind}`}
                              aria-labelledby={fairCard.title ? `h-${fairCard.key}` : undefined}
                            >
                              {(fairCard.title || fairCard.label) && (
                                <header className="card-head">
                                  {fairCard.title && <h2 id={`h-${fairCard.key}`}>{fairCard.title}</h2>}
                                  {fairCard.label && <Label label={fairCard.label} />}
                                </header>
                              )}
                              {fairCard.body.map((p, i) => (
                                <p key={i}>
                                  {p.lead && <strong>{p.lead} </strong>}
                                  {p.text}
                                </p>
                              ))}
                              {fairCard.tables.map((t) => (
                                <DataTable key={t.key} table={t} />
                              ))}
                              {fairCard.tables[0] && <AnimatedFairMeansChart table={fairCard.tables[0]} />}
                              {fairCard.limits && <p className="limits">{fairCard.limits}</p>}
                            </section>
                          );
                        }
                        return <Card key={c.key} card={c} />;
                      })}
                  </div>

                  {data.lab.replay && (
                    <section className="card card-highlight" aria-labelledby="replay-heading">
                      <div className="card-head">
                        <div>
                          <h2 id="replay-heading">{copy.resultsPage.replayTitle}</h2>
                          <p className="text-muted">{copy.resultsPage.replayLead}</p>
                        </div>
                        <Label label={{ id: "measured", words: research.provenanceLegend[0].label }} />
                      </div>

                      <div className="row">
                        <label className="field field-narrow">
                          {data.lab.replay.seed_label}
                          <select value={seed} onChange={(e) => setSeed(Number(e.target.value))}>
                            {data.lab.replay.seeds.map((s) => (
                              <option key={s} value={s}>
                                {s}
                              </option>
                            ))}
                          </select>
                        </label>
                        <div className="field">
                          <span>{data.lab.replay.policy_label}</span>
                          <div className="row">
                            {data.lab.replay.policies.map((p) => (
                              <label key={p.id} className="btn">
                                <input
                                  type="checkbox"
                                  checked={replayPols.includes(p.id)}
                                  onChange={() => togglePolicy(p.id, data.lab.replay!.max)}
                                />
                                <span>{p.name}</span>
                              </label>
                            ))}
                          </div>
                        </div>
                        <ProgressActionButton
                          busy={replayBusy}
                          label={copy.resultsPage.replayTitle}
                          onClick={() => {
                            if (replayPols.length === 0) return;
                            setReplayError(null);
                            setReplayBusy(true);
                            replayLab(seed, replayPols)
                              .then(setReplayAnim, (e: Error) => setReplayError(e.message))
                              .finally(() => setReplayBusy(false));
                          }}
                        />
                      </div>

                      {replayPols.length === 0 ? (
                        <p className="empty">{data.lab.replay.empty}</p>
                      ) : (
                        <SkeletonHandoff loading={replayBusy && !replayAnim} error={replayError}>
                          {replayAnim && (
                            <MultiPolicyComparePlayer
                              animation={replayAnim}
                              policies={replayPols.map(
                                (id) => data.lab.replay!.policies.find((p) => p.id === id) ?? { id, name: id },
                              )}
                              nGpus={2}
                            />
                          )}
                        </SkeletonHandoff>
                      )}
                    </section>
                  )}

                  <Card card={data.lab.first} />
                </div>
              )}

              {tab === "helios" && (
                <div key={tab} className="stack subtab-panel-enter">
                  <div className="card-head">
                    <div>
                      <h2>{research.heliosE14.experimentType}</h2>
                      <p className="text-muted">{research.heliosE14.scope}</p>
                    </div>
                    <div className="row">
                      <span className="source-tag">
                        <Database aria-hidden="true" className="label-icon" />
                        {research.heliosE14.source}
                      </span>
                      <LiquidHeartButton itemId="helios-replay" label={research.heliosE14.source} />
                    </div>
                  </div>

                  <AnimatedHeliosChart data={research.heliosE14} />

                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th scope="col">{copy.resultsPage.tablePolicy}</th>
                          <th scope="col">{copy.resultsPage.tableRuntime}</th>
                          <th scope="col" className="num">{research.heliosE14.months[0]}</th>
                          <th scope="col" className="num">{research.heliosE14.months[1]}</th>
                          <th scope="col" className="num">{research.heliosE14.months[2]}</th>
                          <th scope="col" className="num">{research.heliosE14.months[3]}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {research.heliosE14.rows.map((r) => (
                          <tr key={r.policy}>
                            <td>{r.policy}</td>
                            <td className="text-muted">{r.runtime}</td>
                            <td className="num">{r.jun.toLocaleString()}</td>
                            <td className="num">{r.jul.toLocaleString()}</td>
                            <td className="num">{r.aug.toLocaleString()}</td>
                            <td className="num">{r.sep.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>

                  <h3>{copy.resultsPage.comparisonTitle}</h3>
                  <div className="grid-two">
                    {research.heliosE14.stats.map((st) => (
                      <div key={st.comparison} className="card card-highlight">
                        <h3>{st.comparison}</h3>
                        <p>{st.decision}</p>
                        <div className="row">
                          <span className="source-tag">{st.monthsWon}</span>
                          <span className="source-tag">{st.meanDiff}</span>
                          <span className="source-tag">{st.ci95}</span>
                        </div>
                      </div>
                    ))}
                  </div>

                  <p className="limits">{research.heliosE14.limits}</p>

                  <div className="stack">
                    {research.heliosProgression.steps.map((step) => (
                      <div key={step.id} className="card">
                        <div className="card-head">
                          <h3>{step.title}</h3>
                          <span className="source-tag">{step.source}</span>
                        </div>
                        <p className="text-muted">{step.summary}</p>
                      </div>
                    ))}
                  </div>

                  <div className="limits">
                    <strong>{copy.resultsPage.notCapturedTitle}: </strong>
                    {copy.resultsPage.notCapturedText}
                  </div>
                </div>
              )}

              {tab === "scale" && (
                <div key={tab} className="stack subtab-panel-enter">
                  <div className="card-head">
                    <div>
                      <h2>{copy.resultsPage.e5Title}</h2>
                      <p className="text-muted">{research.e5Scale.scope}</p>
                    </div>
                    <span className="source-tag">{research.e5Scale.source}</span>
                  </div>

                  <div className="grid-three">
                    <div className="kpi-tile">
                      <span className="kpi-value">
                        {fmt(research.e5Scale.rangesAll144.utilizationMin)}–{fmt(research.e5Scale.rangesAll144.utilizationMax)}
                      </span>
                      <span className="kpi-label">{copy.resultsPage.e5UtilLabel}</span>
                    </div>
                    <div className="kpi-tile">
                      <span className="kpi-value">
                        {fmt(research.e5Scale.rangesAll144.fragGpuHMin)}–{fmt(research.e5Scale.rangesAll144.fragGpuHMax)}
                      </span>
                      <span className="kpi-label">{copy.resultsPage.e5FragLabel}</span>
                    </div>
                    <div className="kpi-tile">
                      <span className="kpi-value">
                        {fmt(research.e5Scale.rangesAll144.jainMin)}–{fmt(research.e5Scale.rangesAll144.jainMax)}
                      </span>
                      <span className="kpi-label">{copy.resultsPage.e5JainLabel}</span>
                    </div>
                  </div>

                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th scope="col">{copy.resultsPage.e5Window}</th>
                          <th scope="col">{copy.resultsPage.tablePolicy}</th>
                          <th scope="col" className="num">{copy.resultsPage.e5AvgJct}</th>
                          <th scope="col" className="num">{copy.resultsPage.e5AvgWait}</th>
                          <th scope="col" className="num">{copy.resultsPage.e5Util}</th>
                          <th scope="col" className="num">{copy.resultsPage.e5Frag}</th>
                          <th scope="col" className="num">{copy.resultsPage.e5Jain}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {research.e5Scale.summarySepK4.map((row) => (
                          <tr key={row.policy}>
                            <td>{row.window}</td>
                            <td><strong>{row.policy}</strong></td>
                            <td className="num">{fmt(row.avgJctH)} h</td>
                            <td className="num">{fmt(row.avgWaitH)} h</td>
                            <td className="num">{fmt(row.util)}</td>
                            <td className="num">{fmt(row.fragGpuH)}</td>
                            <td className="num">{fmt(row.jain)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {tab === "validation" && (
                <div key={tab} className="stack subtab-panel-enter">
                  <div className="grid-two">
                    <section className="card">
                      <div className="card-head">
                        <h3>{copy.resultsPage.valSingleTitle}</h3>
                        <span className="source-tag">{research.validation.singleGpu.source}</span>
                      </div>
                      <p className="text-muted">
                        {research.validation.singleGpu.hardware} · {research.validation.singleGpu.e4Summary.tooFastCount}
                      </p>
                      <div className="grid-three">
                        <div className="kpi-tile">
                          <span className="kpi-value">{research.validation.singleGpu.e4Summary.meanAbsJctErrPct}%</span>
                          <span className="kpi-label">{copy.resultsPage.valJctErr}</span>
                        </div>
                        <div className="kpi-tile">
                          <span className="kpi-value">{research.validation.singleGpu.e4Summary.meanAbsMakespanErrPct}%</span>
                          <span className="kpi-label">{copy.resultsPage.valMkErr}</span>
                        </div>
                        <div className="kpi-tile">
                          <span className="kpi-value">{research.validation.singleGpu.e4Summary.worstErrPct}%</span>
                          <span className="kpi-label">{copy.resultsPage.valWorstErr}</span>
                        </div>
                      </div>
                      <p className="limits">{research.validation.singleGpu.e4Summary.worstCase}</p>
                    </section>

                    <section className="card">
                      <div className="card-head">
                        <h3>{copy.resultsPage.valDualTitle}</h3>
                        <span className="source-tag">{research.validation.dualGpu.source}</span>
                      </div>
                      <div className="grid-two">
                        <div className="kpi-tile">
                          <span className="kpi-value">{research.validation.dualGpu.meanAbsJctErrPct}%</span>
                          <span className="kpi-label">{copy.resultsPage.valJctErr}</span>
                        </div>
                        <div className="kpi-tile">
                          <span className="kpi-value">{research.validation.dualGpu.meanAbsMakespanErrPct}%</span>
                          <span className="kpi-label">{copy.resultsPage.valMkErr}</span>
                        </div>
                      </div>
                      <p>{research.validation.dualGpu.rankingAgreement}</p>
                      <p className="text-muted">{research.validation.dualGpu.backfillHeadDelayGap}</p>
                      <p className="limits">{research.validation.dualGpu.e6GpuImbalance}</p>
                    </section>
                  </div>

                  <section className="card">
                    <h3>{copy.resultsPage.valScalingTitle}</h3>
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th scope="col">{copy.resultsPage.colModel}</th>
                            <th scope="col" className="num">{copy.resultsPage.colBatch}</th>
                            <th scope="col" className="num">{copy.resultsPage.colGpuOne}</th>
                            <th scope="col" className="num">{copy.resultsPage.colGpuTwo}</th>
                            <th scope="col" className="num">{copy.resultsPage.colSpeedup}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {research.validation.dualGpu.e7Scaling.map((row) => (
                            <tr key={`${row.model}-${row.batch}`}>
                              <td>{row.model}</td>
                              <td className="num">{row.batch}</td>
                              <td className="num">{row.gpu1Ms}</td>
                              <td className="num">{row.gpu2Ms}</td>
                              <td className="num">{row.speedup}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                </div>
              )}

              {tab === "claims" && (
                <div key={tab} className="stack subtab-panel-enter">
                  <div className="card-head">
                    <span className="source-tag">{research.claims.source}</span>
                  </div>
                  <div className="grid-two">
                    <section className="card card-highlight">
                      <h3 className="row">
                        <CheckCircle2 aria-hidden="true" className="btn-icon" />
                        {copy.resultsPage.claimsCanTitle}
                      </h3>
                      <div className="stack">
                        {research.claims.canClaim.map((c, i) => (
                          <p key={i}>{c}</p>
                        ))}
                      </div>
                    </section>

                    <section className="card card-note">
                      <h3 className="row">
                        <XCircle aria-hidden="true" className="btn-icon" />
                        <AlertTriangle aria-hidden="true" className="btn-icon" />
                        {copy.resultsPage.claimsCannotTitle}
                      </h3>
                      <div className="stack">
                        {research.claims.cannotClaim.map((c, i) => (
                          <p key={i}>{c}</p>
                        ))}
                      </div>
                    </section>
                  </div>
                </div>
              )}
            </section>
          </>
        )}
      </SkeletonHandoff>
    </CosmicShell>
  );
}
