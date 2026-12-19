import { useEffect, useMemo, useState } from "react";
import { GitCompare } from "lucide-react";
import { comparePolicies, getSchedulers } from "../api";
import { Card, CosmicShell, DataTable, Label, useTitle } from "../components";
import { MultiPolicyComparePlayer, PolicyStepPlayer } from "../components/PolicyTimeline";
import { GlideTabs, LiquidHeartButton, ProgressActionButton, SkeletonHandoff } from "../components/interactions";
import copy from "../data/copy.json";
import type { AnimationData, SchedulersResponse } from "../types";

export default function Policies() {
  const [upper, setUpper] = useState(false);
  const [data, setData] = useState<SchedulersResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState("fifo");

  const [cmpA, setCmpA] = useState("fifo");
  const [cmpB, setCmpB] = useState("pbf");
  const [cmpAnim, setCmpAnim] = useState<AnimationData | null>(null);
  const [cmpBusy, setCmpBusy] = useState(false);
  const [cmpError, setCmpError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setError(null);
    getSchedulers(upper).then(
      (res) => {
        if (!cancelled) setData(res);
      },
      (e: Error) => {
        if (!cancelled) setError(e.message);
      },
    );
    return () => {
      cancelled = true;
    };
  }, [upper]);

  useEffect(() => {
    if (activeTab !== "compare") return;
    let cancelled = false;
    setCmpBusy(true);
    setCmpError(null);
    comparePolicies(cmpA, cmpB)
      .then(
        (res) => {
          if (!cancelled) setCmpAnim(res);
        },
        (e: Error) => {
          if (!cancelled) setCmpError(e.message);
        },
      )
      .finally(() => {
        if (!cancelled) setCmpBusy(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeTab, cmpA, cmpB]);

  useTitle(data?.doc_title);

  const glideItems = useMemo(() => {
    if (!data) return [];
    const base = data.tabs.map((t) => ({
      id: t.id,
      label: t.name,
      dotClass: `policy-dot-${t.id.replace("_", "-")}`,
    }));
    return [...base, { id: "compare", label: data.compare.name }];
  }, [data]);

  const currentPolicy = data?.tabs.find((t) => t.id === activeTab);

  return (
    <CosmicShell>
      <SkeletonHandoff loading={!data && !error} error={error}>
        {data && (
          <>
            <section className="page-hero" aria-labelledby="policies-heading">
              <div className="card-head">
                <span className="hero-eyebrow">
                  <span className="eyebrow-dot" aria-hidden="true" />
                  {copy.policiesPage.eyebrow}
                </span>
                <Label label={data.example.label!} />
              </div>
              <h1 id="policies-heading" className="hero-title">
                {data.title}
              </h1>
              <p className="hero-lead">{copy.policiesPage.lead}</p>
              <label className="row">
                <input
                  type="checkbox"
                  checked={upper}
                  onChange={(e) => setUpper(e.target.checked)}
                />
                <span>{data.toggle}</span>
              </label>
            </section>

            <section className="card reveal-stagger" aria-label={data.title}>
              <GlideTabs
                items={glideItems}
                activeId={activeTab}
                onSelect={setActiveTab}
                ariaLabel={data.title}
              />

              {activeTab !== "compare" && currentPolicy && (
                <div key={activeTab} className="timeline-stage reveal-stagger subtab-panel-enter">
                  <div className="card-head">
                    <div>
                      <h2 className="row">
                        <span
                          className={`policy-dot policy-dot-${currentPolicy.id.replace("_", "-")}`}
                          aria-hidden="true"
                        />
                        {currentPolicy.name}
                      </h2>
                      <p className="rule">{currentPolicy.rule}</p>
                    </div>
                    <div className="row">
                      <Label label={currentPolicy.label} />
                      <LiquidHeartButton itemId={`policy-${currentPolicy.id}`} label={currentPolicy.name} />
                    </div>
                  </div>

                  <p className="text-muted">{currentPolicy.runtime}</p>
                  {currentPolicy.notes.map((n, idx) => (
                    <p key={idx} className="limits">
                      {n}
                    </p>
                  ))}

                  <PolicyStepPlayer
                    animation={currentPolicy.animation}
                    policyId={currentPolicy.id}
                    policyName={currentPolicy.name}
                  />

                  {currentPolicy.animation.tables.map((tbl) => (
                    <DataTable key={tbl.title} table={tbl.table} caption={tbl.title} />
                  ))}
                </div>
              )}

              {activeTab === "compare" && (
                <div key={activeTab} className="timeline-stage reveal-stagger subtab-panel-enter">
                  <div className="card-head">
                    <div>
                      <h2>{copy.policiesPage.compareTitle}</h2>
                      <p className="text-muted">{copy.policiesPage.compareLead}</p>
                    </div>
                    <Label label={data.compare.label} />
                  </div>

                  <div className="row">
                    <label className="field">
                      {data.compare.first}
                      <select value={cmpA} onChange={(e) => setCmpA(e.target.value)}>
                        {data.compare.policies.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="field">
                      {data.compare.second}
                      <select value={cmpB} onChange={(e) => setCmpB(e.target.value)}>
                        {data.compare.policies.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </label>
                    <ProgressActionButton
                      busy={cmpBusy}
                      label={data.compare.name}
                      icon={<GitCompare aria-hidden="true" className="btn-icon" />}
                      onClick={() => {
                        setCmpError(null);
                        setCmpBusy(true);
                        comparePolicies(cmpA, cmpB)
                          .then(setCmpAnim, (e: Error) => setCmpError(e.message))
                          .finally(() => setCmpBusy(false));
                      }}
                    />
                  </div>

                  <p className="text-muted">{data.compare.runtime}</p>

                  <SkeletonHandoff loading={cmpBusy && !cmpAnim} error={cmpError}>
                    {cmpAnim && (
                      <div className="timeline-stage">
                        <MultiPolicyComparePlayer
                          animation={cmpAnim}
                          policies={[
                            data.compare.policies.find((p) => p.id === cmpA) ?? { id: cmpA, name: cmpA },
                            data.compare.policies.find((p) => p.id === cmpB) ?? { id: cmpB, name: cmpB },
                          ]}
                        />
                        <div className="grid-two">
                          {cmpAnim.tables.map((t, idx) => (
                            <DataTable key={`${t.title}-${idx}`} table={t.table} caption={t.title} />
                          ))}
                        </div>
                      </div>
                    )}
                  </SkeletonHandoff>
                </div>
              )}
            </section>

            <section className="grid-two reveal-stagger" aria-label={copy.policiesPage.exampleTitle}>
              <Card card={data.example} />
              <div className="stack">
                {data.cards.map((c) => (
                  <Card key={c.key} card={c} />
                ))}
                <p className="limits">{copy.policiesPage.identicalNote}</p>
              </div>
            </section>
          </>
        )}
      </SkeletonHandoff>
    </CosmicShell>
  );
}
