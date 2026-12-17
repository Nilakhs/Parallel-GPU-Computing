import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, Cpu, Play, Sparkles } from "lucide-react";
import { getHome, getSchedulers } from "../api";
import { Card, CosmicShell, useTitle } from "../components";
import { OrbitalTelemetryCard } from "../components/AnimatedCharts";
import { LiquidHeartButton, MagneticButton, SkeletonHandoff } from "../components/interactions";
import copy from "../data/copy.json";
import type { Home, SchedulersResponse } from "../types";

export default function Overview() {
  const [home, setHome] = useState<Home | null>(null);
  const [schedulers, setSchedulers] = useState<SchedulersResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    getHome().then(
      (res) => {
        if (!cancelled) setHome(res);
      },
      (e: Error) => {
        if (!cancelled) setError(e.message);
      },
    );
    getSchedulers(false).then(
      (res) => {
        if (!cancelled) setSchedulers(res);
      },
      () => {
        if (!cancelled) setSchedulers(null);
      },
    );
    return () => {
      cancelled = true;
    };
  }, []);

  useTitle(home?.doc_title);

  return (
    <CosmicShell>
      <SkeletonHandoff loading={!home && !error} error={error}>
        {home && (
          <>
            <section className="page-hero reveal-stagger" aria-labelledby="hero-heading">
              <div className="grid-two">
                <div className="stack">
                  <span className="hero-eyebrow">
                    <Sparkles aria-hidden="true" className="btn-icon" />
                    {copy.overview.eyebrow}
                  </span>
                  <h1 id="hero-heading" className="hero-title">
                    {home.title}
                  </h1>
                  <p className="hero-lead">{home.problem.text}</p>
                  <div className="hero-actions">
                    <MagneticButton to="/policies" className="btn-primary">
                      <Play aria-hidden="true" className="btn-icon" />
                      {copy.overview.ctaPolicies}
                    </MagneticButton>
                    <MagneticButton to="/simulator">
                      <Cpu aria-hidden="true" className="btn-icon" />
                      {copy.overview.ctaSimulator}
                    </MagneticButton>
                    <Link to="/results" className="btn">
                      {copy.overview.ctaResults}
                      <ArrowRight aria-hidden="true" className="btn-icon" />
                    </Link>
                  </div>
                </div>
                <OrbitalTelemetryCard home={home} schedulers={schedulers} />
              </div>
            </section>

            <section className="card module-card reveal-stagger" aria-labelledby="snapshot-heading">
              <header className="card-head">
                <div>
                  <h2 id="snapshot-heading">{copy.overview.snapshotTitle}</h2>
                  <p className="text-muted">{copy.overview.snapshotLead}</p>
                </div>
                <LiquidHeartButton itemId="overview-snapshot" label={copy.overview.snapshotTitle} />
              </header>
              <div className="grid-three">
                {home.cards.map((c) => (
                  <div key={c.key} className="module-card reveal-stagger">
                    <Card card={c} />
                  </div>
                ))}
              </div>
            </section>

            <section className="section-block reveal-stagger stack" aria-labelledby="modules-heading">
              <div>
                <h2 id="modules-heading">{copy.overview.sectionsTitle}</h2>
                <p className="text-muted">{copy.overview.sectionsLead}</p>
              </div>
              <div className="grid-two">
                {copy.overview.cards.map((item) => (
                  <article key={item.to} className="card module-card handoff-reveal reveal-stagger">
                    <div className="card-head">
                      <h3>{item.title}</h3>
                      <span className="source-tag">{item.badge}</span>
                    </div>
                    <p className="text-muted">{item.text}</p>
                    <div className="row">
                      <Link to={item.to} className="btn">
                        <span>{item.cta}</span>
                        <ArrowRight aria-hidden="true" className="btn-icon" />
                      </Link>
                    </div>
                  </article>
                ))}
              </div>
            </section>
          </>
        )}
      </SkeletonHandoff>
    </CosmicShell>
  );
}
