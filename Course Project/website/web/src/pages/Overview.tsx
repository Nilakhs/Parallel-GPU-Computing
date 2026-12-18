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
            <section className="hero-stage reveal-stagger" aria-labelledby="hero-heading">
              <div className="hero-stage-grid">
                <div className="stack hero-copy-col">
                  <span className="hero-eyebrow hero-eyebrow-pill">
                    <Sparkles aria-hidden="true" className="btn-icon" />
                    {copy.overview.eyebrow}
                  </span>
                  <h1 id="hero-heading" className="hero-title hero-display">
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
                <div className="featured-glass">
                  <OrbitalTelemetryCard home={home} schedulers={schedulers} />
                </div>
              </div>
            </section>

            <div className="cosmic-ticker" aria-hidden="true">
              <div className="cosmic-ticker-track">
                {[...copy.overview.tickerItems, ...copy.overview.tickerItems].map((entry, idx) => (
                  <span key={idx} className="cosmic-ticker-item">
                    <span className="eyebrow-dot" />
                    <span>{entry}</span>
                  </span>
                ))}
              </div>
            </div>

            <section className="editorial-band reveal-stagger stack" aria-labelledby="snapshot-heading">
              <header className="card-head">
                <div className="stack">
                  <span className="module-index">{copy.overview.snapshotCode}</span>
                  <h2 id="snapshot-heading">{copy.overview.snapshotTitle}</h2>
                  <p className="text-muted">{copy.overview.snapshotLead}</p>
                </div>
                <LiquidHeartButton itemId="overview-snapshot" label={copy.overview.snapshotTitle} />
              </header>
              <div className="grid-three">
                {home.cards.map((c) => (
                  <div key={c.key} className="reveal-stagger">
                    <Card card={c} />
                  </div>
                ))}
              </div>
            </section>

            <section className="editorial-band section-block reveal-stagger stack" aria-labelledby="modules-heading">
              <div className="stack">
                <span className="module-index">{copy.overview.modulesCode}</span>
                <h2 id="modules-heading">{copy.overview.sectionsTitle}</h2>
                <p className="text-muted">{copy.overview.sectionsLead}</p>
              </div>
              <div className="grid-two">
                {copy.overview.cards.map((item) => (
                  <article key={item.to} className="card module-card handoff-reveal reveal-stagger">
                    <div className="card-head">
                      <span className="module-index">{item.index}</span>
                      <span className="source-tag">{item.badge}</span>
                    </div>
                    <h3>{item.title}</h3>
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
