import { useMemo, useState } from "react";
import { BookOpen, Layers, Search, ShieldAlert } from "lucide-react";
import { CosmicShell, useTitle } from "../components";
import { GlideTabs, LiquidHeartButton } from "../components/interactions";
import copy from "../data/copy.json";
import industry from "../data/industry.json";

export default function Industry() {
  const [group, setGroup] = useState("all");
  const [query, setQuery] = useState("");

  useTitle(copy.industryPage.docTitle);

  const groups = useMemo(() => {
    const unique = Array.from(new Set(industry.papers.map((p) => p.group)));
    return [{ id: "all", label: copy.industryPage.allGroupsLabel }, ...unique.map((g) => ({ id: g, label: g }))];
  }, []);

  const filteredPapers = useMemo(() => {
    const q = query.trim().toLowerCase();
    return industry.papers.filter((p) => {
      const matchGroup = group === "all" || p.group === group;
      const matchQuery =
        !q ||
        p.id.toLowerCase().includes(q) ||
        p.name.toLowerCase().includes(q) ||
        p.finding.toLowerCase().includes(q) ||
        p.venue.toLowerCase().includes(q);
      return matchGroup && matchQuery;
    });
  }, [group, query]);

  return (
    <CosmicShell>
      <section className="page-hero reveal-stagger" aria-labelledby="industry-title">
        <div className="card-head">
          <span className="hero-eyebrow">
            <span className="eyebrow-dot" aria-hidden="true" />
            {copy.industryPage.eyebrow}
          </span>
          <span className="source-tag">{industry.surveyMeta.breakdown}</span>
        </div>
        <h1 id="industry-title" className="hero-title">
          {copy.industryPage.title}
        </h1>
        <p className="hero-lead">{copy.industryPage.lead}</p>
        <div className="hero-callout">{industry.surveyMeta.industryGapNote}</div>
      </section>

      <section className="industry-grid" aria-label={copy.industryPage.title}>
        {industry.industrySystems.map((sys) => (
          <article key={sys.id} className="card industry-card reveal-stagger">
            <header className="industry-header">
              <div className="industry-title-group">
                <h2 className="row">
                  <Layers aria-hidden="true" className="btn-icon" />
                  <span>{sys.name}</span>
                </h2>
                <span className="industry-status-pill">{sys.status}</span>
              </div>
              <LiquidHeartButton itemId={`industry-${sys.id}`} label={sys.name} />
            </header>

            <div className="industry-section">
              <h3 className="industry-subheading">{copy.industryPage.realSystemHeading}</h3>
              <p>{sys.realSystem}</p>
            </div>

            <div className="industry-section">
              <h3 className="industry-subheading">{copy.industryPage.projectModelHeading}</h3>
              <p className="text-muted">{sys.projectModel}</p>
            </div>

            <hr className="industry-divider" />

            <ul className="gap-list">
              {sys.differences.map((d, i) => (
                <li key={i}>{d}</li>
              ))}
            </ul>

            <footer className="cite-footer">{sys.sources}</footer>
          </article>
        ))}
      </section>

      <section className="section-block reveal-stagger" aria-labelledby="gaps-heading">
        <div className="card-head">
          <h2 id="gaps-heading" className="row">
            <ShieldAlert aria-hidden="true" className="btn-icon" />
            <span>{copy.industryPage.gapsTitle}</span>
          </h2>
          <span className="source-tag">{industry.surveyMeta.date}</span>
        </div>
        <div className="grid-three">
          {industry.projectGaps.map((g) => (
            <article key={g.id} className="card">
              <div className="card-head">
                <span className="source-tag">{g.id}</span>
              </div>
              <h3>{g.title}</h3>
              <p className="text-muted">{g.detail}</p>
            </article>
          ))}
        </div>
      </section>

      <section className="section-block reveal-stagger" aria-labelledby="papers-heading">
        <div className="stack">
          <div className="card-head">
            <h2 id="papers-heading" className="row">
              <BookOpen aria-hidden="true" className="btn-icon" />
              <span>{copy.industryPage.papersTitle}</span>
            </h2>
            <label className="field industry-search-field">
              <span className="industry-search-shell">
                <Search aria-hidden="true" className="btn-icon industry-search-icon" />
                <input
                  type="search"
                  value={query}
                  placeholder={copy.industryPage.searchPlaceholder}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </span>
            </label>
          </div>

          <GlideTabs items={groups} activeId={group} onSelect={setGroup} ariaLabel={copy.industryPage.papersTitle} />
        </div>

        {filteredPapers.length ? (
          <div className="grid-two">
            {filteredPapers.map((p) => (
              <article key={p.id} className="card industry-card reveal-stagger">
                <header className="industry-header">
                  <div className="industry-title-group">
                    <span className="source-tag">
                      {p.id} · {p.venue} · {p.year}
                    </span>
                    <h3>{p.name}</h3>
                  </div>
                  <LiquidHeartButton itemId={`paper-${p.id}`} label={p.name} />
                </header>
                <p className="text-muted">{p.authors}</p>
                <p>{p.finding}</p>
                <hr className="industry-divider" />
                <p className="text-muted">{p.gap}</p>
              </article>
            ))}
          </div>
        ) : (
          <p className="text-muted">{copy.interactions.searchEmpty}</p>
        )}
      </section>
    </CosmicShell>
  );
}
