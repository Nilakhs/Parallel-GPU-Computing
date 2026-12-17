import { useEffect, useRef } from "react";
import canvasCfg from "../data/canvas.json";

type Star = {
  x: number;
  y: number;
  r: number;
  depth: number;
  alpha: number;
  phase: number;
  speed: number;
  rgb: string;
  flare: boolean;
};

type ProjectedStar = {
  sx: number;
  sy: number;
  a: number;
};

type Meteor = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  len: number;
  life: number;
  maxLife: number;
};

type PlanetSpec = {
  orbitRatio: number;
  radius: number;
  speed: number;
  startAngle: number;
  rgb: string;
  hasRing?: boolean;
  hasMoon?: boolean;
};

const STAR_COUNT = 180;
const TWO_PI = Math.PI * 2;
const DIV_MS = 1000;
const ORBIT_TILT = -0.24;
const ORBIT_ASPECT = 0.43;

const PLANETS: PlanetSpec[] = [
  { orbitRatio: 0.24, radius: 4.1, speed: 0.24, startAngle: 0.65, rgb: canvasCfg.planetAmberRgb },
  { orbitRatio: 0.40, radius: 6.0, speed: 0.145, startAngle: 2.35, rgb: canvasCfg.planetBlueRgb, hasMoon: true },
  { orbitRatio: 0.56, radius: 4.9, speed: 0.095, startAngle: 4.15, rgb: canvasCfg.planetMarsRgb },
  { orbitRatio: 0.76, radius: 8.2, speed: 0.056, startAngle: 5.5, rgb: canvasCfg.planetSaturnRgb, hasRing: true },
  { orbitRatio: 0.98, radius: 5.8, speed: 0.034, startAngle: 1.45, rgb: canvasCfg.planetNeptuneRgb },
];

function rgbaFrom(rgb: string, alpha: number) {
  return ["rgba(", rgb, ",", alpha.toFixed(3), ")"].join("");
}

function drawNebulae(ctx: CanvasRenderingContext2D, width: number, height: number) {
  const dim = Math.max(width, height);
  const clouds = [
    { x: width * 0.16, y: height * 0.18, r: dim * 0.50, rgb: canvasCfg.nebulaIndigoRgb, a: 0.21 },
    { x: width * 0.78, y: height * 0.28, r: dim * 0.48, rgb: canvasCfg.nebulaVioletRgb, a: 0.19 },
    { x: width * 0.50, y: height * 0.86, r: dim * 0.48, rgb: canvasCfg.nebulaTealRgb, a: 0.15 },
    { x: width * 0.34, y: height * 0.48, r: dim * 0.38, rgb: canvasCfg.nebulaMagentaRgb, a: 0.10 },
  ];

  for (const c of clouds) {
    const grad = ctx.createRadialGradient(c.x, c.y, 0, c.x, c.y, c.r);
    grad.addColorStop(0, rgbaFrom(c.rgb, c.a));
    grad.addColorStop(0.5, rgbaFrom(c.rgb, c.a * 0.42));
    grad.addColorStop(1, canvasCfg.transparentRgba);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
  }
}

function drawConstellations(
  ctx: CanvasRenderingContext2D,
  nodes: ProjectedStar[],
  width: number,
  height: number,
) {
  const maxDist = Math.max(96, Math.min(180, Math.min(width, height) * 0.18));
  const maxDistSq = maxDist * maxDist;

  ctx.lineWidth = 0.85;
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    let links = 0;
    for (let j = i + 1; j < nodes.length && links < 2; j++) {
      const b = nodes[j];
      const dx = b.sx - a.sx;
      const dy = b.sy - a.sy;
      const dSq = dx * dx + dy * dy;
      if (dSq > 160 && dSq <= maxDistSq) {
        const dist = Math.sqrt(dSq);
        const fade = 1 - dist / maxDist;
        const alpha = (0.08 + 0.14 * fade) * Math.min(a.a, b.a);
        ctx.strokeStyle = rgbaFrom(canvasCfg.constellationRgb, alpha);
        ctx.beginPath();
        ctx.moveTo(a.sx, a.sy);
        ctx.lineTo(b.sx, b.sy);
        ctx.stroke();
        links++;
      }
    }
  }
}

function drawStarfield(
  ctx: CanvasRenderingContext2D,
  stars: Star[],
  width: number,
  height: number,
  now: number,
  dt: number,
  scrollY: number,
  animated: boolean,
) {
  const layerThreeNodes: ProjectedStar[] = [];

  for (const s of stars) {
    if (animated) {
      s.y -= s.speed * dt * 0.12;
      if (s.y < -0.02) s.y = 1.02;
    }

    const parallaxShift = ((scrollY * 0.015 * s.depth) / Math.max(height, 1)) % 1.04;
    let syNorm = s.y - parallaxShift;
    while (syNorm < -0.02) syNorm += 1.04;
    while (syNorm > 1.02) syNorm -= 1.04;

    const sx = s.x * width;
    const sy = syNorm * height;
    const twinkle = animated ? 0.72 + 0.28 * Math.sin(now * 0.0018 * s.depth + s.phase) : 0.9;
    const a = Math.min(0.95, Math.max(0.35, s.alpha * twinkle));

    if (s.depth === 3) {
      layerThreeNodes.push({ sx, sy, a });
    }

    if (s.depth >= 2 && a > 0.62) {
      const haloR = s.r * (s.depth === 3 ? 4.4 : 3.0);
      const halo = ctx.createRadialGradient(sx, sy, 0, sx, sy, haloR);
      halo.addColorStop(0, rgbaFrom(s.rgb, a * (s.depth === 3 ? 0.42 : 0.22)));
      halo.addColorStop(1, canvasCfg.transparentRgba);
      ctx.fillStyle = halo;
      ctx.beginPath();
      ctx.arc(sx, sy, haloR, 0, TWO_PI);
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(sx, sy, s.r, 0, TWO_PI);
    ctx.fillStyle = rgbaFrom(s.rgb, a);
    ctx.fill();

    if (s.flare && a > 0.65) {
      const arm = s.r * 3.8;
      ctx.strokeStyle = rgbaFrom(s.rgb, a * 0.56);
      ctx.lineWidth = 0.85;
      ctx.beginPath();
      ctx.moveTo(sx - arm, sy);
      ctx.lineTo(sx + arm, sy);
      ctx.moveTo(sx, sy - arm);
      ctx.lineTo(sx, sy + arm);
      ctx.stroke();
    }
  }

  drawConstellations(ctx, layerThreeNodes, width, height);
}

function drawPlanetSphere(
  ctx: CanvasRenderingContext2D,
  px: number,
  py: number,
  r: number,
  rgb: string,
  cx: number,
  cy: number,
) {
  const dx = cx - px;
  const dy = cy - py;
  const dist = Math.hypot(dx, dy) || 1;
  const lx = px + (dx / dist) * (r * 0.42);
  const ly = py + (dy / dist) * (r * 0.42);

  const glow = ctx.createRadialGradient(px, py, r * 0.45, px, py, r * 2.8);
  glow.addColorStop(0, rgbaFrom(rgb, 0.34));
  glow.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(px, py, r * 2.8, 0, TWO_PI);
  ctx.fill();

  const body = ctx.createRadialGradient(lx, ly, r * 0.14, px, py, r * 1.15);
  body.addColorStop(0, rgbaFrom(canvasCfg.starIvoryRgb, 0.96));
  body.addColorStop(0.38, rgbaFrom(rgb, 0.96));
  body.addColorStop(1, rgbaFrom(canvasCfg.planetShadowRgb, 0.96));
  ctx.fillStyle = body;
  ctx.beginPath();
  ctx.arc(px, py, r, 0, TWO_PI);
  ctx.fill();

  ctx.strokeStyle = rgbaFrom(rgb, 0.45);
  ctx.lineWidth = 0.8;
  ctx.stroke();
}

function drawSun(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  scale: number,
  elapsedSec: number,
  animated: boolean,
) {
  const pulse = animated ? 0.5 + 0.5 * Math.sin(elapsedSec * 1.65) : 0.6;
  const coronaR = Math.max(64, scale * 0.32) * (0.95 + pulse * 0.08);
  const haloR = Math.max(32, scale * 0.16);
  const coreR = Math.max(12.5, scale * 0.056);

  const corona = ctx.createRadialGradient(cx, cy, coreR * 0.4, cx, cy, coronaR);
  corona.addColorStop(0, rgbaFrom(canvasCfg.sunHaloRgb, 0.38));
  corona.addColorStop(0.42, rgbaFrom(canvasCfg.sunCyanCoronaRgb, 0.18));
  corona.addColorStop(0.72, rgbaFrom(canvasCfg.sunCoronaRgb, 0.10));
  corona.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = corona;
  ctx.beginPath();
  ctx.arc(cx, cy, coronaR, 0, TWO_PI);
  ctx.fill();

  const innerRingR = coreR * (1.72 + pulse * 0.32);
  ctx.strokeStyle = rgbaFrom(canvasCfg.sunRingRgb, 0.38 - pulse * 0.12);
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(cx, cy, innerRingR, 0, TWO_PI);
  ctx.stroke();

  const outerRingR = coreR * (2.55 + (1 - pulse) * 0.42);
  ctx.strokeStyle = rgbaFrom(canvasCfg.sunCyanCoronaRgb, 0.28);
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.arc(cx, cy, outerRingR, 0, TWO_PI);
  ctx.stroke();

  const halo = ctx.createRadialGradient(cx, cy, 0, cx, cy, haloR);
  halo.addColorStop(0, rgbaFrom(canvasCfg.sunCoreRgb, 0.92));
  halo.addColorStop(0.42, rgbaFrom(canvasCfg.sunHaloRgb, 0.54));
  halo.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, haloR, 0, TWO_PI);
  ctx.fill();

  ctx.fillStyle = rgbaFrom(canvasCfg.sunCoreRgb, 0.96);
  ctx.beginPath();
  ctx.arc(cx, cy, coreR, 0, TWO_PI);
  ctx.fill();
}

function drawSaturnRings(
  ctx: CanvasRenderingContext2D,
  px: number,
  py: number,
  r: number,
  startAngle: number,
  endAngle: number,
  front: boolean,
) {
  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(-0.36);

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 2.45, r * 0.72, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetRingGlowRgb, front ? 0.42 : 0.28);
  ctx.lineWidth = 1.4;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 2.05, r * 0.58, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetRingRgb, front ? 0.85 : 0.62);
  ctx.lineWidth = 2.4;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 1.62, r * 0.45, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetSaturnRgb, front ? 0.68 : 0.48);
  ctx.lineWidth = 1.3;
  ctx.stroke();

  ctx.restore();
}

function drawSolarSystem(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  elapsedSec: number,
  animated: boolean,
) {
  const cx = width * 0.78;
  const cy = height * 0.30;
  const baseRadius = Math.max(150, Math.min(355, Math.min(width, height) * 0.37));
  const cosT = Math.cos(ORBIT_TILT);
  const sinT = Math.sin(ORBIT_TILT);

  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(ORBIT_TILT);
  for (let i = 0; i < PLANETS.length; i++) {
    const rx = baseRadius * PLANETS[i].orbitRatio;
    const ry = rx * ORBIT_ASPECT;
    ctx.beginPath();
    ctx.ellipse(0, 0, rx, ry, 0, 0, TWO_PI);
    ctx.strokeStyle = rgbaFrom(canvasCfg.orbitRgb, 0.28 - i * 0.022);
    ctx.lineWidth = 1.15;
    ctx.stroke();
  }
  ctx.restore();

  const bodies = PLANETS.map((p) => {
    const angle = p.startAngle + elapsedSec * p.speed;
    const rx = baseRadius * p.orbitRatio;
    const ry = rx * ORBIT_ASPECT;
    const lx = rx * Math.cos(angle);
    const ly = ry * Math.sin(angle);
    const px = cx + lx * cosT - ly * sinT;
    const py = cy + lx * sinT + ly * cosT;
    return { spec: p, px, py, depthY: ly };
  });

  const behind = bodies.filter((b) => b.depthY < 0).sort((a, b) => a.depthY - b.depthY);
  const ahead = bodies.filter((b) => b.depthY >= 0).sort((a, b) => a.depthY - b.depthY);

  const renderBody = (b: (typeof bodies)[number]) => {
    const { spec, px, py } = b;
    const r = spec.radius * Math.max(0.82, Math.min(1.18, baseRadius / 245));

    if (spec.hasRing) {
      drawSaturnRings(ctx, px, py, r, Math.PI, TWO_PI, false);
    }

    drawPlanetSphere(ctx, px, py, r, spec.rgb, cx, cy);

    if (spec.hasRing) {
      drawSaturnRings(ctx, px, py, r, 0, Math.PI, true);
    }

    if (spec.hasMoon) {
      const moonAngle = elapsedSec * 0.85 + 1.1;
      const moonOrbit = r * 2.4;
      const mx = px + Math.cos(moonAngle) * moonOrbit;
      const my = py + Math.sin(moonAngle) * (moonOrbit * 0.54);

      ctx.beginPath();
      ctx.ellipse(px, py, moonOrbit, moonOrbit * 0.54, 0, 0, TWO_PI);
      ctx.strokeStyle = rgbaFrom(canvasCfg.orbitRgb, 0.24);
      ctx.lineWidth = 0.85;
      ctx.stroke();

      ctx.fillStyle = rgbaFrom(canvasCfg.moonRgb, 0.96);
      ctx.beginPath();
      ctx.arc(mx, my, Math.max(1.8, r * 0.32), 0, TWO_PI);
      ctx.fill();
    }
  };

  for (const b of behind) renderBody(b);
  drawSun(ctx, cx, cy, baseRadius, elapsedSec, animated);
  for (const b of ahead) renderBody(b);
}

function drawMeteors(
  ctx: CanvasRenderingContext2D,
  meteors: Meteor[],
  dt: number,
) {
  for (let i = meteors.length - 1; i >= 0; i--) {
    const m = meteors[i];
    m.life += dt;
    m.x += m.vx * dt;
    m.y += m.vy * dt;
    const p = m.life / m.maxLife;
    if (p >= 1) {
      meteors.splice(i, 1);
      continue;
    }
    const opacity = Math.sin(p * Math.PI);
    const norm = Math.hypot(m.vx, m.vy) || 1;
    const tx = m.x - (m.vx / norm) * m.len;
    const ty = m.y - (m.vy / norm) * m.len;

    const trailAura = ctx.createLinearGradient(tx, ty, m.x, m.y);
    trailAura.addColorStop(0, canvasCfg.meteorTailRgba);
    trailAura.addColorStop(0.45, rgbaFrom(canvasCfg.meteorVioletRgb, 0.28 * opacity));
    trailAura.addColorStop(0.86, rgbaFrom(canvasCfg.meteorCyanRgb, 0.55 * opacity));
    trailAura.addColorStop(1, rgbaFrom(canvasCfg.meteorHeadRgb, 0.72 * opacity));

    ctx.strokeStyle = trailAura;
    ctx.lineWidth = 5.4;
    ctx.lineCap = canvasCfg.lineCapRound as CanvasLineCap;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(m.x, m.y);
    ctx.stroke();

    const grad = ctx.createLinearGradient(tx, ty, m.x, m.y);
    grad.addColorStop(0, canvasCfg.meteorTailRgba);
    grad.addColorStop(0.38, rgbaFrom(canvasCfg.meteorVioletRgb, 0.45 * opacity));
    grad.addColorStop(0.68, rgbaFrom(canvasCfg.meteorMidRgb, 0.68 * opacity));
    grad.addColorStop(0.88, rgbaFrom(canvasCfg.meteorCyanRgb, 0.94 * opacity));
    grad.addColorStop(1, rgbaFrom(canvasCfg.meteorHeadRgb, opacity));

    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(m.x, m.y);
    ctx.stroke();

    const headGlow = ctx.createRadialGradient(m.x, m.y, 0, m.x, m.y, 11.5);
    headGlow.addColorStop(0, rgbaFrom(canvasCfg.meteorHeadRgb, opacity));
    headGlow.addColorStop(0.35, rgbaFrom(canvasCfg.meteorCyanRgb, 0.68 * opacity));
    headGlow.addColorStop(0.7, rgbaFrom(canvasCfg.meteorVioletRgb, 0.28 * opacity));
    headGlow.addColorStop(1, canvasCfg.transparentRgba);
    ctx.fillStyle = headGlow;
    ctx.beginPath();
    ctx.arc(m.x, m.y, 11.5, 0, TWO_PI);
    ctx.fill();

    ctx.fillStyle = rgbaFrom(canvasCfg.meteorHeadRgb, opacity);
    ctx.beginPath();
    ctx.arc(m.x, m.y, 2.3, 0, TWO_PI);
    ctx.fill();

    const flareArm = 6.5 * opacity;
    ctx.strokeStyle = rgbaFrom(canvasCfg.meteorHeadRgb, 0.85 * opacity);
    ctx.lineWidth = 1.0;
    ctx.beginPath();
    ctx.moveTo(m.x - flareArm, m.y);
    ctx.lineTo(m.x + flareArm, m.y);
    ctx.moveTo(m.x, m.y - flareArm);
    ctx.lineTo(m.x, m.y + flareArm);
    ctx.stroke();
  }
}

export function CosmicBackground() {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext(canvasCfg.context) as CanvasRenderingContext2D | null;
    if (!ctx) return;

    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches ?? false;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = 0;

    const starPalette = [canvasCfg.starIvoryRgb, canvasCfg.starBlueRgb, canvasCfg.starGoldRgb, canvasCfg.cyanStarRgb];

    const stars: Star[] = Array.from({ length: STAR_COUNT }, (_, i) => {
      const layer = i % 3;
      const rgb = layer === 2 && i % 4 === 0 ? canvasCfg.cyanStarRgb : starPalette[i % 3];
      return {
        x: Math.random(),
        y: Math.random(),
        r: layer === 0 ? 0.85 : layer === 1 ? 1.35 : 1.95,
        depth: layer + 1,
        alpha: 0.36 + layer * 0.22 + Math.random() * 0.16,
        phase: Math.random() * TWO_PI,
        speed: 0.008 + layer * 0.006,
        rgb,
        flare: layer === 2 && i % 5 === 0,
      };
    });

    const meteors: Meteor[] = [];
    const startedAt = performance.now();
    let nextMeteorAt = startedAt + 550 + Math.random() * 650;

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.floor(width * dpr));
      canvas.height = Math.max(1, Math.floor(height * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const renderScene = (now: number, dt: number, animated: boolean) => {
      ctx.clearRect(0, 0, width, height);
      drawNebulae(ctx, width, height);
      drawStarfield(ctx, stars, width, height, now, dt, window.scrollY || 0, animated);
      drawSolarSystem(ctx, width, height, animated ? (now - startedAt) / DIV_MS : 0, animated);
    };

    resize();
    window.addEventListener("resize", resize);

    if (reduceMotion) {
      renderScene(startedAt, 0, false);
      const onScroll = () => renderScene(startedAt, 0, false);
      window.addEventListener("scroll", onScroll, { passive: true });
      return () => {
        window.removeEventListener("resize", resize);
        window.removeEventListener("scroll", onScroll);
      };
    }

    let prev = performance.now();

    const frame = (now: number) => {
      const dt = Math.min((now - prev) / DIV_MS, 0.1);
      prev = now;

      renderScene(now, dt, true);

      if (now >= nextMeteorAt && width > 320) {
        const leftToRight = Math.random() > 0.25;
        const speedX = 520 + Math.random() * 250;
        meteors.push({
          x: leftToRight ? width * (0.06 + Math.random() * 0.56) : width * (0.44 + Math.random() * 0.46),
          y: height * (0.04 + Math.random() * 0.26),
          vx: leftToRight ? speedX : -speedX,
          vy: 230 + Math.random() * 145,
          len: 175 + Math.random() * 110,
          life: 0,
          maxLife: 0.78 + Math.random() * 0.36,
        });
        nextMeteorAt = now + 1800 + Math.random() * 2000;
      }

      drawMeteors(ctx, meteors, dt);
      rafId = requestAnimationFrame(frame);
    };

    rafId = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, []);

  return (
    <div className="cosmic-backdrop" aria-hidden="true">
      <div className="cosmic-nebula-grid" />
      <canvas ref={canvasRef} className="cosmic-canvas" />
    </div>
  );
}
