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

type MeteorSpark = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  r: number;
  delay: number;
  decay: number;
  rgb: string;
};

type Meteor = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  len: number;
  life: number;
  maxLife: number;
  sparks: MeteorSpark[];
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

type AsteroidGrain = {
  orbitRatio: number;
  angle: number;
  speed: number;
  size: number;
  alpha: number;
};

const STAR_COUNT = 220;
const ASTEROID_COUNT = 56;
const TWO_PI = Math.PI * 2;
const DIV_MS = 1000;
const ORBIT_TILT = -0.24;
const ORBIT_ASPECT = 0.43;
const BAND_TILT = -0.44;
const NARROW_VIEWPORT_MAX = 768;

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

function wrapNorm(val: number) {
  let v = val;
  while (v < -0.02) v += 1.04;
  while (v > 1.02) v -= 1.04;
  return v;
}

function drawGalacticBand(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  parallaxX: number,
  parallaxY: number,
) {
  const diag = Math.hypot(width, height);
  const bandHalfW = diag * 0.72;
  const bandHalfH = diag * 0.34;

  ctx.save();
  ctx.translate(width * 0.48 + parallaxX * 2.4, height * 0.50 + parallaxY * 1.8);
  ctx.rotate(BAND_TILT);

  const outerWash = ctx.createLinearGradient(0, -bandHalfH, 0, bandHalfH);
  outerWash.addColorStop(0, canvasCfg.transparentRgba);
  outerWash.addColorStop(0.22, rgbaFrom(canvasCfg.galacticSapphireRgb, 0.08));
  outerWash.addColorStop(0.40, rgbaFrom(canvasCfg.galacticIndigoRgb, 0.14));
  outerWash.addColorStop(0.52, rgbaFrom(canvasCfg.galacticAmethystRgb, 0.12));
  outerWash.addColorStop(0.68, rgbaFrom(canvasCfg.galacticIndigoRgb, 0.11));
  outerWash.addColorStop(0.84, rgbaFrom(canvasCfg.galacticSapphireRgb, 0.06));
  outerWash.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = outerWash;
  ctx.fillRect(-bandHalfW, -bandHalfH, bandHalfW * 2, bandHalfH * 2);

  const coreHalfH = bandHalfH * 0.46;
  const coreGlow = ctx.createLinearGradient(0, -coreHalfH, 0, coreHalfH);
  coreGlow.addColorStop(0, canvasCfg.transparentRgba);
  coreGlow.addColorStop(0.32, rgbaFrom(canvasCfg.galacticCoreRgb, 0.055));
  coreGlow.addColorStop(0.50, rgbaFrom(canvasCfg.galacticAmethystRgb, 0.085));
  coreGlow.addColorStop(0.68, rgbaFrom(canvasCfg.galacticCoreRgb, 0.055));
  coreGlow.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = coreGlow;
  ctx.fillRect(-bandHalfW, -coreHalfH, bandHalfW * 2, coreHalfH * 2);

  const pockets = [
    { x: -diag * 0.24, y: -bandHalfH * 0.06, r: diag * 0.24, rgb: canvasCfg.galacticIndigoRgb, a: 0.10 },
    { x: diag * 0.04, y: bandHalfH * 0.04, r: diag * 0.28, rgb: canvasCfg.galacticAmethystRgb, a: 0.10 },
    { x: diag * 0.28, y: -bandHalfH * 0.04, r: diag * 0.22, rgb: canvasCfg.galacticCoreRgb, a: 0.075 },
  ];
  for (const p of pockets) {
    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.scale(1.65, 0.48);
    const pocketGrad = ctx.createRadialGradient(0, 0, 0, 0, 0, p.r);
    pocketGrad.addColorStop(0, rgbaFrom(p.rgb, p.a));
    pocketGrad.addColorStop(0.55, rgbaFrom(p.rgb, p.a * 0.4));
    pocketGrad.addColorStop(1, canvasCfg.transparentRgba);
    ctx.fillStyle = pocketGrad;
    ctx.beginPath();
    ctx.arc(0, 0, p.r, 0, TWO_PI);
    ctx.fill();
    ctx.restore();
  }

  const dustHalfH = bandHalfH * 0.22;
  const dustRift = ctx.createLinearGradient(0, -dustHalfH, 0, dustHalfH);
  dustRift.addColorStop(0, canvasCfg.transparentRgba);
  dustRift.addColorStop(0.42, rgbaFrom(canvasCfg.galacticDustRgb, 0.22));
  dustRift.addColorStop(0.56, rgbaFrom(canvasCfg.galacticDustRgb, 0.28));
  dustRift.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = dustRift;
  ctx.fillRect(-bandHalfW, -dustHalfH + bandHalfH * 0.03, bandHalfW * 2, dustHalfH * 2);

  ctx.restore();
}

function drawNebulae(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  parallaxX: number,
  parallaxY: number,
) {
  const dim = Math.max(width, height);
  const clouds = [
    { x: width * 0.16 + parallaxX * 3.2, y: height * 0.18 + parallaxY * 2.4, r: dim * 0.50, rgb: canvasCfg.nebulaIndigoRgb, a: 0.19 },
    { x: width * 0.78 + parallaxX * 3.6, y: height * 0.28 + parallaxY * 2.8, r: dim * 0.48, rgb: canvasCfg.nebulaVioletRgb, a: 0.17 },
    { x: width * 0.50 + parallaxX * 2.6, y: height * 0.86 + parallaxY * 2.0, r: dim * 0.48, rgb: canvasCfg.nebulaTealRgb, a: 0.14 },
    { x: width * 0.34 + parallaxX * 3.0, y: height * 0.48 + parallaxY * 2.2, r: dim * 0.38, rgb: canvasCfg.nebulaMagentaRgb, a: 0.095 },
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
  const maxDist = Math.max(96, Math.min(182, Math.min(width, height) * 0.18));
  const maxDistSq = maxDist * maxDist;

  ctx.lineWidth = 0.7;
  for (let i = 0; i < nodes.length; i++) {
    const a = nodes[i];
    let links = 0;
    for (let j = i + 1; j < nodes.length && links < 2; j++) {
      const b = nodes[j];
      const dx = b.sx - a.sx;
      const dy = b.sy - a.sy;
      const dSq = dx * dx + dy * dy;
      if (dSq > 220 && dSq <= maxDistSq) {
        const dist = Math.sqrt(dSq);
        const fade = 1 - dist / maxDist;
        const alpha = Math.min(0.055, (0.016 + 0.039 * fade) * Math.min(a.a, b.a));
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

function drawDiffractionFlare(
  ctx: CanvasRenderingContext2D,
  sx: number,
  sy: number,
  r: number,
  rgb: string,
  alpha: number,
) {
  const arm = r * 5.2;

  const hGrad = ctx.createLinearGradient(sx - arm, sy, sx + arm, sy);
  hGrad.addColorStop(0, canvasCfg.transparentRgba);
  hGrad.addColorStop(0.36, rgbaFrom(rgb, alpha * 0.24));
  hGrad.addColorStop(0.5, rgbaFrom(canvasCfg.meteorHeadRgb, alpha * 0.85));
  hGrad.addColorStop(0.64, rgbaFrom(rgb, alpha * 0.24));
  hGrad.addColorStop(1, canvasCfg.transparentRgba);
  ctx.strokeStyle = hGrad;
  ctx.lineWidth = 0.95;
  ctx.beginPath();
  ctx.moveTo(sx - arm, sy);
  ctx.lineTo(sx + arm, sy);
  ctx.stroke();

  const vGrad = ctx.createLinearGradient(sx, sy - arm, sx, sy + arm);
  vGrad.addColorStop(0, canvasCfg.transparentRgba);
  vGrad.addColorStop(0.36, rgbaFrom(rgb, alpha * 0.24));
  vGrad.addColorStop(0.5, rgbaFrom(canvasCfg.meteorHeadRgb, alpha * 0.85));
  vGrad.addColorStop(0.64, rgbaFrom(rgb, alpha * 0.24));
  vGrad.addColorStop(1, canvasCfg.transparentRgba);
  ctx.strokeStyle = vGrad;
  ctx.beginPath();
  ctx.moveTo(sx, sy - arm);
  ctx.lineTo(sx, sy + arm);
  ctx.stroke();

  if (r >= 1.85) {
    const diagArm = arm * 0.42;
    ctx.strokeStyle = rgbaFrom(rgb, alpha * 0.28);
    ctx.lineWidth = 0.65;
    ctx.beginPath();
    ctx.moveTo(sx - diagArm, sy - diagArm);
    ctx.lineTo(sx + diagArm, sy + diagArm);
    ctx.moveTo(sx - diagArm, sy + diagArm);
    ctx.lineTo(sx + diagArm, sy - diagArm);
    ctx.stroke();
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
  parallaxX: number,
  parallaxY: number,
  animated: boolean,
) {
  const layerThreeNodes: ProjectedStar[] = [];
  const safeW = Math.max(width, 1);
  const safeH = Math.max(height, 1);

  for (const s of stars) {
    if (animated) {
      s.y -= s.speed * dt * 0.11;
      if (s.y < -0.02) s.y = 1.02;
    }

    const scrollShift = ((scrollY * 0.015 * s.depth) / safeH) % 1.04;
    const ptrShiftX = (parallaxX * 9.5 * s.depth) / safeW;
    const ptrShiftY = (parallaxY * 7.5 * s.depth) / safeH;

    const sxNorm = wrapNorm(s.x - ptrShiftX);
    const syNorm = wrapNorm(s.y - scrollShift - ptrShiftY);

    const sx = sxNorm * width;
    const sy = syNorm * height;
    const twinkle = animated ? 0.72 + 0.28 * Math.sin(now * 0.0018 * s.depth + s.phase) : 0.9;
    const a = Math.min(0.95, Math.max(0.32, s.alpha * twinkle));

    if (s.depth === 3) {
      layerThreeNodes.push({ sx, sy, a });
    }

    if (s.depth >= 2 && a > 0.56) {
      const haloR = s.r * (s.depth === 3 ? 4.6 : 3.1);
      const halo = ctx.createRadialGradient(sx, sy, 0, sx, sy, haloR);
      halo.addColorStop(0, rgbaFrom(s.rgb, a * (s.depth === 3 ? 0.44 : 0.22)));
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

    if (s.flare && a > 0.58) {
      drawDiffractionFlare(ctx, sx, sy, s.r, s.rgb, a);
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
  const ux = dx / dist;
  const uy = dy / dist;
  const lx = px + ux * (r * 0.46);
  const ly = py + uy * (r * 0.46);

  const glow = ctx.createRadialGradient(px, py, r * 0.45, px, py, r * 2.8);
  glow.addColorStop(0, rgbaFrom(rgb, 0.34));
  glow.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = glow;
  ctx.beginPath();
  ctx.arc(px, py, r * 2.8, 0, TWO_PI);
  ctx.fill();

  ctx.save();
  ctx.beginPath();
  ctx.arc(px, py, r, 0, TWO_PI);
  ctx.clip();

  const body = ctx.createRadialGradient(lx, ly, r * 0.12, px, py, r * 1.18);
  body.addColorStop(0, rgbaFrom(canvasCfg.starIvoryRgb, 0.96));
  body.addColorStop(0.36, rgbaFrom(rgb, 0.96));
  body.addColorStop(1, rgbaFrom(canvasCfg.planetShadowRgb, 0.98));
  ctx.fillStyle = body;
  ctx.fillRect(px - r, py - r, r * 2, r * 2);

  const terminator = ctx.createLinearGradient(
    px + ux * r,
    py + uy * r,
    px - ux * r,
    py - uy * r,
  );
  terminator.addColorStop(0, canvasCfg.transparentRgba);
  terminator.addColorStop(0.48, rgbaFrom(canvasCfg.planetShadowRgb, 0.18));
  terminator.addColorStop(0.72, rgbaFrom(canvasCfg.planetShadowRgb, 0.62));
  terminator.addColorStop(1, rgbaFrom(canvasCfg.planetShadowRgb, 0.90));
  ctx.fillStyle = terminator;
  ctx.fillRect(px - r, py - r, r * 2, r * 2);

  ctx.restore();

  const sunAngle = Math.atan2(uy, ux);
  ctx.beginPath();
  ctx.arc(px, py, r, sunAngle - 1.05, sunAngle + 1.05);
  ctx.strokeStyle = rgbaFrom(canvasCfg.starIvoryRgb, 0.64);
  ctx.lineWidth = 0.95;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(px, py, r, sunAngle + 1.05, sunAngle + TWO_PI - 1.05);
  ctx.strokeStyle = rgbaFrom(rgb, 0.16);
  ctx.lineWidth = 0.75;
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
  const pulse = animated ? 0.5 + 0.5 * Math.sin(elapsedSec * 1.55) : 0.6;
  const breath = animated ? 0.5 + 0.5 * Math.cos(elapsedSec * 0.92) : 0.55;
  const coronaR = Math.max(66, scale * 0.34) * (0.94 + pulse * 0.10 + breath * 0.04);
  const haloR = Math.max(34, scale * 0.17) * (0.97 + breath * 0.06);
  const coreR = Math.max(12.5, scale * 0.056);

  const corona = ctx.createRadialGradient(cx, cy, coreR * 0.35, cx, cy, coronaR);
  corona.addColorStop(0, rgbaFrom(canvasCfg.sunHaloRgb, 0.40 + pulse * 0.06));
  corona.addColorStop(0.38, rgbaFrom(canvasCfg.sunCyanCoronaRgb, 0.18 + breath * 0.05));
  corona.addColorStop(0.70, rgbaFrom(canvasCfg.sunCoronaRgb, 0.11));
  corona.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = corona;
  ctx.beginPath();
  ctx.arc(cx, cy, coronaR, 0, TWO_PI);
  ctx.fill();

  const innerRingR = coreR * (1.72 + pulse * 0.36);
  ctx.strokeStyle = rgbaFrom(canvasCfg.sunRingRgb, 0.38 - pulse * 0.12);
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(cx, cy, innerRingR, 0, TWO_PI);
  ctx.stroke();

  const outerRingR = coreR * (2.55 + (1 - breath) * 0.46);
  ctx.strokeStyle = rgbaFrom(canvasCfg.sunCyanCoronaRgb, 0.28 - breath * 0.08);
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.arc(cx, cy, outerRingR, 0, TWO_PI);
  ctx.stroke();

  const halo = ctx.createRadialGradient(cx, cy, 0, cx, cy, haloR);
  halo.addColorStop(0, rgbaFrom(canvasCfg.sunCoreRgb, 0.94));
  halo.addColorStop(0.42, rgbaFrom(canvasCfg.sunHaloRgb, 0.56));
  halo.addColorStop(1, canvasCfg.transparentRgba);
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(cx, cy, haloR, 0, TWO_PI);
  ctx.fill();

  ctx.fillStyle = rgbaFrom(canvasCfg.sunCoreRgb, 0.97);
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
  ctx.ellipse(0, 0, r * 2.62, r * 0.76, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetRingGlowRgb, front ? 0.36 : 0.22);
  ctx.lineWidth = 1.0;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 2.40, r * 0.69, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetRingRgb, front ? 0.72 : 0.50);
  ctx.lineWidth = 1.9;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 2.14, r * 0.61, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetShadowRgb, 0.88);
  ctx.lineWidth = 1.45;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 1.90, r * 0.54, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetRingRgb, front ? 0.88 : 0.64);
  ctx.lineWidth = 2.5;
  ctx.stroke();

  ctx.beginPath();
  ctx.ellipse(0, 0, r * 1.54, r * 0.43, 0, startAngle, endAngle);
  ctx.strokeStyle = rgbaFrom(canvasCfg.planetSaturnRgb, front ? 0.64 : 0.44);
  ctx.lineWidth = 1.2;
  ctx.stroke();

  ctx.restore();
}

function drawSolarSystem(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  elapsedSec: number,
  parallaxX: number,
  parallaxY: number,
  asteroids: AsteroidGrain[],
  animated: boolean,
) {
  const cx = width * 0.78 + parallaxX * 4.2;
  const cy = height * 0.30 + parallaxY * 3.2;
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
  const beltRx = baseRadius * 0.66;
  ctx.beginPath();
  ctx.ellipse(0, 0, beltRx, beltRx * ORBIT_ASPECT, 0, 0, TWO_PI);
  ctx.strokeStyle = rgbaFrom(canvasCfg.asteroidRgb, 0.07);
  ctx.lineWidth = 4.2;
  ctx.stroke();
  ctx.restore();

  const beltNodes = asteroids.map((a) => {
    const angle = a.angle + elapsedSec * a.speed;
    const rx = baseRadius * a.orbitRatio;
    const ry = rx * ORBIT_ASPECT;
    const lx = rx * Math.cos(angle);
    const ly = ry * Math.sin(angle);
    return {
      ax: cx + lx * cosT - ly * sinT,
      ay: cy + lx * sinT + ly * cosT,
      depthY: ly,
      size: a.size,
      alpha: a.alpha,
    };
  });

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

  const renderAsteroid = (grain: (typeof beltNodes)[number]) => {
    ctx.fillStyle = rgbaFrom(canvasCfg.asteroidRgb, grain.alpha);
    ctx.beginPath();
    ctx.arc(grain.ax, grain.ay, grain.size, 0, TWO_PI);
    ctx.fill();
  };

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

  for (const grain of beltNodes) {
    if (grain.depthY < 0) renderAsteroid(grain);
  }
  for (const b of behind) renderBody(b);
  drawSun(ctx, cx, cy, baseRadius, elapsedSec, animated);
  for (const b of ahead) renderBody(b);
  for (const grain of beltNodes) {
    if (grain.depthY >= 0) renderAsteroid(grain);
  }
}

function createMeteorSparks(x: number, y: number, vx: number, vy: number, len: number): MeteorSpark[] {
  const norm = Math.hypot(vx, vy) || 1;
  const dirX = vx / norm;
  const dirY = vy / norm;
  const perpX = -dirY;
  const perpY = dirX;
  const count = 4 + Math.floor(Math.random() * 3);
  const sparkPalette = [
    canvasCfg.meteorHeadRgb,
    canvasCfg.meteorCyanRgb,
    canvasCfg.meteorEmberRgb,
    canvasCfg.meteorVioletRgb,
  ];

  return Array.from({ length: count }, (_, idx) => {
    const backOffset = (0.14 + Math.random() * 0.52) * len;
    const latOffset = (Math.random() - 0.5) * 8;
    const drag = 0.42 + Math.random() * 0.32;
    return {
      x: x - dirX * backOffset + perpX * latOffset,
      y: y - dirY * backOffset + perpY * latOffset,
      vx: vx * drag + perpX * ((Math.random() - 0.5) * 28),
      vy: vy * drag + perpY * ((Math.random() - 0.5) * 28),
      r: 0.9 + Math.random() * 1.15,
      delay: idx * 0.04,
      decay: 0.65 + Math.random() * 0.45,
      rgb: sparkPalette[idx % sparkPalette.length],
    };
  });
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
    const dirX = m.vx / norm;
    const dirY = m.vy / norm;
    const perpX = -dirY;
    const perpY = dirX;
    const tx = m.x - dirX * m.len;
    const ty = m.y - dirY * m.len;

    const trailAura = ctx.createLinearGradient(tx, ty, m.x, m.y);
    trailAura.addColorStop(0, canvasCfg.meteorTailRgba);
    trailAura.addColorStop(0.32, rgbaFrom(canvasCfg.meteorVioletRgb, 0.24 * opacity));
    trailAura.addColorStop(0.64, rgbaFrom(canvasCfg.meteorMidRgb, 0.42 * opacity));
    trailAura.addColorStop(0.88, rgbaFrom(canvasCfg.meteorCyanRgb, 0.64 * opacity));
    trailAura.addColorStop(1, rgbaFrom(canvasCfg.meteorHeadRgb, 0.78 * opacity));

    ctx.strokeStyle = trailAura;
    ctx.lineWidth = 6.0;
    ctx.lineCap = canvasCfg.lineCapRound as CanvasLineCap;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(m.x, m.y);
    ctx.stroke();

    const grad = ctx.createLinearGradient(tx, ty, m.x, m.y);
    grad.addColorStop(0, canvasCfg.meteorTailRgba);
    grad.addColorStop(0.34, rgbaFrom(canvasCfg.meteorVioletRgb, 0.48 * opacity));
    grad.addColorStop(0.65, rgbaFrom(canvasCfg.meteorMidRgb, 0.72 * opacity));
    grad.addColorStop(0.86, rgbaFrom(canvasCfg.meteorCyanRgb, 0.96 * opacity));
    grad.addColorStop(1, rgbaFrom(canvasCfg.meteorHeadRgb, opacity));

    ctx.strokeStyle = grad;
    ctx.lineWidth = 2.6;
    ctx.beginPath();
    ctx.moveTo(tx, ty);
    ctx.lineTo(m.x, m.y);
    ctx.stroke();

    const wedgeBaseX = m.x - dirX * 4;
    const wedgeBaseY = m.y - dirY * 4;
    const wedgeGrad = ctx.createLinearGradient(tx, ty, m.x, m.y);
    wedgeGrad.addColorStop(0, canvasCfg.transparentRgba);
    wedgeGrad.addColorStop(0.55, rgbaFrom(canvasCfg.meteorCyanRgb, 0.75 * opacity));
    wedgeGrad.addColorStop(1, rgbaFrom(canvasCfg.meteorHeadRgb, opacity));
    ctx.fillStyle = wedgeGrad;
    ctx.beginPath();
    ctx.moveTo(m.x + dirX * 2.5, m.y + dirY * 2.5);
    ctx.lineTo(wedgeBaseX + perpX * 1.65, wedgeBaseY + perpY * 1.65);
    ctx.lineTo(tx, ty);
    ctx.lineTo(wedgeBaseX - perpX * 1.65, wedgeBaseY - perpY * 1.65);
    ctx.closePath();
    ctx.fill();

    for (const sp of m.sparks) {
      sp.x += sp.vx * dt;
      sp.y += sp.vy * dt;
      sp.vx *= Math.max(0, 1 - dt * 1.4);
      sp.vy *= Math.max(0, 1 - dt * 1.4);
      const spProgress = Math.max(0, (p - sp.delay) * sp.decay);
      const spAlpha = Math.max(0, (1 - spProgress) * opacity * 0.92);
      if (spAlpha <= 0.02) continue;

      const spGlow = ctx.createRadialGradient(sp.x, sp.y, 0, sp.x, sp.y, sp.r * 3.4);
      spGlow.addColorStop(0, rgbaFrom(sp.rgb, spAlpha * 0.8));
      spGlow.addColorStop(1, canvasCfg.transparentRgba);
      ctx.fillStyle = spGlow;
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, sp.r * 3.4, 0, TWO_PI);
      ctx.fill();

      ctx.fillStyle = rgbaFrom(canvasCfg.meteorHeadRgb, spAlpha);
      ctx.beginPath();
      ctx.arc(sp.x, sp.y, sp.r * 0.72, 0, TWO_PI);
      ctx.fill();
    }

    const headGlow = ctx.createRadialGradient(m.x, m.y, 0, m.x, m.y, 13.5);
    headGlow.addColorStop(0, rgbaFrom(canvasCfg.meteorHeadRgb, opacity));
    headGlow.addColorStop(0.32, rgbaFrom(canvasCfg.meteorCyanRgb, 0.74 * opacity));
    headGlow.addColorStop(0.68, rgbaFrom(canvasCfg.meteorVioletRgb, 0.30 * opacity));
    headGlow.addColorStop(1, canvasCfg.transparentRgba);
    ctx.fillStyle = headGlow;
    ctx.beginPath();
    ctx.arc(m.x, m.y, 13.5, 0, TWO_PI);
    ctx.fill();

    ctx.fillStyle = rgbaFrom(canvasCfg.meteorHeadRgb, opacity);
    ctx.beginPath();
    ctx.arc(m.x, m.y, 2.3, 0, TWO_PI);
    ctx.fill();

    const flareArm = 7.5 * opacity;
    const diagArm = 4.2 * opacity;
    ctx.strokeStyle = rgbaFrom(canvasCfg.meteorHeadRgb, 0.88 * opacity);
    ctx.lineWidth = 1.05;
    ctx.beginPath();
    ctx.moveTo(m.x - flareArm, m.y);
    ctx.lineTo(m.x + flareArm, m.y);
    ctx.moveTo(m.x, m.y - flareArm);
    ctx.lineTo(m.x, m.y + flareArm);
    ctx.stroke();

    ctx.strokeStyle = rgbaFrom(canvasCfg.meteorCyanRgb, 0.56 * opacity);
    ctx.lineWidth = 0.75;
    ctx.beginPath();
    ctx.moveTo(m.x - diagArm, m.y - diagArm);
    ctx.lineTo(m.x + diagArm, m.y + diagArm);
    ctx.moveTo(m.x - diagArm, m.y + diagArm);
    ctx.lineTo(m.x + diagArm, m.y - diagArm);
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
    const isCoarsePointer = window.matchMedia?.("(pointer: coarse)")?.matches ?? false;

    let width = 0;
    let height = 0;
    let dpr = 1;
    let rafId = 0;
    let targetPx = 0;
    let targetPy = 0;
    let currentPx = 0;
    let currentPy = 0;

    const spectralPalette = [
      canvasCfg.starIvoryRgb,
      canvasCfg.starRgb,
      canvasCfg.starBlueRgb,
      canvasCfg.cyanStarRgb,
      canvasCfg.starGoldRgb,
    ];

    const stars: Star[] = Array.from({ length: STAR_COUNT }, (_, i) => {
      const layer = i % 3;
      const specIdx = i % 8;
      let rgb = spectralPalette[0];
      if (specIdx === 1 || specIdx === 5) rgb = canvasCfg.starBlueRgb;
      else if (specIdx === 2) rgb = canvasCfg.cyanStarRgb;
      else if (specIdx === 3 || specIdx === 7) rgb = canvasCfg.starGoldRgb;
      else if (specIdx === 4) rgb = canvasCfg.starRgb;

      return {
        x: Math.random(),
        y: Math.random(),
        r: layer === 0 ? 0.8 : layer === 1 ? 1.28 : 1.88,
        depth: layer + 1,
        alpha: 0.34 + layer * 0.22 + Math.random() * 0.16,
        phase: Math.random() * TWO_PI,
        speed: 0.008 + layer * 0.006,
        rgb,
        flare: layer === 2 && i % 5 === 0,
      };
    });

    const asteroids: AsteroidGrain[] = Array.from({ length: ASTEROID_COUNT }, (_, i) => ({
      orbitRatio: 0.635 + ((i * 37) % 50) * 0.001,
      angle: (i / ASTEROID_COUNT) * TWO_PI + Math.random() * 0.2,
      speed: 0.068 + (i % 5) * 0.004,
      size: 0.55 + (i % 3) * 0.28,
      alpha: 0.20 + (i % 4) * 0.08,
    }));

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
      if (width < NARROW_VIEWPORT_MAX) {
        targetPx = 0;
        targetPy = 0;
        currentPx = 0;
        currentPy = 0;
      }
    };

    const renderScene = (now: number, dt: number, animated: boolean) => {
      ctx.clearRect(0, 0, width, height);
      drawGalacticBand(ctx, width, height, currentPx, currentPy);
      drawNebulae(ctx, width, height, currentPx, currentPy);
      drawStarfield(
        ctx,
        stars,
        width,
        height,
        now,
        dt,
        window.scrollY || 0,
        currentPx,
        currentPy,
        animated,
      );
      drawSolarSystem(
        ctx,
        width,
        height,
        animated ? (now - startedAt) / DIV_MS : 0,
        currentPx,
        currentPy,
        asteroids,
        animated,
      );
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

    const onPointerMove = (e: PointerEvent) => {
      if (isCoarsePointer || width < NARROW_VIEWPORT_MAX || e.pointerType === "touch") return;
      targetPx = (e.clientX / Math.max(width, 1) - 0.5) * 2;
      targetPy = (e.clientY / Math.max(height, 1) - 0.5) * 2;
    };

    const onPointerLeave = () => {
      targetPx = 0;
      targetPy = 0;
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    window.addEventListener("pointerleave", onPointerLeave, { passive: true });

    let prev = performance.now();

    const frame = (now: number) => {
      const dt = Math.min((now - prev) / DIV_MS, 0.1);
      prev = now;

      const lerpFactor = Math.min(1, dt * 3.4);
      currentPx += (targetPx - currentPx) * lerpFactor;
      currentPy += (targetPy - currentPy) * lerpFactor;

      renderScene(now, dt, true);

      if (now >= nextMeteorAt && width > 320) {
        const leftToRight = Math.random() > 0.25;
        const speedX = 520 + Math.random() * 250;
        const mx = leftToRight ? width * (0.06 + Math.random() * 0.56) : width * (0.44 + Math.random() * 0.46);
        const my = height * (0.04 + Math.random() * 0.26);
        const vx = leftToRight ? speedX : -speedX;
        const vy = 230 + Math.random() * 145;
        const len = 180 + Math.random() * 115;

        meteors.push({
          x: mx,
          y: my,
          vx,
          vy,
          len,
          life: 0,
          maxLife: 0.80 + Math.random() * 0.36,
          sparks: createMeteorSparks(mx, my, vx, vy, len),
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
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("pointerleave", onPointerLeave);
    };
  }, []);

  return (
    <div className="cosmic-backdrop" aria-hidden="true">
      <div className="cosmic-nebula-grid" />
      <canvas ref={canvasRef} className="cosmic-canvas" />
    </div>
  );
}
