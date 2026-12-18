import { useEffect, useRef, useState } from "react";
import { Play, Sparkles } from "lucide-react";
import canvasCfg from "../data/canvas.json";
import copy from "../data/copy.json";

export type IntroStage = "gate" | "exploding" | "done";

const ZERO = 0;
const HALF = 0.5;
const ONE = 1;
const TWO = 2;
const THREE = 3;
const FOUR = 4;
const FIVE = 5;
const SIX = 6;
const SEVEN = 7;
const NINE = 9;
const TWELVE = 12;
const THOUSAND = 1000;
const TWO_PI = Math.PI * TWO;

const INTRO_MS = 4600;
const WARP_STARS = 340;
const BORN_STARS = 260;
const DEBRIS_COUNT = 380;
const FILAMENT_SEGMENTS = 96;
const TENDRILS = 84;

const PHASE_IGNITE = 0.16;
const PHASE_INFLATE = 0.44;
const PHASE_ONLINE = 0.82;
const DIV_DPR_MAX = 2;

type WarpStar = {
  x: number;
  y: number;
  z: number;
  prevZ: number;
  rgb: string;
  size: number;
};

type DebrisEmber = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  rgb: string;
  alpha: number;
  drag: number;
  swirl: number;
};

type BornStar = {
  rx: number;
  ry: number;
  spawnAt: number;
  r: number;
  rgb: string;
  alpha: number;
  phase: number;
  flare: boolean;
};

type Tendril = {
  angle: number;
  distRatio: number;
  width: number;
  rgb: string;
  twist: number;
};

type BangMeteor = {
  x: number;
  y: number;
  vx: number;
  vy: number;
  len: number;
  life: number;
  maxLife: number;
  rgb: string;
};

type NebulaCloud = {
  angle: number;
  distRatio: number;
  rxRatio: number;
  ryRatio: number;
  rot: number;
  rgb: string;
  alpha: number;
};

function rgba(rgb: string, a: number): string {
  return ["rgba(", rgb, ",", Math.max(ZERO, Math.min(ONE, a)).toFixed(THREE), ")"].join("");
}

function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

function canRunIntro(): boolean {
  if (typeof document === "undefined" || prefersReducedMotion()) return false;
  const probe = document.createElement("canvas");
  return Boolean(probe.getContext(canvasCfg.context));
}

export function getInitialIntroStage(): IntroStage {
  if (!canRunIntro()) return "done";
  try {
    return window.sessionStorage.getItem(copy.bigBang.sessionKey) === copy.bigBang.phaseOnline ? "done" : "gate";
  } catch {
    return "gate";
  }
}

export function shouldAutoplayBigBang(): boolean {
  return getInitialIntroStage() !== "done";
}

function markSeen() {
  try {
    window.sessionStorage.setItem(copy.bigBang.sessionKey, copy.bigBang.phaseOnline);
  } catch {
    // ignore storage restriction
  }
}

export function clearIntroSeen() {
  try {
    window.sessionStorage.removeItem(copy.bigBang.sessionKey);
  } catch {
    // ignore storage restriction
  }
}

function drawPinpointFlare(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  arm: number,
  rgb: string,
  alpha: number,
) {
  ctx.strokeStyle = rgba(rgb, alpha * 0.72);
  ctx.lineWidth = 0.75;
  ctx.beginPath();
  ctx.moveTo(x - arm, y);
  ctx.lineTo(x + arm, y);
  ctx.moveTo(x, y - arm);
  ctx.lineTo(x, y + arm);
  ctx.stroke();
}

function drawOrganicShockShell(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  baseR: number,
  seedOffset: number,
  rgb: string,
  alpha: number,
  lineW: number,
) {
  if (baseR <= FOUR || alpha <= 0.01) return;
  ctx.strokeStyle = rgba(rgb, alpha);
  ctx.lineWidth = lineW;
  ctx.beginPath();
  for (let i = ZERO; i <= FILAMENT_SEGMENTS; i++) {
    const theta = (i / FILAMENT_SEGMENTS) * TWO_PI;
    const harmonic =
      0.065 * Math.sin(theta * THREE + seedOffset) +
      0.038 * Math.cos(theta * FIVE - seedOffset * 1.3) +
      0.022 * Math.sin(theta * NINE + seedOffset * TWO);
    const r = baseR * (ONE + harmonic);
    const x = cx + Math.cos(theta) * r;
    const y = cy + Math.sin(theta) * r * 0.88;
    if (i === ZERO) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.stroke();
}

export function BigBangIntro({
  stage,
  onStart,
  onDone,
}: {
  stage: IntroStage;
  onStart: () => void;
  onDone: () => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  const [phaseIdx, setPhaseIdx] = useState(ZERO);
  const [exiting, setExiting] = useState(false);

  const active = stage !== "done";

  useEffect(() => {
    if (!active) return;
    if (!canRunIntro()) {
      markSeen();
      onDoneRef.current();
      return;
    }

    setExiting(false);
    setPhaseIdx(ZERO);

    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext(canvasCfg.context) as CanvasRenderingContext2D | null;
    if (!ctx) {
      markSeen();
      onDoneRef.current();
      return;
    }

    let width = window.innerWidth;
    let height = window.innerHeight;
    let dpr = Math.min(window.devicePixelRatio || ONE, DIV_DPR_MAX);

    const resize = () => {
      width = window.innerWidth;
      height = window.innerHeight;
      dpr = Math.min(window.devicePixelRatio || ONE, DIV_DPR_MAX);
      canvas.width = Math.max(ONE, Math.floor(width * dpr));
      canvas.height = Math.max(ONE, Math.floor(height * dpr));
      ctx.setTransform(dpr, ZERO, ZERO, dpr, ZERO, ZERO);
    };
    resize();
    window.addEventListener("resize", resize);

    const starPalette = [
      canvasCfg.starIvoryRgb,
      canvasCfg.starBlueRgb,
      canvasCfg.cyanStarRgb,
      canvasCfg.starGoldRgb,
    ];

    const debrisPalette = [
      canvasCfg.bangCyanRgb,
      canvasCfg.bangVioletRgb,
      canvasCfg.bangGoldRgb,
      canvasCfg.bangCrimsonRgb,
      canvasCfg.bangMagentaRgb,
      canvasCfg.starBlueRgb,
    ];

    const nebulaSpecs: NebulaCloud[] = [
      { angle: 0.3, distRatio: 0.14, rxRatio: 0.56, ryRatio: 0.28, rot: -0.35, rgb: canvasCfg.galacticSapphireRgb, alpha: 0.26 },
      { angle: 2.1, distRatio: 0.22, rxRatio: 0.44, ryRatio: 0.24, rot: 0.42, rgb: canvasCfg.nebulaVioletRgb, alpha: 0.22 },
      { angle: 3.7, distRatio: 0.25, rxRatio: 0.48, ryRatio: 0.22, rot: -0.22, rgb: canvasCfg.nebulaTealRgb, alpha: 0.18 },
      { angle: 5.0, distRatio: 0.19, rxRatio: 0.38, ryRatio: 0.20, rot: 0.55, rgb: canvasCfg.bangCrimsonRgb, alpha: 0.15 },
      { angle: 1.2, distRatio: 0.32, rxRatio: 0.42, ryRatio: 0.18, rot: -0.48, rgb: canvasCfg.bangGoldRgb, alpha: 0.12 },
      { angle: 4.4, distRatio: 0.34, rxRatio: 0.50, ryRatio: 0.24, rot: 0.18, rgb: canvasCfg.galacticIndigoRgb, alpha: 0.24 },
    ];

    const cx = () => width * HALF;
    const cy = () => height * HALF;
    const maxDim = () => Math.hypot(width, height) * HALF;

    const tendrils: Tendril[] = Array.from({ length: TENDRILS }, (_, i) => ({
      angle: (i / TENDRILS) * TWO_PI + (Math.random() - HALF) * 0.14,
      distRatio: 0.16 + Math.random() * 0.84,
      width: 0.7 + Math.random() * 1.4,
      rgb: i % THREE === ZERO ? canvasCfg.bangCyanRgb : i % THREE === ONE ? canvasCfg.bangVioletRgb : canvasCfg.bangGoldRgb,
      twist: (Math.random() - HALF) * 2.1,
    }));

    // Real 3D forward perspective warp starfield bursting out from origin
    const warpStars: WarpStar[] = Array.from({ length: WARP_STARS }, (_, i) => {
      const z = 0.08 + Math.random() * 0.92;
      return {
        x: (Math.random() - HALF) * TWO,
        y: (Math.random() - HALF) * TWO,
        z,
        prevZ: z,
        rgb: starPalette[i % starPalette.length],
        size: i % SIX === ZERO ? 1.55 : 0.65 + Math.random() * 0.75,
      };
    });

    // Filamentary supernova dust & embers
    const clusterArms = FIVE;
    const debris: DebrisEmber[] = Array.from({ length: DEBRIS_COUNT }, (_, i) => {
      const armA = ((i % clusterArms) / clusterArms) * TWO_PI;
      const a = i % FOUR !== ZERO ? armA + (Math.random() - HALF) * 0.78 : Math.random() * TWO_PI;
      const tier = Math.random();
      const speed = tier < 0.3 ? 85 + Math.random() * 170 : tier < 0.75 ? 240 + Math.random() * 380 : 540 + Math.random() * 480;
      return {
        x: ZERO,
        y: ZERO,
        vx: Math.cos(a) * speed,
        vy: Math.sin(a) * speed,
        size: tier < 0.25 ? 1.5 + Math.random() * 1.2 : 0.65 + Math.random() * 1.0,
        rgb: debrisPalette[i % debrisPalette.length],
        alpha: 0.48 + Math.random() * 0.46,
        drag: 1.45 + Math.random() * 1.4,
        swirl: (Math.random() > 0.2 ? ONE : -ONE) * (0.24 + Math.random() * 0.42),
      };
    });

    // Persistent background pinpoint starfield illuminating as the cosmos settles
    const bornStars: BornStar[] = Array.from({ length: BORN_STARS }, (_, i) => {
      const a = Math.random() * TWO_PI;
      const d = 0.06 + Math.pow(Math.random(), 0.68) * 0.94;
      return {
        rx: HALF + Math.cos(a) * d * 0.54,
        ry: HALF + Math.sin(a) * d * 0.54,
        spawnAt: 0.08 + d * 0.45,
        r: i % SEVEN === ZERO ? 1.45 : 0.55 + Math.random() * 0.8,
        rgb: starPalette[i % starPalette.length],
        alpha: 0.42 + Math.random() * 0.54,
        phase: Math.random() * TWO_PI,
        flare: i % TWELVE === ZERO,
      };
    });

    const bangMeteors: BangMeteor[] = [];
    let nextMeteorAt = 0.24;
    let rafId = ZERO;
    let prev = performance.now();
    const startAt = prev;
    let exploded = false;
    let currentPhase = ZERO;
    let exitTriggered = false;

    const handleKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && stage === "exploding") {
        markSeen();
        onDoneRef.current();
      }
    };
    window.addEventListener("keydown", handleKey);

    const frame = (now: number) => {
      const dt = Math.min((now - prev) / THOUSAND, 0.05);
      prev = now;
      const elapsed = now - startAt;
      const midX = cx();
      const midY = cy();
      const diag = maxDim();

      if (stage === "gate") {
        ctx.globalCompositeOperation = canvasCfg.sourceOverComposite as GlobalCompositeOperation;
        ctx.fillStyle = canvasCfg.bangVoidRgba;
        ctx.fillRect(ZERO, ZERO, width, height);

        ctx.globalCompositeOperation = canvasCfg.lighterComposite as GlobalCompositeOperation;
        const sec = elapsed / THOUSAND;
        const pulse = HALF + HALF * Math.sin(sec * 1.8);

        const glowR = Math.min(diag * 0.55, 290) * (0.92 + 0.1 * pulse);
        const halo = ctx.createRadialGradient(midX, midY, ZERO, midX, midY, glowR);
        halo.addColorStop(ZERO, rgba(canvasCfg.bangCyanRgb, 0.18 + 0.08 * pulse));
        halo.addColorStop(0.28, rgba(canvasCfg.bangVioletRgb, 0.14));
        halo.addColorStop(ONE, canvasCfg.transparentRgba);
        ctx.fillStyle = halo;
        ctx.beginPath();
        ctx.arc(midX, midY, glowR, ZERO, TWO_PI);
        ctx.fill();

        for (let i = ZERO; i < tendrils.length; i++) {
          const t = tendrils[i];
          const rot = t.angle + sec * (0.045 + (i % THREE) * 0.02);
          const dist = t.distRatio * Math.min(diag * 0.72, 420);
          const px = midX + Math.cos(rot) * dist;
          const py = midY + Math.sin(rot) * dist * 0.78;
          ctx.fillStyle = rgba(t.rgb, 0.22 + 0.28 * Math.sin(sec * 1.2 + i));
          ctx.beginPath();
          ctx.arc(px, py, t.width * 0.75, ZERO, TWO_PI);
          ctx.fill();
        }

        ctx.strokeStyle = rgba(canvasCfg.bangCyanRgb, 0.22 + 0.1 * pulse);
        ctx.lineWidth = ONE;
        ctx.beginPath();
        ctx.ellipse(midX, midY, 210, 114, -0.22 + sec * 0.03, ZERO, TWO_PI);
        ctx.stroke();

        rafId = window.requestAnimationFrame(frame);
        return;
      }

      const p = Math.min(ONE, elapsed / INTRO_MS);
      const nextPhase = p < PHASE_IGNITE ? ZERO : p < PHASE_INFLATE ? ONE : p < PHASE_ONLINE ? TWO : THREE;
      if (nextPhase !== currentPhase) {
        currentPhase = nextPhase;
        setPhaseIdx(nextPhase);
      }

      if (p >= PHASE_ONLINE && !exitTriggered) {
        exitTriggered = true;
        setExiting(true);
      }

      ctx.globalCompositeOperation = canvasCfg.sourceOverComposite as GlobalCompositeOperation;
      if (p < PHASE_IGNITE) {
        ctx.fillStyle = canvasCfg.bangVoidRgba;
        ctx.fillRect(ZERO, ZERO, width, height);
      } else {
        // Higher trail decay preserves deep dark-velvet space instead of washing out in white
        ctx.fillStyle = canvasCfg.bangTrailRgba;
        ctx.fillRect(ZERO, ZERO, width, height);
      }

      ctx.globalCompositeOperation = canvasCfg.lighterComposite as GlobalCompositeOperation;

      if (p < PHASE_IGNITE) {
        // ACT I: Gravitational Singularity Compression (restrained sapphire-gold lensing)
        const cp = p / PHASE_IGNITE;
        const crunch = ONE - Math.pow(cp, TWO);
        const coreR = Math.max(TWO, TWELVE * crunch + THREE * cp);

        const lenseGrad = ctx.createRadialGradient(midX, midY, ZERO, midX, midY, diag * (0.36 * crunch + 0.06));
        lenseGrad.addColorStop(ZERO, rgba(canvasCfg.bangWhiteRgb, 0.45 * cp));
        lenseGrad.addColorStop(0.24, rgba(canvasCfg.bangCyanRgb, 0.36 * (0.35 + cp * 0.65)));
        lenseGrad.addColorStop(0.62, rgba(canvasCfg.bangVioletRgb, 0.2 * crunch));
        lenseGrad.addColorStop(ONE, canvasCfg.transparentRgba);
        ctx.fillStyle = lenseGrad;
        ctx.beginPath();
        ctx.arc(midX, midY, diag * 0.4, ZERO, TWO_PI);
        ctx.fill();

        ctx.lineCap = canvasCfg.lineCapRound as CanvasLineCap;
        for (const t of tendrils) {
          const outer = t.distRatio * diag * 0.68 * (0.06 + 0.94 * crunch);
          const inner = outer * 0.2;
          const swirlA = t.angle + t.twist * cp;
          ctx.strokeStyle = rgba(t.rgb, 0.18 + 0.52 * cp);
          ctx.lineWidth = t.width * 0.85;
          ctx.beginPath();
          ctx.moveTo(midX + Math.cos(swirlA) * outer, midY + Math.sin(swirlA) * outer);
          ctx.lineTo(midX + Math.cos(swirlA + 0.2) * inner, midY + Math.sin(swirlA + 0.2) * inner);
          ctx.stroke();
        }

        ctx.fillStyle = rgba(canvasCfg.bangWhiteRgb, 0.96);
        ctx.beginPath();
        ctx.arc(midX, midY, coreR, ZERO, TWO_PI);
        ctx.fill();
      } else {
        if (!exploded) {
          exploded = true;
          for (const d of debris) {
            d.x = midX;
            d.y = midY;
          }
        }

        const ep = Math.min(ONE, (p - PHASE_IGNITE) / (ONE - PHASE_IGNITE));
        const flashP = Math.max(ZERO, ONE - ep * 5.2);
        const expandEase = ONE - Math.pow(ONE - ep, THREE);

        // 1. Billowing JWST-inspired Cosmic Nebula Clouds (restrained opacity so dark space stays rich)
        for (let i = ZERO; i < nebulaSpecs.length; i++) {
          const n = nebulaSpecs[i];
          const nx = midX + Math.cos(n.angle + ep * 0.18) * diag * n.distRatio * expandEase;
          const ny = midY + Math.sin(n.angle + ep * 0.18) * diag * n.distRatio * 0.7 * expandEase;
          const nr = diag * Math.max(n.rxRatio, n.ryRatio) * (0.35 + 0.78 * expandEase);
          const ng = ctx.createRadialGradient(nx, ny, ZERO, nx, ny, nr);
          const vis = Math.min(ONE, ep * 2.5) * Math.max(ZERO, ONE - Math.max(ZERO, ep - 0.76) * 2.4);
          const na = n.alpha * vis;
          ng.addColorStop(ZERO, rgba(n.rgb, na));
          ng.addColorStop(0.5, rgba(n.rgb, na * 0.36));
          ng.addColorStop(ONE, canvasCfg.transparentRgba);
          ctx.fillStyle = ng;
          ctx.fillRect(ZERO, ZERO, width, height);
        }

        // Restrained ignition ember core (never whitewashes screen)
        if (flashP > 0.01) {
          const coreGlow = ctx.createRadialGradient(midX, midY, ZERO, midX, midY, diag * 0.28);
          coreGlow.addColorStop(ZERO, rgba(canvasCfg.bangWhiteRgb, 0.58 * flashP));
          coreGlow.addColorStop(0.22, rgba(canvasCfg.bangGoldRgb, 0.38 * flashP));
          coreGlow.addColorStop(0.55, rgba(canvasCfg.bangCyanRgb, 0.22 * flashP));
          coreGlow.addColorStop(ONE, canvasCfg.transparentRgba);
          ctx.fillStyle = coreGlow;
          ctx.fillRect(ZERO, ZERO, width, height);
        }

        // 2. Organic Turbulent Supernova Shock Shells (Hubble/Veil filament feel, not rigid circles)
        const shellAlpha = Math.max(ZERO, (ONE - ep * 1.1) * 0.65);
        drawOrganicShockShell(ctx, midX, midY, diag * 1.24 * expandEase, ep * FOUR, canvasCfg.bangCyanRgb, shellAlpha, 1.8);
        drawOrganicShockShell(
          ctx,
          midX,
          midY,
          diag * 0.96 * Math.pow(expandEase, 1.15),
          -ep * THREE + TWO,
          canvasCfg.bangVioletRgb,
          shellAlpha * 0.8,
          1.4,
        );
        drawOrganicShockShell(
          ctx,
          midX,
          midY,
          diag * 0.72 * Math.pow(expandEase, 1.3),
          ep * SIX + FOUR,
          canvasCfg.bangGoldRgb,
          shellAlpha * 0.65,
          1.1,
        );

        // 3. Real 3D Perspective Deep-Space Starfield Warp rushing outward cleanly
        const warpSpeed = (0.35 + (ONE - ep) * 1.45) * dt;
        const fov = Math.min(width, height) * 0.78;
        ctx.lineCap = canvasCfg.lineCapRound as CanvasLineCap;
        for (const ws of warpStars) {
          ws.prevZ = ws.z;
          ws.z -= warpSpeed;
          if (ws.z <= 0.04) {
            ws.x = (Math.random() - HALF) * TWO;
            ws.y = (Math.random() - HALF) * TWO;
            ws.z = ONE;
            ws.prevZ = ONE;
            continue;
          }
          const sx = midX + (ws.x / ws.z) * fov;
          const sy = midY + (ws.y / ws.z) * fov;
          const px = midX + (ws.x / ws.prevZ) * fov;
          const py = midY + (ws.y / ws.prevZ) * fov;
          if (sx < -TWELVE || sx > width + TWELVE || sy < -TWELVE || sy > height + TWELVE) continue;

          const depthFade = Math.min(ONE, (ONE - ws.z) * 1.4) * Math.min(ONE, ep * FOUR);
          ctx.strokeStyle = rgba(ws.rgb, depthFade * 0.85);
          ctx.lineWidth = ws.size * (ONE + (ONE - ws.z) * 0.9);
          ctx.beginPath();
          ctx.moveTo(px, py);
          ctx.lineTo(sx, sy);
          ctx.stroke();
        }

        // 4. Crisp Pinpoint Scattered Starbirth (tiny razor-sharp stars locking into cosmos)
        for (const bs of bornStars) {
          if (ep < bs.spawnAt) continue;
          const sp = Math.min(ONE, (ep - bs.spawnAt) / 0.36);
          const spEase = ONE - Math.pow(ONE - sp, THREE);
          const sx = midX + (bs.rx * width - midX) * spEase;
          const sy = midY + (bs.ry * height - midY) * spEase;
          const twinkle = sp < ONE ? sp : 0.72 + 0.28 * Math.sin(now * 0.004 + bs.phase);
          const sa = bs.alpha * twinkle;

          ctx.fillStyle = rgba(bs.rgb, sa);
          ctx.beginPath();
          ctx.arc(sx, sy, bs.r, ZERO, TWO_PI);
          ctx.fill();

          if (bs.flare && sp > 0.5) {
            drawPinpointFlare(ctx, sx, sy, bs.r * 3.8 * twinkle, bs.rgb, sa);
          }
        }

        // 5. Fine Diagonal Shooting Stars streaking across outer cosmos
        if (ep >= nextMeteorAt && ep < 0.9 && width > 320) {
          const leftToRight = Math.random() > 0.28;
          const spdX = 760 + Math.random() * 340;
          bangMeteors.push({
            x: leftToRight ? width * (0.04 + Math.random() * 0.45) : width * (0.52 + Math.random() * 0.42),
            y: height * (0.05 + Math.random() * 0.45),
            vx: leftToRight ? spdX : -spdX,
            vy: 240 + Math.random() * 190,
            len: 190 + Math.random() * 120,
            life: ZERO,
            maxLife: 0.58 + Math.random() * 0.22,
            rgb: bangMeteors.length % TWO === ZERO ? canvasCfg.meteorCyanRgb : canvasCfg.meteorEmberRgb,
          });
          nextMeteorAt = ep + 0.095 + Math.random() * 0.06;
        }

        for (let i = bangMeteors.length - ONE; i >= ZERO; i--) {
          const m = bangMeteors[i];
          m.life += dt;
          m.x += m.vx * dt;
          m.y += m.vy * dt;
          const mp = m.life / m.maxLife;
          if (mp >= ONE) {
            bangMeteors.splice(i, ONE);
            continue;
          }
          const ma = Math.sin(mp * Math.PI);
          const norm = Math.hypot(m.vx, m.vy) || ONE;
          const tx = m.x - (m.vx / norm) * m.len;
          const ty = m.y - (m.vy / norm) * m.len;

          const grad = ctx.createLinearGradient(tx, ty, m.x, m.y);
          grad.addColorStop(ZERO, canvasCfg.meteorTailRgba);
          grad.addColorStop(0.5, rgba(canvasCfg.meteorVioletRgb, 0.44 * ma));
          grad.addColorStop(0.86, rgba(m.rgb, 0.9 * ma));
          grad.addColorStop(ONE, rgba(canvasCfg.meteorHeadRgb, ma));

          ctx.strokeStyle = grad;
          ctx.lineWidth = TWO;
          ctx.beginPath();
          ctx.moveTo(tx, ty);
          ctx.lineTo(m.x, m.y);
          ctx.stroke();

          ctx.fillStyle = rgba(canvasCfg.meteorHeadRgb, ma);
          ctx.beginPath();
          ctx.arc(m.x, m.y, 1.8, ZERO, TWO_PI);
          ctx.fill();
        }

        // 6. Clustered Nebula Embers & Cosmic Stardust Ribbons
        const swirlStrength = Math.max(ZERO, (ep - 0.1) * 1.15);
        for (const d of debris) {
          const damp = Math.exp(-d.drag * dt);
          d.vx *= damp;
          d.vy *= damp;

          if (swirlStrength > ZERO) {
            const rx = d.x - midX;
            const ry = d.y - midY;
            const dist = Math.hypot(rx, ry) || ONE;
            const tang = d.swirl * 80 * swirlStrength * Math.min(ONE, dist / 180);
            d.vx += (-ry / dist) * tang * dt;
            d.vy += (rx / dist) * tang * dt;
          }

          d.x += d.vx * dt;
          d.y += d.vy * dt;

          const dAlpha = d.alpha * Math.max(ZERO, ONE - Math.max(ZERO, ep - 0.6) / 0.4);
          if (dAlpha <= 0.01) continue;

          ctx.fillStyle = rgba(d.rgb, dAlpha);
          ctx.beginPath();
          ctx.arc(d.x, d.y, d.size, ZERO, TWO_PI);
          ctx.fill();
        }
      }

      if (p < ONE) {
        rafId = window.requestAnimationFrame(frame);
      } else {
        markSeen();
        onDoneRef.current();
      }
    };

    rafId = window.requestAnimationFrame(frame);
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
      window.removeEventListener("keydown", handleKey);
    };
  }, [active, stage]);

  if (!active) return null;

  const phaseLabels = [
    copy.bigBang.phaseSingularity,
    copy.bigBang.phaseIgnition,
    copy.bigBang.phaseInflation,
    copy.bigBang.phaseOnline,
  ];

  return (
    <div
      className={`bigbang-overlay ${exiting ? "is-exiting" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label={copy.bigBang.subtitle}
    >
      <canvas ref={canvasRef} className="bigbang-canvas" />

      {stage === "gate" ? (
        <div className="bigbang-gate-shell">
          <div className="bigbang-gate-top">
            <span className="bigbang-phase">{copy.bigBang.gateCode}</span>
            <span className="bigbang-phase">{copy.bigBang.title}</span>
          </div>

          <div className="bigbang-gate-center">
            <span className="hero-eyebrow hero-eyebrow-pill">
              <Sparkles aria-hidden="true" className="btn-icon" />
              {copy.bigBang.gateBadge}
            </span>
            <h1 className="hero-title bigbang-gate-title">{copy.bigBang.gateHeading}</h1>
            <p className="hero-lead bigbang-gate-lead">{copy.bigBang.gateLead}</p>

            <div className="bigbang-gate-actions">
              <button
                type="button"
                className="btn btn-primary bigbang-start-btn"
                onClick={onStart}
              >
                <Play aria-hidden="true" className="btn-icon" />
                <span>{copy.bigBang.startBtn}</span>
              </button>
              <button
                type="button"
                className="btn bigbang-skip-btn"
                onClick={() => {
                  markSeen();
                  onDone();
                }}
              >
                <span>{copy.bigBang.enterQuietBtn}</span>
              </button>
            </div>
          </div>

          <div className="bigbang-bottom-bar">
            <span className="bigbang-phase">{copy.bigBang.subtitle}</span>
          </div>
        </div>
      ) : (
        <>
          <div className={`bigbang-center-hud ${phaseIdx >= ONE ? "is-visible" : ""}`}>
            <span className="bigbang-kicker">{copy.bigBang.title}</span>
            <strong className="bigbang-subtitle">{copy.bigBang.subtitle}</strong>
          </div>
          <div className="bigbang-bottom-bar">
            <span className="bigbang-phase">{phaseLabels[phaseIdx] ?? copy.bigBang.phaseSingularity}</span>
            <button
              type="button"
              className="btn bigbang-skip-btn"
              onClick={() => {
                markSeen();
                onDone();
              }}
            >
              <Sparkles aria-hidden="true" className="btn-icon" />
              <span>{copy.bigBang.skipLabel}</span>
            </button>
          </div>
        </>
      )}
    </div>
  );
}
