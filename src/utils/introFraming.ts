import { Point2D } from '../types/rig';
import {
  PAPER_HEIGHT,
  PAPER_WIDTH,
  computeSymmetricalCenterPan,
  computeSymmetricalFitZoom,
} from './proportions';

export const INTRO_GREETING_TEXT = 'Greetings, pyrson. Have you no name?';
export const INTRO_GREETING_PART_1 = 'Greetings, pyrson....';
export const INTRO_GREETING_LINE_1_SETTLED = 'Greetings, pyrson.';
export const INTRO_GREETING_PART_2 = 'Have you no name?';
export const INTRO_NO_RESPONSE_TEXT = 'Have no name.';
export const INTRO_Y_LABEL = 'Yes, I have no name';
export const INTRO_N_LABEL = 'No, I have a name';
export const INTRO_DRAG_PROMPT_LINE_1 = 'Look with the faceplate to choose Y or N.';
export const INTRO_DRAG_PROMPT_LINE_2 = 'Hands & fingers can touch either mark too.';
export const INTRO_DRAG_PROMPT = `${INTRO_DRAG_PROMPT_LINE_1} ${INTRO_DRAG_PROMPT_LINE_2}`;
export const INTRO_DRAG_OR_HOVER_PROMPT = INTRO_DRAG_PROMPT;
export const WELCOME_CAMERA_ZOOM = 0.26;
export const WELCOME_TRANSITION_MS = 1000;
export const INTRO_FACEPLATE_THRESHOLD_PX = 36;
export const INTRO_TARGET_OFFSET_PX = 140;
export const INTRO_TARGET_Y_OFFSET_PX = -84;
export const INTRO_TARGET_RADIUS_PX = 48;

export const INTRO_MARGIN_Y = 364; // ~1 head length above top of head (486 - 122)
export const INTRO_MARGIN_WIDTH = 640;
export const INTRO_MARGIN_HEIGHT = 118;

// Keep the opening camera on the upper torso while leaving generous room for both Y/N labels and top greeting.
export const INTRO_CAMERA_FRAME = {
  minX: PAPER_WIDTH / 2 - 580,
  maxX: PAPER_WIDTH / 2 + 580,
  minY: 185,
  maxY: 850,
} as const;

export const Y_EXCLAMATIONS = [
  'Congratulations!',
  'Zounds!',
  'Huzzah!',
  'Brilliant!',
  'Excellent!',
] as const;

export function getRandomYExclamation(): string {
  const index = Math.floor(Math.random() * Y_EXCLAMATIONS.length);
  return Y_EXCLAMATIONS[index];
}

export type IntroChoice = 'Y' | 'N';
export type IntroInputSource = 'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL';

export function getIntroPreferredAffinity(source: IntroInputSource): 'head_senses' | 'touch' {
  return source === 'faceplate' ? 'head_senses' : 'touch';
}

export function canSelectIntroChoice(_source: IntroInputSource): boolean {
  return true;
}

export function canEnterNameArc(_source: IntroInputSource): boolean {
  return true;
}

export interface FaceplateChoiceEvaluation {
  choice: IntroChoice | null;
  deltaX: number;
  progressY: number;
  progressN: number;
  placedOnTop: boolean;
}

export function getIntroTargetPoints(restLip: Point2D): {
  targetY: Point2D;
  targetN: Point2D;
  axisY: number;
} {
  const axisY = restLip.y + INTRO_TARGET_Y_OFFSET_PX;
  return {
    axisY,
    targetY: { x: restLip.x - INTRO_TARGET_OFFSET_PX, y: axisY },
    targetN: { x: restLip.x + INTRO_TARGET_OFFSET_PX, y: axisY },
  };
}

export function isPlacedOnTop(
  point: Point2D,
  target: Point2D,
  hitRadius = INTRO_TARGET_RADIUS_PX
): boolean {
  return Math.hypot(point.x - target.x, point.y - target.y) <= hitRadius;
}

export function resolveFaceplateTargetChoice(
  isFaceplateClickedDown: boolean,
  restLip: Point2D,
  points: readonly (Point2D | null | undefined)[],
  hitRadius = INTRO_TARGET_RADIUS_PX
): IntroChoice | null {
  if (!isFaceplateClickedDown) return null;
  const { targetY, targetN } = getIntroTargetPoints(restLip);

  for (const pt of points) {
    if (!pt) continue;
    if (isPlacedOnTop(pt, targetY, hitRadius)) return 'Y';
    if (isPlacedOnTop(pt, targetN, hitRadius)) return 'N';
  }
  return null;
}

export const FACEPLATE_SPOTLIGHT_MAX_MULTIPLIER = 2;
export const FACEPLATE_SPOTLIGHT_REACH_MULTIPLIER = 5;
export const FACEPLATE_SPOTLIGHT_TRANSITION_MS = 1000;
export const FACEPLATE_SPOTLIGHT_ABSORPTION_RATIO = 0.56;
export const FACEPLATE_CURSOR_RANGE_MULTIPLIER = 3;
export const CURSOR_STOP_DELAY_MS = 180;

export function computeFaceplateSpotlightMetrics(
  faceplateRadiusPx: number,
  isCursorStopped: boolean
): {
  scale: number;
  baseRadiusPx: number;
  maxRadiusPx: number;
  currentRadiusPx: number;
} {
  const safeR = Math.max(8, faceplateRadiusPx);
  const baseRadiusPx = safeR * 1.9;
  const maxRadiusPx = baseRadiusPx * FACEPLATE_SPOTLIGHT_MAX_MULTIPLIER;
  const scale = isCursorStopped ? FACEPLATE_SPOTLIGHT_MAX_MULTIPLIER : 1;
  return {
    scale,
    baseRadiusPx,
    maxRadiusPx,
    currentRadiusPx: isCursorStopped ? maxRadiusPx : baseRadiusPx,
  };
}

export function computeIntroCamera(
  vw: number,
  vh: number,
  canvasOrigin: Point2D = { x: PAPER_WIDTH / 2, y: PAPER_HEIGHT / 2 }
): { zoom: number; pan: Point2D } {
  const safeWidth = Math.max(120, vw - 24);
  const safeHeight = Math.max(120, vh - 24);
  const frameWidth = INTRO_CAMERA_FRAME.maxX - INTRO_CAMERA_FRAME.minX;
  const frameHeight = INTRO_CAMERA_FRAME.maxY - INTRO_CAMERA_FRAME.minY;
  const zoom = Math.max(
    0.1,
    Math.min(1.5, Number(Math.min(safeWidth / frameWidth, safeHeight / frameHeight).toFixed(4)))
  );
  const frameCenterX = (INTRO_CAMERA_FRAME.minX + INTRO_CAMERA_FRAME.maxX) / 2;
  const frameCenterY = (INTRO_CAMERA_FRAME.minY + INTRO_CAMERA_FRAME.maxY) / 2;
  return {
    zoom,
    pan: {
      x: vw / 2 - frameCenterX * zoom,
      y: vh / 2 - frameCenterY * zoom,
    },
  };
}

export function computeWelcomeCamera(
  vw: number,
  vh: number,
  canvasOrigin: Point2D = { x: PAPER_WIDTH / 2, y: PAPER_HEIGHT / 2 }
): { zoom: number; pan: Point2D } {
  return {
    zoom: WELCOME_CAMERA_ZOOM,
    pan: {
      x: vw / 2 - canvasOrigin.x * WELCOME_CAMERA_ZOOM,
      y: vh / 2 - canvasOrigin.y * WELCOME_CAMERA_ZOOM,
    },
  };
}

/** Soft-sided conical beam from the faceplate spotlight toward the navel halo. */
export function computeFaceplateLightConePath(
  faceplate: Point2D,
  navel: Point2D,
  progress = 1,
  maxHalfWidth = 150
): string {
  const dx = navel.x - faceplate.x;
  const dy = navel.y - faceplate.y;
  const length = Math.hypot(dx, dy);
  const blend = Math.max(0, Math.min(1, progress));
  if (length < 1 || blend <= 0) return '';
  const halfWidth = maxHalfWidth * blend;
  const nx = (-dy / length) * halfWidth;
  const ny = (dx / length) * halfWidth;
  const shoulderX = faceplate.x + dx * 0.68;
  const shoulderY = faceplate.y + dy * 0.68;
  return [
    `M ${faceplate.x.toFixed(2)} ${faceplate.y.toFixed(2)}`,
    `C ${(shoulderX + nx * 0.14).toFixed(2)} ${(shoulderY + ny * 0.14).toFixed(2)} ${(navel.x + nx).toFixed(2)} ${(navel.y + ny).toFixed(2)} ${(navel.x + nx).toFixed(2)} ${(navel.y + ny).toFixed(2)}`,
    `Q ${navel.x.toFixed(2)} ${navel.y.toFixed(2)} ${(navel.x - nx).toFixed(2)} ${(navel.y - ny).toFixed(2)}`,
    `C ${(navel.x - nx).toFixed(2)} ${(navel.y - ny).toFixed(2)} ${(shoulderX - nx * 0.14).toFixed(2)} ${(shoulderY - ny * 0.14).toFixed(2)} ${faceplate.x.toFixed(2)} ${faceplate.y.toFixed(2)} Z`,
  ].join(' ');
}

export function computeFaceplateLightProgress(
  startFaceplate: Point2D,
  currentFaceplate: Point2D,
  maxSeeingRangePx: number
): number {
  const blendRange = Math.max(1, maxSeeingRangePx * 0.5);
  const distance = Math.hypot(
    currentFaceplate.x - startFaceplate.x,
    currentFaceplate.y - startFaceplate.y
  );
  const t = Math.max(0, Math.min(1, distance / blendRange));
  return t * t * (3 - 2 * t);
}

export function computeFaceplateHaloMorphTransform(
  navel: Point2D,
  faceplate: Point2D,
  progress: number
): string {
  const blend = Math.max(0, Math.min(1, progress));
  const dx = faceplate.x - navel.x;
  const dy = faceplate.y - navel.y;
  const angle = (Math.atan2(dy, dx) * 180) / Math.PI - 90;
  const shiftX = dx * 0.08 * blend;
  const shiftY = dy * 0.08 * blend;
  const squeeze = 1 - 0.28 * blend;
  const stretch = 1 + 0.42 * blend;
  return [
    `translate(${(navel.x + shiftX).toFixed(2)} ${(navel.y + shiftY).toFixed(2)})`,
    `rotate(${angle.toFixed(2)})`,
    `scale(${squeeze.toFixed(3)} ${stretch.toFixed(3)})`,
    `translate(${-navel.x.toFixed(2)} ${-navel.y.toFixed(2)})`,
  ].join(' ');
}

export const SPOTLIGHT_ABSORB_DURATION_MS = 420;
export const SPOTLIGHT_SHOOT_DURATION_MS = 380;
export const SPOTLIGHT_RELEASE_DURATION_MS = 300;

export type SpotlightPhase = 'idle' | 'absorbing' | 'emitting';

export interface SpotlightPhaseProgress {
  absorbProgress: number;
  shootProgress: number;
}

function clamp01(val: number): number {
  return Math.max(0, Math.min(1, val));
}

export function smoothstep01(t: number): number {
  const u = clamp01(t);
  return u * u * (3 - 2 * u);
}

function lerpHexColor(fromHex: string, toHex: string, t: number): string {
  const u = clamp01(t);
  const parse = (hex: string): [number, number, number] => {
    const clean = hex.replace('#', '');
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  };
  const [r1, g1, b1] = parse(fromHex);
  const [r2, g2, b2] = parse(toHex);
  const r = Math.round(r1 + (r2 - r1) * u);
  const g = Math.round(g1 + (g2 - g1) * u);
  const b = Math.round(b1 + (b2 - b1) * u);
  return `#${[r, g, b].map((c) => c.toString(16).padStart(2, '0')).join('')}`;
}

/**
 * Advances sequential spotlight phases cleanly:
 * 1) Active: absorbProgress 0 -> 1 first, then once >= 0.92, shootProgress 0 -> 1.
 * 2) Released: shootProgress 1 -> 0 first, then absorbProgress 1 -> 0.
 */
export function stepSpotlightTransition(
  current: SpotlightPhaseProgress,
  isActive: boolean,
  dtMs: number
): SpotlightPhaseProgress {
  const safeDt = Math.max(0, dtMs);
  let absorb = clamp01(current.absorbProgress);
  let shoot = clamp01(current.shootProgress);

  if (isActive) {
    absorb = clamp01(absorb + safeDt / SPOTLIGHT_ABSORB_DURATION_MS);
    if (absorb >= 0.92) {
      shoot = clamp01(shoot + safeDt / SPOTLIGHT_SHOOT_DURATION_MS);
    }
  } else {
    shoot = clamp01(shoot - safeDt / SPOTLIGHT_RELEASE_DURATION_MS);
    if (shoot <= 0.35) {
      absorb = clamp01(absorb - safeDt / SPOTLIGHT_RELEASE_DURATION_MS);
    }
  }

  return { absorbProgress: absorb, shootProgress: shoot };
}

export function getSpotlightPhaseLabel(state: SpotlightPhaseProgress): SpotlightPhase {
  if (state.shootProgress > 0.02) return 'emitting';
  if (state.absorbProgress > 0.02) return 'absorbing';
  return 'idle';
}

export interface HaloAbsorptionState {
  center: Point2D;
  scale: number;
  opacity: number;
  greenTintRatio: number;
  rimOpacity: number;
}

/**
 * Computes the position, contraction scale, and fade as the halo behind the figure
 * absorbs cleanly into the radius of the faceplate.
 */
export function computeHaloAbsorptionState(
  navel: Point2D,
  faceplate: Point2D,
  faceplateRadiusPx: number,
  outerHaloRadiusPx: number,
  absorbProgress: number
): HaloAbsorptionState {
  const eased = smoothstep01(absorbProgress);
  const targetScale = Math.max(0.015, faceplateRadiusPx / Math.max(1, outerHaloRadiusPx));
  // Pull center smoothly from navel into the faceplate center
  const pull = smoothstep01(Math.min(1, eased * 1.08));
  const center: Point2D = {
    x: navel.x + (faceplate.x - navel.x) * pull,
    y: navel.y + (faceplate.y - navel.y) * pull,
  };
  // Contract radius smoothly down to exact faceplate radius
  const shrinkCurve = Math.pow(eased, 0.85);
  const scale = 1 - (1 - targetScale) * shrinkCurve;
  // Stay visible while contracting, then dissolve cleanly right as it enters the faceplate rim
  const dissolve = eased <= 0.78 ? 0 : smoothstep01((eased - 0.78) / 0.22);
  const opacity = Math.max(0, 1 - dissolve);
  const rimOpacity = eased > 0.06 ? Math.sin(eased * Math.PI) * 0.9 : 0;

  return {
    center,
    scale,
    opacity,
    greenTintRatio: eased,
    rimOpacity,
  };
}

export interface FaceplateGreenCharge {
  fillHex: string;
  rimHex: string;
  coreGlowOpacity: number;
  chargeIntensity: number;
}

/**
 * Faceplate progressively shifts from its resting purple into luminous bright green
 * as it absorbs the halo, then holds bright green during spotlight emission.
 */
export function computeFaceplateGreenCharge(
  absorbProgress: number,
  shootProgress: number,
  darkMode: boolean
): FaceplateGreenCharge {
  const absorb = smoothstep01(absorbProgress);
  const shoot = smoothstep01(shootProgress);
  const chargeIntensity = clamp01(Math.max(absorb, shoot));
  const baseHex = darkMode ? '#D8B4FE' : '#A855F7';
  const midGreen = '#22C55E';
  const brightGreen = '#4ADE80';
  const peakGreen = '#86EFAC';

  let fillHex = baseHex;
  if (absorb <= 0.55) {
    fillHex = lerpHexColor(baseHex, midGreen, absorb / 0.55);
  } else {
    fillHex = lerpHexColor(midGreen, brightGreen, (absorb - 0.55) / 0.45);
  }
  if (shoot > 0) {
    fillHex = lerpHexColor(fillHex, peakGreen, shoot * 0.65);
  }

  const rimHex = lerpHexColor(baseHex, '#BBF7D0', chargeIntensity);
  const coreGlowOpacity = clamp01(absorb * 0.75 + shoot * 0.25);

  return {
    fillHex,
    rimHex,
    coreGlowOpacity,
    chargeIntensity,
  };
}

export interface SpotlightConeResult {
  pathD: string;
  target: Point2D;
  stageDimOpacity: number;
  reachPx: number;
}

/**
 * Shoots a clean conical spotlight outward from the faceplate along its gaze direction
 * while dimming the surrounding stage background.
 */
export function computeSpotlightBeamState(
  faceplate: Point2D,
  gazeTarget: Point2D | null,
  fallbackTarget: Point2D,
  shootProgress: number,
  faceplateRadiusPx: number,
  maxReachPx: number,
  darkMode: boolean
): SpotlightConeResult {
  const shoot = smoothstep01(shootProgress);
  if (shoot <= 0.005) {
    return {
      pathD: '',
      target: faceplate,
      stageDimOpacity: 0,
      reachPx: 0,
    };
  }

  const refPt =
    gazeTarget && Math.hypot(gazeTarget.x - faceplate.x, gazeTarget.y - faceplate.y) > 8
      ? gazeTarget
      : fallbackTarget;
  const dx = refPt.x - faceplate.x;
  const dy = refPt.y - faceplate.y;
  const len = Math.hypot(dx, dy);
  const ux = len > 1e-4 ? dx / len : 0;
  const uy = len > 1e-4 ? dy / len : 1;

  const reachPx = faceplateRadiusPx + (maxReachPx - faceplateRadiusPx) * shoot;
  const target: Point2D = {
    x: faceplate.x + ux * reachPx,
    y: faceplate.y + uy * reachPx,
  };

  const nearHalf = faceplateRadiusPx * 0.92;
  const farHalf = nearHalf + reachPx * 0.34;
  const nx = -uy;
  const ny = ux;

  const p1x = faceplate.x + nx * nearHalf;
  const p1y = faceplate.y + ny * nearHalf;
  const p2x = target.x + nx * farHalf;
  const p2y = target.y + ny * farHalf;
  const p3x = target.x - nx * farHalf;
  const p3y = target.y - ny * farHalf;
  const p4x = faceplate.x - nx * nearHalf;
  const p4y = faceplate.y - ny * nearHalf;

  const capCtrlX = target.x + ux * (farHalf * 0.38);
  const capCtrlY = target.y + uy * (farHalf * 0.38);

  const pathD = [
    `M ${p1x.toFixed(2)} ${p1y.toFixed(2)}`,
    `L ${p2x.toFixed(2)} ${p2y.toFixed(2)}`,
    `Q ${capCtrlX.toFixed(2)} ${capCtrlY.toFixed(2)} ${p3x.toFixed(2)} ${p3y.toFixed(2)}`,
    `L ${p4x.toFixed(2)} ${p4y.toFixed(2)} Z`,
  ].join(' ');

  return {
    pathD,
    target,
    stageDimOpacity: shoot * (darkMode ? 0.80 : 0.74),
    reachPx,
  };
}

export function evaluateFaceplateChoice(
  lipX: number,
  restLipX: number,
  thresholdPx: number = INTRO_FACEPLATE_THRESHOLD_PX,
  lipY?: number,
  restLipY?: number
): FaceplateChoiceEvaluation {
  const deltaX = lipX - restLipX;
  const safeThreshold = Math.max(1, thresholdPx);
  const progressY = Math.max(0, Math.min(1, -deltaX / safeThreshold));
  const progressN = Math.max(0, Math.min(1, deltaX / safeThreshold));

  const baseLipY = restLipY ?? 547.25;
  const { targetY: targetPtY, targetN: targetPtN } = getIntroTargetPoints({
    x: restLipX,
    y: baseLipY,
  });
  const currentY = lipY ?? targetPtY.y;

  const onTopOfY = Math.hypot(lipX - targetPtY.x, currentY - targetPtY.y) <= INTRO_TARGET_RADIUS_PX;
  const onTopOfN = Math.hypot(lipX - targetPtN.x, currentY - targetPtN.y) <= INTRO_TARGET_RADIUS_PX;

  const choice: IntroChoice | null =
    onTopOfY || deltaX <= -safeThreshold
      ? 'Y'
      : onTopOfN || deltaX >= safeThreshold
      ? 'N'
      : null;

  return {
    choice,
    deltaX,
    progressY: onTopOfY ? 1 : progressY,
    progressN: onTopOfN ? 1 : progressN,
    placedOnTop: onTopOfY || onTopOfN,
  };
}

export function computeFaceplateSeeingRangeMaxPx(
  faceplateCenter: Point2D,
  vitruvianOrigin: Point2D,
  vitruvianRadius: number
): number {
  const dx = faceplateCenter.x - vitruvianOrigin.x;
  const verticalSpan = Math.sqrt(
    Math.max(0, vitruvianRadius * vitruvianRadius - dx * dx)
  );
  const circleTopY = vitruvianOrigin.y - verticalSpan;
  return Math.max(
    24,
    Math.abs(faceplateCenter.y - circleTopY) * FACEPLATE_CURSOR_RANGE_MULTIPLIER
  );
}

export function easeFaceplateSeeingCursor(
  anchorCenter: Point2D,
  rawTargetWorld: Point2D,
  maxRangePx: number
): Point2D {
  // The pointer should settle by the midpoint of the available sight range;
  // Shift-drag bypasses this helper in the canvas interaction layer.
  const safeMax = Math.max(1, maxRangePx * 0.5);
  const dx = rawTargetWorld.x - anchorCenter.x;
  const dy = rawTargetWorld.y - anchorCenter.y;
  const dist = Math.hypot(dx, dy);
  if (dist <= 1e-6) {
    return { x: anchorCenter.x, y: anchorCenter.y };
  }
  const easedDist = safeMax * Math.tanh(dist / safeMax);
  const scale = easedDist / dist;
  return {
    x: anchorCenter.x + dx * scale,
    y: anchorCenter.y + dy * scale,
  };
}

export const DOUBLE_LINE_TOP_WORLD_Y = 370;
export const PLANQUETTE_TITLE = 'Spell your name';
export const PLANQUETTE_WARNING = 'WARNING RESULTS ARE FINAL';
export const OPTIMIZING_NAME_BANNER = 'OPTIMIZING YOUR NAME';
export const TARGET_OPTIMIZED_NAME = 'Bytruvyus';
export const PLANQUETTE_IDLE_COMMIT_MS = 5000;

export interface NameOptimizationStep {
  text: string;
  activeIndex: number;
  action: 'init' | 'twist' | 'backspace' | 'type' | 'morph' | 'done';
  keyLabel?: string;
  dwellMs: number;
}

const SIM_NEIGHBORS: Record<string, string> = {
  a: 'eouqs', b: 'pvhdn', c: 'sktx', d: 'tbfr', e: 'iyuoa', f: 'vtg',
  g: 'jybh', h: 'nbj', i: 'ylue', j: 'iygh', k: 'ctil', l: 'itj',
  m: 'nuvw', n: 'muhb', o: 'uiqa', p: 'brlo', q: 'oau', r: 'tvny',
  s: 'zcxa', t: 'dryf', u: 'vyio', v: 'ubwf', w: 'vuy', x: 'szc',
  y: 'iuvt', z: 'sx',
};

function nextSimilarChar(fromChar: string, toChar: string): string {
  const start = fromChar.toLowerCase();
  const goal = toChar.toLowerCase();
  if (start === goal) return toChar;
  const direct = SIM_NEIGHBORS[start];
  if (!direct || !SIM_NEIGHBORS[goal]) return toChar;
  if (direct.includes(goal)) return toChar;
  const queue: Array<[string, string | null]> = [[start, null]];
  const seen = new Set<string>([start]);
  while (queue.length > 0) {
    const [cur, firstHop] = queue.shift()!;
    for (const nb of SIM_NEIGHBORS[cur] ?? '') {
      const hop = firstHop ?? nb;
      if (nb === goal) return hop;
      if (!seen.has(nb)) {
        seen.add(nb);
        queue.push([nb, hop]);
      }
    }
  }
  return toChar;
}

function getDecoyNeighbor(targetChar: string): string | null {
  const nbs = SIM_NEIGHBORS[targetChar.toLowerCase()];
  if (!nbs) return null;
  for (const ch of nbs) {
    if (ch !== targetChar.toLowerCase()) return ch;
  }
  return null;
}

export function buildNameOptimizationSteps(
  rawInput: string,
  targetName: string = TARGET_OPTIMIZED_NAME
): NameOptimizationStep[] {
  const source = rawInput.trim().replace(/\s+/g, ' ');
  const target = Array.from(targetName);
  const chars = Array.from(source);
  const steps: NameOptimizationStep[] = [
    { text: source, activeIndex: 0, action: 'init', dwellMs: 420 },
  ];

  // Phase 1: Rubik's-cube adjacent twists to orbit matching letters toward their target slots
  let twists = 0;
  for (let i = 0; i < target.length && twists < 6; i++) {
    if (chars[i]?.toLowerCase() === target[i].toLowerCase()) continue;
    const matchIdx = chars.findIndex((c, idx) => {
      if (idx === i || Math.abs(idx - i) > 4) return false;
      if (idx < target.length && c.toLowerCase() === target[idx].toLowerCase()) return false;
      return c.toLowerCase() === target[i].toLowerCase();
    });
    if (matchIdx === -1) continue;
    const dest = Math.min(i, chars.length - 1);
    if (matchIdx > dest) {
      for (let k = matchIdx; k > dest && twists < 6; k--) {
        const tmp = chars[k - 1];
        chars[k - 1] = chars[k];
        chars[k] = tmp;
        twists += 1;
        steps.push({
          text: chars.join(''),
          activeIndex: k - 1,
          action: 'twist',
          keyLabel: '⇄',
          dwellMs: 320,
        });
      }
    } else if (matchIdx < dest) {
      for (let k = matchIdx; k < dest && twists < 6; k++) {
        const tmp = chars[k + 1];
        chars[k + 1] = chars[k];
        chars[k] = tmp;
        twists += 1;
        steps.push({
          text: chars.join(''),
          activeIndex: k + 1,
          action: 'twist',
          keyLabel: '⇄',
          dwellMs: 320,
        });
      }
    }
  }

  // Phase 2: Live keyboard corrections, similarity hops, and occasional decoy feints
  let feints = 0;
  for (let i = 0; i < target.length; i++) {
    const goal = target[i];
    if (i >= chars.length) {
      const decoy = feints < 2 ? getDecoyNeighbor(goal) : null;
      if (decoy) {
        feints += 1;
        chars.push(decoy);
        steps.push({ text: chars.join(''), activeIndex: i, action: 'type', keyLabel: decoy, dwellMs: 340 });
        chars.pop();
        steps.push({ text: chars.join(''), activeIndex: i, action: 'backspace', keyLabel: '⌫', dwellMs: 260 });
      }
      chars.push(goal);
      steps.push({ text: chars.join(''), activeIndex: i, action: 'type', keyLabel: goal, dwellMs: 350 });
      continue;
    }

    if (chars[i] === goal) continue;

    // 1-2 similarity hops before snapping or keyboard-correcting into goal
    const hop1 = nextSimilarChar(chars[i], goal);
    if (hop1 !== goal && hop1 !== chars[i]) {
      chars[i] = hop1;
      steps.push({ text: chars.join(''), activeIndex: i, action: 'morph', keyLabel: hop1, dwellMs: 330 });
    }

    const doFeint = feints < 2 && chars[i].toLowerCase() !== goal.toLowerCase();
    if (doFeint) {
      const decoy = getDecoyNeighbor(goal);
      if (decoy && decoy !== chars[i].toLowerCase()) {
        feints += 1;
        chars.splice(i, 1);
        steps.push({ text: chars.join(''), activeIndex: i, action: 'backspace', keyLabel: '⌫', dwellMs: 250 });
        chars.splice(i, 0, decoy);
        steps.push({ text: chars.join(''), activeIndex: i, action: 'type', keyLabel: decoy, dwellMs: 360 });
        chars.splice(i, 1);
        steps.push({ text: chars.join(''), activeIndex: i, action: 'backspace', keyLabel: '⌫', dwellMs: 260 });
        chars.splice(i, 0, goal);
        steps.push({ text: chars.join(''), activeIndex: i, action: 'type', keyLabel: goal, dwellMs: 360 });
        continue;
      }
    }

    if (chars[i] !== goal) {
      chars[i] = goal;
      steps.push({ text: chars.join(''), activeIndex: i, action: 'type', keyLabel: goal, dwellMs: 330 });
    }
  }

  // Phase 3: Backspace any leftover trailing characters beyond targetName
  while (chars.length > target.length) {
    chars.pop();
    steps.push({
      text: chars.join(''),
      activeIndex: Math.max(0, chars.length),
      action: 'backspace',
      keyLabel: '⌫',
      dwellMs: 240,
    });
  }

  steps.push({
    text: targetName,
    activeIndex: targetName.length,
    action: 'done',
    keyLabel: '⏎',
    dwellMs: 950,
  });
  return steps;
}

export const PLANQUETTE_CHARS = [
  ' ',
  'A',
  'B',
  'C',
  'D',
  'E',
  'F',
  'G',
  'H',
  'I',
  'J',
  'K',
  'L',
  'M',
  'N',
  'O',
  'P',
  'Q',
  'R',
  'S',
  'T',
  'U',
  'V',
  'W',
  'X',
  'Y',
  'Z',
  ' ',
] as const;

export const PLANQUETTE_ARC_RADIUS = 510;
export const PLANQUETTE_ARC_CENTER_Y = 900;
export const PLANQUETTE_ARC_HALF_SPAN_DEG = 58;
export const PLANQUETTE_ARC_FONT_SIZE = 40;
export const PLANQUETTE_ARC_HIT_BAND_PX = 36;

export interface PlanquetteArcLetter {
  index: number;
  char: string;
  label: string;
  isSpace: boolean;
  angleDeg: number;
  x: number;
  y: number;
}

export interface PlanquetteArcLayout {
  centerX: number;
  centerY: number;
  radius: number;
  halfSpanDeg: number;
  stepDeg: number;
  fontSize: number;
  hitBandPx: number;
  apexY: number;
  letters: PlanquetteArcLetter[];
}

export const PLANQUETTE_CAMERA_FRAME = {
  halfWidth: 540,
  minY: 128,
  maxY: 910,
} as const;

export function computePlanquetteCamera(
  vw: number,
  vh: number,
  originX = PAPER_WIDTH / 2,
  _originY = PAPER_HEIGHT / 2
): { zoom: number; pan: Point2D } {
  const safeWidth = Math.max(160, vw - 32);
  const safeHeight = Math.max(160, vh - 28);
  const frameWidth = PLANQUETTE_CAMERA_FRAME.halfWidth * 2;
  const frameHeight = PLANQUETTE_CAMERA_FRAME.maxY - PLANQUETTE_CAMERA_FRAME.minY;
  const zoom = Math.max(
    0.45,
    Math.min(1.45, Number(Math.min(safeWidth / frameWidth, safeHeight / frameHeight).toFixed(4)))
  );
  const frameCenterY = (PLANQUETTE_CAMERA_FRAME.minY + PLANQUETTE_CAMERA_FRAME.maxY) / 2;
  return {
    zoom,
    pan: {
      x: vw / 2 - originX * zoom,
      y: vh / 2 - frameCenterY * zoom,
    },
  };
}

export function computePlanquetteArc(
  originX = 681.5,
  originY = PLANQUETTE_ARC_CENTER_Y,
  radius = PLANQUETTE_ARC_RADIUS,
  halfSpanDeg = PLANQUETTE_ARC_HALF_SPAN_DEG
): PlanquetteArcLayout {
  const count = PLANQUETTE_CHARS.length;
  const stepDeg = (halfSpanDeg * 2) / Math.max(1, count - 1);
  const letters: PlanquetteArcLetter[] = PLANQUETTE_CHARS.map((char, index) => {
    const angleDeg = -halfSpanDeg + index * stepDeg;
    const rad = (angleDeg * Math.PI) / 180;
    const isSpace = char === ' ';
    return {
      index,
      char,
      label: isSpace ? '␣' : char,
      isSpace,
      angleDeg,
      x: originX + radius * Math.sin(rad),
      y: originY - radius * Math.cos(rad),
    };
  });

  return {
    centerX: originX,
    centerY: originY,
    radius,
    halfSpanDeg,
    stepDeg,
    fontSize: PLANQUETTE_ARC_FONT_SIZE,
    hitBandPx: PLANQUETTE_ARC_HIT_BAND_PX,
    apexY: originY - radius,
    letters,
  };
}

export function hitTestPlanquetteArc(
  worldX: number,
  worldY: number,
  layout: PlanquetteArcLayout
): PlanquetteArcLetter | null {
  const dx = worldX - layout.centerX;
  const dy = layout.centerY - worldY;
  const radialDist = Math.hypot(dx, dy);
  if (Math.abs(radialDist - layout.radius) > layout.hitBandPx) {
    return null;
  }

  const angleDeg = (Math.atan2(dx, dy) * 180) / Math.PI;
  const maxAngle = layout.halfSpanDeg + layout.stepDeg * 0.65;
  if (Math.abs(angleDeg) > maxAngle) {
    return null;
  }

  const rawIdx = Math.round((angleDeg + layout.halfSpanDeg) / layout.stepDeg);
  const idx = Math.max(0, Math.min(layout.letters.length - 1, rawIdx));
  return layout.letters[idx] ?? null;
}

export function projectFaceplateToPlanquetteArc(
  headWorld: Point2D,
  lipWorld: Point2D,
  pointerWorld: Point2D,
  layout: PlanquetteArcLayout
): Point2D {
  const ptrDx = pointerWorld.x - headWorld.x;
  const ptrDy = pointerWorld.y - headWorld.y;
  const ptrLen = Math.hypot(ptrDx, ptrDy);

  // If pointer is already on the outer arc band, track it directly
  const ptrRadius = Math.hypot(pointerWorld.x - layout.centerX, layout.centerY - pointerWorld.y);
  if (
    Math.abs(ptrRadius - layout.radius) <= layout.hitBandPx &&
    pointerWorld.y <= layout.centerY
  ) {
    return pointerWorld;
  }

  // Raycast upward/outward faceplate sightline onto the Ouija arc circle
  const aimingAtArc = ptrLen > 12 && pointerWorld.y <= headWorld.y + 40;
  if (!aimingAtArc) {
    return lipWorld;
  }

  const ux = ptrDx / ptrLen;
  const uy = ptrDy / ptrLen;
  const ox = headWorld.x - layout.centerX;
  const oy = headWorld.y - layout.centerY;
  const b = ox * ux + oy * uy;
  const c = ox * ox + oy * oy - layout.radius * layout.radius;
  const disc = b * b - c;
  if (disc < 0) {
    return lipWorld;
  }

  const t = -b + Math.sqrt(disc);
  if (t <= 0) {
    return lipWorld;
  }

  const hitX = headWorld.x + t * ux;
  const hitY = headWorld.y + t * uy;
  const angleDeg = (Math.atan2(hitX - layout.centerX, layout.centerY - hitY) * 180) / Math.PI;
  const clampedAngle = Math.max(
    -layout.halfSpanDeg - layout.stepDeg * 0.4,
    Math.min(layout.halfSpanDeg + layout.stepDeg * 0.4, angleDeg)
  );
  const rad = (clampedAngle * Math.PI) / 180;
  return {
    x: layout.centerX + layout.radius * Math.sin(rad),
    y: layout.centerY - layout.radius * Math.cos(rad),
  };
}

export const SPOTLIGHT_FIREBALL_DURATION_MS = 560;

export interface SpotlightFireballEmber {
  x: number;
  y: number;
  radiusPx: number;
  opacity: number;
}

export interface SpotlightFireballVisualFrame {
  active: boolean;
  progress: number;
  origin: Point2D;
  target: Point2D;
  head: Point2D;
  tail: Point2D;
  angleDeg: number;
  coreRadiusPx: number;
  haloRadiusPx: number;
  opacity: number;
  impactRingRadiusPx: number;
  impactRingOpacity: number;
  embers: SpotlightFireballEmber[];
}

export function computeSpotlightFireballFrame(
  origin: Point2D,
  cursorAtRelease: Point2D,
  progress: number,
  chargeIntensity = 1
): SpotlightFireballVisualFrame {
  const p = Math.max(0, Math.min(1, progress));
  const dx = cursorAtRelease.x - origin.x;
  const dy = cursorAtRelease.y - origin.y;
  const rawDist = Math.hypot(dx, dy);
  const ux = rawDist > 1e-4 ? dx / rawDist : 0;
  const uy = rawDist > 1e-4 ? dy / rawDist : 1;
  // Ensure the spit fireball visibly travels outward toward the release cursor vector
  const launchDist = Math.max(135, rawDist);
  const target: Point2D = {
    x: origin.x + ux * launchDist,
    y: origin.y + uy * launchDist,
  };
  const angleDeg = (Math.atan2(uy, ux) * 180) / Math.PI;

  const travelEase = 1 - Math.pow(1 - p, 2.25);
  const tailEase = 1 - Math.pow(1 - Math.max(0, p - 0.14) / 0.86, 1.85);
  const head: Point2D = {
    x: origin.x + (target.x - origin.x) * travelEase,
    y: origin.y + (target.y - origin.y) * travelEase,
  };
  const tail: Point2D = {
    x: origin.x + (target.x - origin.x) * tailEase,
    y: origin.y + (target.y - origin.y) * tailEase,
  };

  const chargeBoost = 0.75 + Math.max(0.15, Math.min(1, chargeIntensity)) * 0.45;
  const fadeOut = p < 0.72 ? 1 : Math.max(0, 1 - (p - 0.72) / 0.28);
  const coreRadiusPx = (16 + Math.sin(Math.min(1, p * 1.2) * Math.PI) * 12) * chargeBoost;
  const haloRadiusPx = coreRadiusPx * (2.35 + p * 0.9);
  const impactProgress = p <= 0.65 ? 0 : (p - 0.65) / 0.35;
  const impactRingRadiusPx = impactProgress > 0 ? 18 + impactProgress * 76 * chargeBoost : 0;
  const impactRingOpacity = impactProgress > 0 ? (1 - impactProgress) * 0.85 : 0;

  const embers: SpotlightFireballEmber[] = [-24, -10, 0, 11, 25].map((spreadDeg, idx) => {
    const emberRad = ((angleDeg + spreadDeg) * Math.PI) / 180;
    const lag = 12 + idx * 7 + p * 34;
    return {
      x: head.x - Math.cos(emberRad) * lag,
      y: head.y - Math.sin(emberRad) * lag,
      radiusPx: Math.max(2, (5.2 - idx * 0.6) * (1 - p * 0.45)),
      opacity: fadeOut * (0.85 - idx * 0.1),
    };
  });

  return {
    active: p > 0 && p < 1,
    progress: p,
    origin,
    target,
    head,
    tail,
    angleDeg,
    coreRadiusPx,
    haloRadiusPx,
    opacity: fadeOut,
    impactRingRadiusPx,
    impactRingOpacity,
    embers,
  };
}

