import { JOINT_SPEC_MAP } from '../data/digitalRig';
import { ArmatureState, ComputedJoint, JointId, Point2D } from '../types/rig';
import {
  createPosePreset,
  evaluateTransitionEasing,
  interpolateArmatures,
  shortestAngleDelta,
} from './kinematics';

let cachedTPoseBaseline: ArmatureState | null = null;
function getTPoseBaseline(): ArmatureState {
  if (!cachedTPoseBaseline) {
    cachedTPoseBaseline = createPosePreset('tpose');
  }
  return cachedTPoseBaseline;
}

export const SIM_FPS = 60;
export const PROJECT_FPS = 12;
export const SIM_FRAME_MS = 1000 / SIM_FPS;
export const PROJECT_FRAME_MS = 1000 / PROJECT_FPS;
export const SIM_FRAMES_PER_PROJECTED = SIM_FPS / PROJECT_FPS; // 5

export const CURSOR_PX_PER_SIM_FRAME = 6.5;
export const HIGH_ENERGY_POSE_THRESHOLD = 0.24;
export const ENERGY_BURST_MIN_MS = 500;
export const ENERGY_BURST_MAX_MS = 680;

export interface PoseEnergyMetrics {
  normalized: number;
  angularEnergy: number;
  strainEnergy: number;
  kineticEnergy: number;
  isHighEnergy: boolean;
  centroid: Point2D;
}

export interface PoseFrame60 {
  simFrameIndex: number;
  armature: ArmatureState;
  energy: number;
  isFinalFrame?: boolean;
}

export interface ProjectedPoseSelection {
  frame: PoseFrame60;
  sourceOffset: number;
  windowSize: number;
  strengthScore: number;
}

export interface EnergyBurstParticle {
  angleRad: number;
  distPx: number;
  radiusPx: number;
  opacity: number;
}

export interface EnergyBurstVisualFrame {
  active: boolean;
  progress: number;
  center: Point2D;
  coreRadiusPx: number;
  coreOpacity: number;
  outerRadiusPx: number;
  outerOpacity: number;
  shockwaveRadiusPx: number;
  shockwaveOpacity: number;
  particles: EnergyBurstParticle[];
}

const ENERGY_JOINT_WEIGHTS: Partial<Record<JointId, number>> = {
  lumbar: 1.35,
  thorax: 1.35,
  neck: 0.9,
  head: 0.9,
  humerusR: 1.5,
  humerusL: 1.5,
  forearmR: 1.25,
  forearmL: 1.25,
  handR: 0.95,
  handL: 0.95,
  thumbR: 0.85,
  thumbL: 0.85,
  femurR: 1.35,
  femurL: 1.35,
  shinR: 1.15,
  shinL: 1.15,
  footR: 0.8,
  footL: 0.8,
  swivelR: 1.1,
  swivelL: 1.1,
  hipR: 1.1,
  hipL: 1.1,
};

const DISTANCE_JOINT_KEYS: readonly JointId[] = [
  'pelvis',
  'lumbar',
  'thorax',
  'neck',
  'head',
  'humerusR',
  'forearmR',
  'handR',
  'thumbR',
  'fingerR',
  'humerusL',
  'forearmL',
  'handL',
  'thumbL',
  'fingerL',
  'femurR',
  'shinR',
  'footR',
  'femurL',
  'shinL',
  'footL',
  'swivelR',
  'swivelL',
  'hipR',
  'hipL',
];

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

/**
 * Measures pose energy in [0..1] from angular deviation vs T-pose, magnetic/thumb strain,
 * root/faceplate displacement, and release cursor velocity.
 */
export function computePoseEnergy(
  armature: ArmatureState,
  computedJoints?: Record<JointId, ComputedJoint>,
  releaseSpeedPxPerSec = 0
): PoseEnergyMetrics {
  const baseline = getTPoseBaseline();
  let weightedAngleSq = 0;
  let totalWeight = 0;
  let peakAngleRatio = 0;

  let centroidSumX = 0;
  let centroidSumY = 0;
  let centroidWeightSum = 0;

  for (const id of DISTANCE_JOINT_KEYS) {
    const cur = armature.joints[id];
    const base = baseline.joints[id];
    if (!cur || !base) continue;
    const weight = ENERGY_JOINT_WEIGHTS[id] ?? 0.7;
    const delta = Math.abs(shortestAngleDelta(cur.localAngle, base.localAngle));
    const ratio = clamp01(delta / 95);
    weightedAngleSq += weight * ratio * ratio;
    totalWeight += weight;
    if (ratio > peakAngleRatio) {
      peakAngleRatio = ratio;
    }

    if (computedJoints?.[id] && delta > 3) {
      const w = delta * weight;
      centroidSumX += computedJoints[id].x * w;
      centroidSumY += computedJoints[id].y * w;
      centroidWeightSum += w;
    }
  }

  const swivelRDelta = Math.abs(shortestAngleDelta(armature.armSwivelR ?? 0, 0));
  const swivelLDelta = Math.abs(shortestAngleDelta(armature.armSwivelL ?? 0, 0));
  const rootRotDelta = Math.abs(shortestAngleDelta(armature.rootRotation, 0));
  const faceplateOffset = Math.hypot(
    armature.faceplateOffsetX ?? 0,
    armature.faceplateOffsetY ?? 0
  );
  const neckCollarSep = Math.hypot(
    armature.neckCollarSeparation?.x ?? 0,
    armature.neckCollarSeparation?.y ?? 0
  );
  const shoulderSep = Math.hypot(
    armature.shoulderSwivelSeparation?.x ?? 0,
    armature.shoulderSwivelSeparation?.y ?? 0
  );

  const rmsAngle = totalWeight > 0 ? Math.sqrt(weightedAngleSq / totalWeight) : 0;
  const extraAngleRatio = clamp01(
    Math.max(rootRotDelta / 55, (swivelRDelta + swivelLDelta) / 220, faceplateOffset / 110)
  );
  const angularEnergy = clamp01(rmsAngle * 0.85 + peakAngleRatio * 0.55 + extraAngleRatio * 0.45);

  let maxComputedStrain = 0;
  if (computedJoints) {
    maxComputedStrain = Math.max(
      computedJoints.thumbR?.thumbLockStrainRatio ?? 0,
      computedJoints.thumbL?.thumbLockStrainRatio ?? 0,
      computedJoints.neck?.neckCollarPressureRatio ?? 0,
      computedJoints.swivelR?.shoulderSwivelPressureRatio ?? 0,
      computedJoints.swivelL?.shoulderSwivelPressureRatio ?? 0,
      computedJoints.pelvis?.loinStretchRatio ?? 0
    );
  }
  const separationStrain = clamp01(Math.max(neckCollarSep / 36, shoulderSep / 36));
  const strainEnergy = clamp01(Math.max(maxComputedStrain, separationStrain));

  const kineticEnergy = clamp01(releaseSpeedPxPerSec / 1600);
  const normalized = clamp01(
    Math.max(
      angularEnergy * 0.78 + strainEnergy * 0.34 + kineticEnergy * 0.22,
      peakAngleRatio * 0.72,
      strainEnergy * 0.92
    )
  );

  let centroid: Point2D = computedJoints?.lumbar
    ? { x: computedJoints.lumbar.x, y: computedJoints.lumbar.y }
    : { x: armature.rootX, y: armature.rootY };

  if (centroidWeightSum > 1e-3) {
    const bodyMid = computedJoints?.thorax ?? computedJoints?.lumbar;
    const rawCx = centroidSumX / centroidWeightSum;
    const rawCy = centroidSumY / centroidWeightSum;
    if (bodyMid) {
      // Blend toward torso/navel so the ball anchors around the dynamic center of energy
      centroid = {
        x: rawCx * 0.55 + bodyMid.x * 0.45,
        y: rawCy * 0.55 + bodyMid.y * 0.45,
      };
    } else {
      centroid = { x: rawCx, y: rawCy };
    }
  }

  return {
    normalized,
    angularEnergy,
    strainEnergy,
    kineticEnergy,
    isHighEnergy: normalized >= HIGH_ENERGY_POSE_THRESHOLD,
    centroid,
  };
}

/**
 * Computes weighted silhouette distance between two armatures (used for 12fps keyframe contrast
 * and apex detection across 60fps simulation buffers).
 */
export function computeArmaturePoseDistance(a: ArmatureState, b: ArmatureState): number {
  let sum = 0;
  for (const id of DISTANCE_JOINT_KEYS) {
    const jA = a.joints[id];
    const jB = b.joints[id];
    if (!jA || !jB) continue;
    const weight = ENERGY_JOINT_WEIGHTS[id] ?? 0.7;
    const spec = JOINT_SPEC_MAP[id];
    const lenFactor = spec ? Math.max(0.4, Math.min(1.8, spec.lengthPx / 100)) : 1;
    sum += Math.abs(shortestAngleDelta(jA.localAngle, jB.localAngle)) * weight * lenFactor;
  }
  sum += Math.abs(shortestAngleDelta(a.rootRotation, b.rootRotation)) * 1.4;
  sum += Math.abs(shortestAngleDelta(a.armSwivelR ?? 0, b.armSwivelR ?? 0)) * 0.65;
  sum += Math.abs(shortestAngleDelta(a.armSwivelL ?? 0, b.armSwivelL ?? 0)) * 0.65;
  sum += Math.hypot(a.rootX - b.rootX, a.rootY - b.rootY) * 0.5;
  sum +=
    Math.hypot(
      (a.faceplateOffsetX ?? 0) - (b.faceplateOffsetX ?? 0),
      (a.faceplateOffsetY ?? 0) - (b.faceplateOffsetY ?? 0)
    ) * 0.7;
  return sum;
}

/**
 * Scores a single 60fps candidate pose inside a 5-frame projection bucket.
 * Favors high silhouette energy, local extremum/turning-point apexes, and contrast
 * against the previously projected 12fps pose.
 */
export function scoreCandidatePoseStrength(
  windowFrames: readonly PoseFrame60[],
  index: number,
  lastProjected: ArmatureState | null
): number {
  const frame = windowFrames[index];
  if (!frame) return -Infinity;
  if (frame.isFinalFrame) {
    return 1000;
  }

  const prev = windowFrames[Math.max(0, index - 1)];
  const next = windowFrames[Math.min(windowFrames.length - 1, index + 1)];

  // 1. Intrinsic pose energy (big extensions, twists, strained poses)
  const energyComponent = frame.energy * 1.4;

  // 2. Local extremum / overshoot crest detection via discrete curvature & energy peak
  let apexComponent = 0;
  if (windowFrames.length >= 3 && index > 0 && index < windowFrames.length - 1) {
    const isEnergyPeak = frame.energy >= prev.energy && frame.energy >= next.energy;
    const dPrev = computeArmaturePoseDistance(frame.armature, prev.armature);
    const dNext = computeArmaturePoseDistance(frame.armature, next.armature);
    const span = computeArmaturePoseDistance(prev.armature, next.armature);
    // Triangle inequality excess measures directional reversal (overshoot turning point)
    const reversalRatio = clamp01((dPrev + dNext - span) / Math.max(12, dPrev + dNext));
    apexComponent = (isEnergyPeak ? 0.55 : 0) + reversalRatio * 0.85;
  } else if (windowFrames.length >= 2) {
    const neighbor = index === 0 ? next : prev;
    if (frame.energy > neighbor.energy) {
      apexComponent = 0.28;
    }
  }

  // 3. Contrast against previously projected pose on screen
  const contrastComponent = lastProjected
    ? clamp01(computeArmaturePoseDistance(frame.armature, lastProjected) / 140) * 0.55
    : 0.25;

  return energyComponent + apexComponent + contrastComponent;
}

/**
 * Projects a single strongest pose out of a 60fps window (typically 5 frames -> 12fps).
 * Explicitly evaluates all frames rather than naively taking every 5th frame.
 */
export function selectStrongestPoseFromWindow(
  windowFrames: readonly PoseFrame60[],
  lastProjected: ArmatureState | null
): ProjectedPoseSelection {
  if (windowFrames.length === 0) {
    throw new Error('Cannot select strongest pose from empty window.');
  }
  let bestOffset = 0;
  let bestScore = -Infinity;

  for (let i = 0; i < windowFrames.length; i++) {
    const score = scoreCandidatePoseStrength(windowFrames, i, lastProjected);
    if (score > bestScore) {
      bestScore = score;
      bestOffset = i;
    }
  }

  return {
    frame: windowFrames[bestOffset],
    sourceOffset: bestOffset,
    windowSize: windowFrames.length,
    strengthScore: bestScore,
  };
}

/**
 * Converts user cursor movement distance + elapsed time into 60fps simulation frame advance.
 */
export function computeCursorPaceSimFrames(
  cursorDeltaPx: number,
  dtMs: number,
  options?: { minMoveThresholdPx?: number }
): { simFrames: number; speedPxPerSec: number } {
  const safeDtSec = Math.max(0.004, dtMs / 1000);
  const speedPxPerSec = cursorDeltaPx / safeDtSec;
  const threshold = options?.minMoveThresholdPx ?? 0.4;
  if (cursorDeltaPx < threshold) {
    return { simFrames: 0, speedPxPerSec: 0 };
  }
  const paceFrames = Math.max(1, Math.min(5, cursorDeltaPx / CURSOR_PX_PER_SIM_FRAME));
  return { simFrames: paceFrames, speedPxPerSec };
}

/**
 * Computes duration (in 60fps frames and ms) for the burst-and-correct sequence.
 */
export function computeBurstSequenceDurationMs(energy: number): number {
  const e = clamp01(energy);
  const rawMs = ENERGY_BURST_MIN_MS + (ENERGY_BURST_MAX_MS - ENERGY_BURST_MIN_MS) * e;
  // Quantize to an exact 60fps / 12fps-aligned frame count (e.g. 30, 35, or 40 sim frames)
  const simFrames = Math.max(
    30,
    Math.round(rawMs / SIM_FRAME_MS / SIM_FRAMES_PER_PROJECTED) * SIM_FRAMES_PER_PROJECTED
  );
  return Math.round(simFrames * SIM_FRAME_MS);
}

function extrapolateOutwardFromRest(
  rest: ArmatureState,
  pose: ArmatureState,
  gain: number
): ArmatureState {
  if (gain <= 1e-4) return pose;
  const nextJoints = { ...pose.joints };
  for (const key of Object.keys(pose.joints) as JointId[]) {
    const jPose = pose.joints[key];
    const jRest = rest.joints[key] ?? jPose;
    const outDelta = shortestAngleDelta(jRest.localAngle, jPose.localAngle);
    nextJoints[key] = {
      ...jPose,
      localAngle: jPose.localAngle + outDelta * gain,
    };
  }
  return {
    ...pose,
    rootRotation:
      pose.rootRotation + shortestAngleDelta(rest.rootRotation, pose.rootRotation) * gain,
    armSwivelR:
      (pose.armSwivelR ?? 0) +
      shortestAngleDelta(rest.armSwivelR ?? 0, pose.armSwivelR ?? 0) * gain,
    armSwivelL:
      (pose.armSwivelL ?? 0) +
      shortestAngleDelta(rest.armSwivelL ?? 0, pose.armSwivelL ?? 0) * gain,
    joints: nextJoints,
  };
}

/**
 * During the burst-and-correct sequence, the rig fires an initial outward energy impulse
 * in frames 0..6 before snapping cleanly back into T-Pose with damped elastic settle.
 */
export function evaluateBurstCorrectionFrame(
  fromArmature: ArmatureState,
  toArmature: ArmatureState,
  progress: number,
  energy: number
): ArmatureState {
  const t = clamp01(progress);
  if (t >= 1) return toArmature;
  if (t <= 0) return fromArmature;

  // Brief outward burst coil/impulse during the initial burst flash (t < 0.14),
  // then crisp elastic snap-back correction over the remaining sequence.
  const recoilGain = 0.08 + clamp01(energy) * 0.14;
  if (t < 0.14) {
    const recoilPhase = Math.sin((t / 0.14) * Math.PI);
    return extrapolateOutwardFromRest(toArmature, fromArmature, recoilGain * recoilPhase);
  }

  const settleT = (t - 0.14) / 0.86;
  const elasticT = evaluateTransitionEasing(settleT, 'elastic');
  return interpolateArmatures(fromArmature, toArmature, elasticT, 'linear');
}

/**
 * Computes visual geometry for the expanding/correcting green energy ball burst.
 */
export function computeEnergyBurstVisualFrame(
  progress: number,
  energy: number,
  center: Point2D
): EnergyBurstVisualFrame {
  const t = clamp01(progress);
  const e = clamp01(energy);
  if (t <= 0 || t >= 1) {
    return {
      active: false,
      progress: t,
      center,
      coreRadiusPx: 0,
      coreOpacity: 0,
      outerRadiusPx: 0,
      outerOpacity: 0,
      shockwaveRadiusPx: 0,
      shockwaveOpacity: 0,
      particles: [],
    };
  }

  const maxBallRadius = 115 + e * 185;

  // Fast outward explosion (0 -> 0.34), sustained pulse while pose corrects (0.34 -> 0.56),
  // clean dissipation into figure center as pose locks back to T-Pose (0.56 -> 1.0)
  let radiusScale: number;
  let coreOpacity: number;
  let outerOpacity: number;

  if (t < 0.34) {
    const u = t / 0.34;
    radiusScale = 1 - Math.pow(1 - u, 3);
    coreOpacity = 0.96;
    outerOpacity = 0.88 * Math.min(1, u * 1.6);
  } else if (t < 0.58) {
    const u = (t - 0.34) / 0.24;
    radiusScale = 1 + Math.sin(u * Math.PI) * 0.12 - u * 0.15;
    coreOpacity = 0.96 - u * 0.26;
    outerOpacity = 0.88 - u * 0.22;
  } else {
    const u = (t - 0.58) / 0.42;
    const smoothU = u * u * (3 - 2 * u);
    radiusScale = Math.max(0.08, 0.85 * (1 - smoothU * 0.86));
    coreOpacity = 0.7 * (1 - smoothU);
    outerOpacity = 0.66 * (1 - smoothU);
  }

  const outerRadiusPx = maxBallRadius * radiusScale;
  const coreRadiusPx = outerRadiusPx * (0.46 + 0.18 * (1 - t));
  const shockU = clamp01(t / 0.78);
  const shockEase = 1 - Math.pow(1 - shockU, 2.4);
  const shockwaveRadiusPx = maxBallRadius * (0.35 + shockEase * 1.15);
  const shockwaveOpacity = Math.max(0, (1 - shockU) * (0.85 + e * 0.15));

  const particleCount = 12;
  const particles: EnergyBurstParticle[] = [];
  for (let i = 0; i < particleCount; i++) {
    const angleRad = (i / particleCount) * Math.PI * 2 + (i % 2 === 0 ? 0.12 : -0.09);
    const speedFactor = 0.82 + ((i * 37) % 10) * 0.04;
    const distPx = outerRadiusPx * (0.68 + shockEase * 0.58 * speedFactor);
    const particleOpacity = Math.max(0, (1 - t) * (i % 2 === 0 ? 0.92 : 0.72));
    particles.push({
      angleRad,
      distPx,
      radiusPx: (4.2 + e * 4.5) * (1 - t * 0.65),
      opacity: particleOpacity,
    });
  }

  return {
    active: true,
    progress: t,
    center,
    coreRadiusPx,
    coreOpacity,
    outerRadiusPx,
    outerOpacity,
    shockwaveRadiusPx,
    shockwaveOpacity,
    particles,
  };
}
