import React, { useMemo, useState } from 'react';
import {
  COLLAR_LINK_SCALE,
  REPO_FACE_PURPLE,
  REPO_GREEN_GLOW_LIGHT,
  REPO_GREEN_JOINT_LIGHT,
  REPO_SVG_PURPLE,
  REPO_STRAIN_CRIMSON,
  TORSO_HANDLE_CENTER_SVG,
} from '../data/digitalRig';
import { ArmatureState, ComputedJoint, JointId, Point2D } from '../types/rig';
import {
  applyAffine,
  computeSvgBoneMatrix,
  getShoulderSwivelMaxSeparationPx,
  HIP_BRIDGE_LINK_STAGE_PX,
  solveToggleHinge2Link,
} from '../utils/kinematics';
import {
  FACEPLATE_SPOTLIGHT_REACH_MULTIPLIER,
  computeFaceplateGreenCharge,
  computeFaceplateSpotlightMetrics,
  smoothstep01,
} from '../utils/introFraming';
import { HIGH_ENERGY_POSE_THRESHOLD } from '../utils/frameProjection';
import { PUPPYT_TO_EVOLVED_SCALE } from '../utils/proportions';

interface DigitalMannequinProps {
  armature: ArmatureState;
  computedJoints: Record<JointId, ComputedJoint>;
  selectedJointId: JointId;
  zoom: number;
  darkMode: boolean;
  isPanning: boolean;
  isMotionActive?: boolean;
  suppressHeavyFilter?: boolean;
  poseEnergy?: number;
  poseEnergyCentroid?: Point2D;
  isCursorStopped?: boolean;
  isFaceplateActive?: boolean;
  faceplateGazeTarget?: Point2D | null;
  faceplateLightProgress?: number;
  faceplateAbsorbProgress?: number;
  faceplateShootProgress?: number;
  onPointerDownJoint: (e: React.PointerEvent<SVGGElement>, jointId: JointId) => void;
  onPointerDownBone: (e: React.PointerEvent<SVGElement>, jointId: JointId) => void;
  onPointerDownHipToggle?: (e: React.PointerEvent<SVGElement>) => void;
  onPointerDownArmSwivel?: (e: React.PointerEvent<SVGGElement>, side: 'R' | 'L') => void;
  onPointerDownNeckCollarMagnet: (e: React.PointerEvent<SVGGElement>) => void;
  onResetNeckCollarMagnet: () => void;
  onPointerDownShoulderSwivelMagnet?: (e: React.PointerEvent<SVGGElement>) => void;
  onResetShoulderSwivelMagnet?: () => void;
  onPointerDownTorso: (e: React.PointerEvent<SVGGElement>, center: Point2D) => void;
  onHoverJoint?: (id: JointId | null) => void;
}

const DARK_MODE_BONE_GREEN = '#34D399';
const DARK_MODE_FLESH_GREEN = '#6EE7B7';
const DARK_MODE_HIGHLIGHT_PURPLE = '#D8B4FE';
const DARK_MODE_COOL_CRIMSON = '#F43F5E';

function blendHexColors(fromHex: string, toHex: string, ratio: number): string {
  const t = Math.max(0, Math.min(1, ratio));
  if (t <= 0) return fromHex;
  if (t >= 1) return toHex;
  const parse = (hex: string) => {
    const clean = hex.replace('#', '');
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16),
    ];
  };
  const [r1, g1, b1] = parse(fromHex);
  const [r2, g2, b2] = parse(toHex);
  const r = Math.round(r1 + (r2 - r1) * t);
  const g = Math.round(g1 + (g2 - g1) * t);
  const b = Math.round(b1 + (b2 - b1) * t);
  return `rgb(${r}, ${g}, ${b})`;
}

function toMatrixAttr(m: readonly [number, number, number, number, number, number]): string {
  return `matrix(${m[0].toFixed(5)} ${m[1].toFixed(5)} ${m[2].toFixed(5)} ${m[3].toFixed(5)} ${m[4].toFixed(2)} ${m[5].toFixed(2)})`;
}

function makeBridgePoints(
  ax: number,
  ay: number,
  bx: number,
  by: number,
  halfWidth: number
): string {
  const dx = bx - ax;
  const dy = by - ay;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) {
    return `${ax - halfWidth},${ay - halfWidth} ${ax + halfWidth},${ay - halfWidth} ${ax + halfWidth},${ay + halfWidth} ${ax - halfWidth},${ay + halfWidth}`;
  }
  const nx = (-dy / len) * halfWidth;
  const ny = (dx / len) * halfWidth;
  return `${(ax + nx).toFixed(2)},${(ay + ny).toFixed(2)} ${(ax - nx).toFixed(2)},${(ay - ny).toFixed(2)} ${(bx - nx).toFixed(2)},${(by - ny).toFixed(2)} ${(bx + nx).toFixed(2)},${(by + ny).toFixed(2)}`;
}

export const DigitalMannequin: React.FC<DigitalMannequinProps> = React.memo(({
  armature,
  computedJoints,
  selectedJointId,
  zoom,
  darkMode,
  isPanning,
  isMotionActive = false,
  suppressHeavyFilter = false,
  poseEnergy = 0,
  poseEnergyCentroid,
  isCursorStopped = false,
  isFaceplateActive = false,
  faceplateGazeTarget = null,
  faceplateLightProgress = 0,
  faceplateAbsorbProgress = 0,
  faceplateShootProgress = 0,
  onPointerDownJoint,
  onPointerDownBone,
  onPointerDownHipToggle,
  onPointerDownArmSwivel,
  onPointerDownNeckCollarMagnet,
  onResetNeckCollarMagnet,
  onPointerDownShoulderSwivelMagnet,
  onResetShoulderSwivelMagnet,
  onPointerDownTorso,
  onHoverJoint,
}) => {
  const highEnergyCharge =
    poseEnergy >= HIGH_ENERGY_POSE_THRESHOLD
      ? Math.min(1, (poseEnergy - HIGH_ENERGY_POSE_THRESHOLD) / (1 - HIGH_ENERGY_POSE_THRESHOLD) * 0.7 + 0.3)
      : 0;
  const [hoveredJointId, setHoveredJointId] = useState<JointId | null>(null);
  const selectedJoint = computedJoints[selectedJointId];
  const faceplateScale = Math.max(0.5, armature.joints.lip?.scaleWidth ?? 1);
  const faceplateRadiusPx = 30 * 0.85 * faceplateScale;
  const spotlightMetrics = computeFaceplateSpotlightMetrics(
    faceplateRadiusPx,
    isCursorStopped
  );
  const absorbEased = smoothstep01(faceplateAbsorbProgress);
  const shootEased = smoothstep01(faceplateShootProgress);
  const faceplateCharge = computeFaceplateGreenCharge(
    faceplateAbsorbProgress,
    faceplateShootProgress,
    darkMode
  );
  const blendMode = darkMode ? 'normal' : 'multiply';
  const inkOpacity = 0.94;
  const edgeThreshold = 38;
  const paperGrain = 0.35;
  const bleedDispScale = Number((1.0 + paperGrain * 3.4).toFixed(2));
  const haloStdDev = Number((Math.max(0.4, 2.4 - (edgeThreshold / 100) * 1.8)).toFixed(2));
  const coreStdDev = Number((Math.max(0.15, 0.75 - (edgeThreshold / 100) * 0.55)).toFixed(2));
  const alphaSlope = Number((1.0 + (edgeThreshold / 100) * 0.65).toFixed(2));
  const bodyFill = darkMode ? DARK_MODE_BONE_GREEN : 'url(#bitruvius-ink-body-grad)';
  const faceFill = darkMode ? '#D8B4FE' : 'url(#bitruvius-face-grad)';
  const greenJoint = darkMode ? DARK_MODE_BONE_GREEN : REPO_GREEN_JOINT_LIGHT;
  const greenGlow = darkMode ? DARK_MODE_HIGHLIGHT_PURPLE : REPO_GREEN_GLOW_LIGHT;
  const hoverAccent = greenGlow;
  const activeAccent = greenGlow;
  const darkGreenFill = darkMode ? '#064E3B' : '#143828';
  const strainRed = darkMode ? DARK_MODE_COOL_CRIMSON : REPO_STRAIN_CRIMSON;
  const thumbStrainR = computedJoints.thumbR.thumbLockStrainRatio ?? 0;
  const thumbStrainL = computedJoints.thumbL.thumbLockStrainRatio ?? 0;
  const thumbBaseHex = darkMode ? DARK_MODE_BONE_GREEN : '#4A2259';
  const thumbFillR =
    thumbStrainR > 0
      ? blendHexColors(thumbBaseHex, strainRed, Math.min(1, thumbStrainR * 0.92))
      : thumbBaseHex;
  const thumbFillL =
    thumbStrainL > 0
      ? blendHexColors(thumbBaseHex, strainRed, Math.min(1, thumbStrainL * 0.92))
      : thumbBaseHex;
  const handStrainFillR =
    thumbStrainR > 0.08
      ? blendHexColors(darkMode ? DARK_MODE_BONE_GREEN : '#3E1C4C', strainRed, Math.min(0.8, thumbStrainR * 0.72))
      : bodyFill;
  const handStrainFillL =
    thumbStrainL > 0.08
      ? blendHexColors(darkMode ? DARK_MODE_BONE_GREEN : '#3E1C4C', strainRed, Math.min(0.8, thumbStrainL * 0.72))
      : bodyFill;
  const getSwivelFill = (id: JointId) => (hoveredJointId === id ? faceFill : darkGreenFill);
  const getSpineFill = () => (hoveredJointId === 'lumbar' || hoveredJointId === 'thorax' ? faceFill : darkGreenFill);
  const getHipFill = (id: JointId) => (hoveredJointId === id ? faceFill : darkGreenFill);

  const svgMatrices = useMemo(() => {
    const m = (id: JointId, mirrorX = false) =>
      computeSvgBoneMatrix(computedJoints[id].boneMatrix, mirrorX);

    return {
      pelvis: m('pelvis'),
      lumbar: m('lumbar'),
      thorax: m('thorax'),
      neck: m('neck'),
      head: m('head'),
      lip: m('lip'),
      swivelR: m('swivelR', true),
      swivelL: m('swivelL', false),
      braceR: m('braceR', true),
      clavOuterR: m('clavOuterR', true),
      braceL: m('braceL', false),
      clavOuterL: m('clavOuterL', false),
      humerusR: m('humerusR', true),
      humerusL: m('humerusL', false),
      forearmR: m('forearmR', true),
      forearmL: m('forearmL', false),
      handR: m('handR', true),
      fingerR: m('fingerR', true),
      thumbR: m('thumbR', true),
      handL: m('handL', false),
      fingerL: m('fingerL', false),
      thumbL: m('thumbL', false),
      hipR: m('hipR', false),
      hipL: m('hipL', true),
      femurR: m('femurR', false),
      femurL: m('femurL', true),
      shinR: m('shinR', false),
      shinL: m('shinL', true),
      footR: m('footR', false),
      footL: m('footL', true),
    };
  }, [computedJoints]);
  const torsoCenter = useMemo(
    () =>
      applyAffine(
        svgMatrices.lumbar,
        TORSO_HANDLE_CENTER_SVG[0],
        TORSO_HANDLE_CENTER_SVG[1]
      ),
    [svgMatrices.lumbar]
  );

  const hipToggle = useMemo(
    () =>
      solveToggleHinge2Link(
        computedJoints.femurR,
        computedJoints.femurL,
        HIP_BRIDGE_LINK_STAGE_PX * (armature.joints.pelvis?.scaleWidth ?? 1),
        armature.hipToggleSign ?? 1,
        computedJoints.pelvis
      ),
    [
      armature.hipToggleSign,
      armature.joints.pelvis?.scaleWidth,
      computedJoints.femurL,
      computedJoints.femurR,
      computedJoints.pelvis,
    ]
  );

  // 25 interactive green joints centered squarely over each joint radius, swivels & body centers
  const jointHandles = useMemo(() => {
    const pelvisCenter = applyAffine(svgMatrices.pelvis, 824, 996);
    const spineSwivelCenter = applyAffine(svgMatrices.lumbar, 824, 860);
    const shoulderSwivelRCenter = applyAffine(svgMatrices.swivelR, 873.5, 821.5);
    const shoulderSwivelLCenter = applyAffine(svgMatrices.swivelL, 873.5, 821.5);
    const clavMidRCenter = applyAffine(svgMatrices.clavOuterR, 873.5, 685.5);
    const clavMidLCenter = applyAffine(svgMatrices.clavOuterL, 873.5, 685.5);
    const hipSwivelRCenter = applyAffine(svgMatrices.hipR, 808.5, 1015.9);
    const hipSwivelLCenter = applyAffine(svgMatrices.hipL, 808.5, 1015.9);

    const list: Array<{ id: JointId; x: number; y: number; radiusName: string }> = [
      { id: 'lip', x: computedJoints.lip.x, y: computedJoints.lip.y, radiusName: 'face' },
      { id: 'neck', x: computedJoints.neck.x, y: computedJoints.neck.y, radiusName: 'neck-collar' },
      { id: 'thorax', x: computedJoints.thorax.x, y: computedJoints.thorax.y, radiusName: 'clavicle' },
      { id: 'lumbar', x: spineSwivelCenter.x, y: spineSwivelCenter.y, radiusName: 'spine-swivel' },
      { id: 'swivelR', x: shoulderSwivelRCenter.x, y: shoulderSwivelRCenter.y, radiusName: 'shoulder-swivel-r' },
      { id: 'swivelL', x: shoulderSwivelLCenter.x, y: shoulderSwivelLCenter.y, radiusName: 'shoulder-swivel-l' },
      { id: 'clavOuterR', x: clavMidRCenter.x, y: clavMidRCenter.y, radiusName: 'clavicle-mid-r' },
      { id: 'clavOuterL', x: clavMidLCenter.x, y: clavMidLCenter.y, radiusName: 'clavicle-mid-l' },
      { id: 'pelvis', x: pelvisCenter.x, y: pelvisCenter.y, radiusName: 'waist' },
      { id: 'hipR', x: hipSwivelRCenter.x, y: hipSwivelRCenter.y, radiusName: 'hip-swivel-r' },
      { id: 'hipL', x: hipSwivelLCenter.x, y: hipSwivelLCenter.y, radiusName: 'hip-swivel-l' },
      { id: 'humerusR', x: computedJoints.humerusR.x, y: computedJoints.humerusR.y, radiusName: 'shoulder-r' },
      { id: 'forearmR', x: computedJoints.forearmR.x, y: computedJoints.forearmR.y, radiusName: 'elbow-r' },
      { id: 'handR', x: computedJoints.handR.x, y: computedJoints.handR.y, radiusName: 'wrist-r' },
      { id: 'thumbTipR', x: computedJoints.thumbTipR.x, y: computedJoints.thumbTipR.y, radiusName: 'thumb-tip-r' },
      { id: 'fingerTipR', x: computedJoints.fingerTipR.x, y: computedJoints.fingerTipR.y, radiusName: 'finger-tip-r' },
      { id: 'humerusL', x: computedJoints.humerusL.x, y: computedJoints.humerusL.y, radiusName: 'shoulder-l' },
      { id: 'forearmL', x: computedJoints.forearmL.x, y: computedJoints.forearmL.y, radiusName: 'elbow-l' },
      { id: 'handL', x: computedJoints.handL.x, y: computedJoints.handL.y, radiusName: 'wrist-l' },
      { id: 'thumbTipL', x: computedJoints.thumbTipL.x, y: computedJoints.thumbTipL.y, radiusName: 'thumb-tip-l' },
      { id: 'fingerTipL', x: computedJoints.fingerTipL.x, y: computedJoints.fingerTipL.y, radiusName: 'finger-tip-l' },
      { id: 'femurR', x: computedJoints.femurR.x, y: computedJoints.femurR.y, radiusName: 'hip-r' },
      { id: 'shinR', x: computedJoints.shinR.x, y: computedJoints.shinR.y, radiusName: 'knee-r' },
      { id: 'footR', x: computedJoints.footR.x, y: computedJoints.footR.y, radiusName: 'ankle-r' },
      { id: 'toeR', x: computedJoints.toeR.x, y: computedJoints.toeR.y, radiusName: 'toe-r' },
      { id: 'femurL', x: computedJoints.femurL.x, y: computedJoints.femurL.y, radiusName: 'hip-l' },
      { id: 'shinL', x: computedJoints.shinL.x, y: computedJoints.shinL.y, radiusName: 'knee-l' },
      { id: 'footL', x: computedJoints.footL.x, y: computedJoints.footL.y, radiusName: 'ankle-l' },
      { id: 'toeL', x: computedJoints.toeL.x, y: computedJoints.toeL.y, radiusName: 'toe-l' },
      { id: 'head', x: computedJoints.head.x, y: computedJoints.head.y, radiusName: 'crown' },
    ];
    return list;
  }, [
    computedJoints,
    svgMatrices.clavOuterL,
    svgMatrices.clavOuterR,
    svgMatrices.hipL,
    svgMatrices.hipR,
    svgMatrices.lumbar,
    svgMatrices.pelvis,
    svgMatrices.swivelL,
    svgMatrices.swivelR,
  ]);

  const armSwivelHandles = useMemo(() => {
    const midR = applyAffine(svgMatrices.humerusR, 1018, 688);
    const midL = applyAffine(svgMatrices.humerusL, 1018, 688);
    return [
      {
        side: 'R' as const,
        x: midR.x,
        y: midR.y,
        deg: armature.armSwivelR ?? 0,
        reverseFactor: computedJoints.humerusR.armReverseFactor ?? 1,
      },
      {
        side: 'L' as const,
        x: midL.x,
        y: midL.y,
        deg: armature.armSwivelL ?? 0,
        reverseFactor: computedJoints.humerusL.armReverseFactor ?? 1,
      },
    ];
  }, [
    armature.armSwivelL,
    armature.armSwivelR,
    computedJoints.humerusL.armReverseFactor,
    computedJoints.humerusR.armReverseFactor,
    svgMatrices.humerusL,
    svgMatrices.humerusR,
  ]);

  const segStroke = (jointId: JointId) => {
    if (selectedJointId === jointId) return activeAccent;
    if (hoveredJointId === jointId) return hoverAccent;
    return 'none';
  };

  const segStrokeWidth = (jointId: JointId) => {
    if (selectedJointId === jointId) return 1.8;
    if (hoveredJointId === jointId) return 1.5;
    return 0;
  };

  const segStrokeOpacity = (jointId: JointId) => {
    if (selectedJointId === jointId) return darkMode ? 0.62 : 0.56;
    if (hoveredJointId === jointId) return darkMode ? 0.45 : 0.4;
    return 0;
  };

  const bindSegment = (jointId: JointId) => ({
    'data-joint-id': jointId,
    strokeOpacity: segStrokeOpacity(jointId),
    style: { cursor: isPanning ? 'grabbing' : 'pointer' } as React.CSSProperties,
    onPointerEnter: () => setHoveredJointId(jointId),
    onPointerLeave: () => setHoveredJointId(null),
    onPointerDown: (e: React.PointerEvent<SVGElement>) => onPointerDownBone(e, jointId),
  });

  return (
    <g
      data-digital-bones="true"
      data-model-style="svg-pose-full"
      data-model-color={bodyFill}
      data-selection-glow={greenGlow}
      data-prometheus-wings="removed"
      style={
        darkMode && !isMotionActive
          ? {
              filter: 'drop-shadow(0 0 1.4px rgba(216, 206, 224, 0.5))',
            }
          : undefined
      }
    >
      <defs>
        {/* Natural iron-gall plum & mulberry ink gradients */}
        <linearGradient id="bitruvius-ink-body-grad" x1="15%" y1="0%" x2="85%" y2="100%">
          <stop offset="0%" stopColor={darkMode ? '#4A1B5E' : '#3C0E4E'} stopOpacity={darkMode ? 0.94 : 0.87} />
          <stop offset="52%" stopColor={darkMode ? '#39124A' : '#2E083E'} stopOpacity={darkMode ? 0.96 : 0.90} />
          <stop offset="100%" stopColor={darkMode ? '#2B0B38' : '#22042E'} stopOpacity={darkMode ? 0.95 : 0.89} />
        </linearGradient>

        <radialGradient id="bitruvius-face-grad" cx="42%" cy="38%" r="65%">
          <stop offset="0%" stopColor={darkMode ? '#D8B4FE' : '#C084FC'} stopOpacity={darkMode ? 0.95 : 0.90} />
          <stop offset="65%" stopColor={darkMode ? '#C084FC' : '#A855F7'} stopOpacity={darkMode ? 0.96 : 0.92} />
          <stop offset="100%" stopColor={darkMode ? '#A855F7' : '#9333EA'} stopOpacity={darkMode ? 0.98 : 0.94} />
        </radialGradient>

        {/* Subtle Leonardo pen cross-hatching texture */}
        <pattern
          id="bitruvius-hatch-pattern"
          width="8"
          height="8"
          patternTransform="rotate(32)"
          patternUnits="userSpaceOnUse"
        >
          <line
            x1="0"
            y1="0"
            x2="0"
            y2="8"
            stroke={darkMode ? DARK_MODE_HIGHLIGHT_PURPLE : '#180222'}
            strokeWidth="0.65"
            strokeOpacity={darkMode ? 0.09 : 0.14}
          />
        </pattern>

        <filter
          id="bitruvius-ink-bleed"
          x="-6%"
          y="-6%"
          width="112%"
          height="112%"
          colorInterpolationFilters="sRGB"
        >
          {/* Organic capillary edge feathering & plate grain driven by CompositeFilter */}
          <feTurbulence
            type="fractalNoise"
            baseFrequency={0.05 + paperGrain * 0.04}
            numOctaves="1"
            seed="7"
            result="paperNoise"
          />
          <feDisplacementMap
            in="SourceGraphic"
            in2="paperNoise"
            scale={bleedDispScale}
            xChannelSelector="R"
            yChannelSelector="G"
            result="bleedDisplaced"
          />
          <feGaussianBlur
            in="bleedDisplaced"
            stdDeviation={haloStdDev}
            result="bleedHalo"
          />
          <feComponentTransfer in="bleedHalo" result="bleedSoft">
            <feFuncA type="linear" slope={darkMode ? 0.38 : Math.max(0.12, 0.32 - edgeThreshold * 0.002)} />
          </feComponentTransfer>
          <feGaussianBlur
            in="bleedDisplaced"
            stdDeviation={coreStdDev}
            result="featheredCore"
          />
          <feComponentTransfer in="featheredCore" result="thresholdCore">
            <feFuncA type="linear" slope={alphaSlope} intercept={-(edgeThreshold * 0.0018)} />
          </feComponentTransfer>
          <feMerge>
            <feMergeNode in="bleedSoft" />
            <feMergeNode in="thresholdCore" />
          </feMerge>
        </filter>

        {/* Division-style translucent shadow-in-light spotlight feathered at the same halo rate */}
        <filter
          id="bitruvius-division-spotlight-filter"
          x="-40%"
          y="-40%"
          width="180%"
          height="180%"
          colorInterpolationFilters="sRGB"
        >
          <feGaussianBlur in="SourceGraphic" stdDeviation={haloStdDev} result="spotlightFeather" />
          <feComponentTransfer in="spotlightFeather" result="spotlightShadowDivision">
            <feFuncA type="linear" slope={darkMode ? 0.54 : 0.72} />
          </feComponentTransfer>
        </filter>

        <radialGradient id="bitruvius-faceplate-spotlight-grad" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor={darkMode ? '#1A0B24' : '#16001E'} stopOpacity={0} />
          <stop offset="32%" stopColor={darkMode ? '#221030' : '#16001E'} stopOpacity={darkMode ? 0.06 : 0.08} />
          <stop offset="48%" stopColor={darkMode ? '#2B153D' : '#1A0624'} stopOpacity={darkMode ? 0.24 : 0.28} />
          <stop offset="60%" stopColor={darkMode ? '#241133' : '#16001E'} stopOpacity={darkMode ? 0.2 : 0.22} />
          <stop offset="80%" stopColor={darkMode ? '#1E0D2B' : '#16001E'} stopOpacity={darkMode ? 0.08 : 0.09} />
          <stop offset="93%" stopColor={darkMode ? '#1A0B24' : '#16001E'} stopOpacity={darkMode ? 0.02 : 0.025} />
          <stop offset="100%" stopColor={darkMode ? '#1A0B24' : '#16001E'} stopOpacity={0} />
        </radialGradient>
        <radialGradient id="bitruvius-faceplate-emission-grad" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#ECFDF5" stopOpacity="0.86" />
          <stop offset="20%" stopColor="#A7F3D0" stopOpacity="0.74" />
          <stop offset="44%" stopColor="#4ADE80" stopOpacity="0.48" />
          <stop offset="72%" stopColor="#16A34A" stopOpacity="0.18" />
          <stop offset="100%" stopColor="#047857" stopOpacity="0" />
        </radialGradient>
        <radialGradient id="bitruvius-faceplate-charge-grad" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#ECFDF5" stopOpacity="0.96" />
          <stop offset="45%" stopColor="#86EFAC" stopOpacity="0.82" />
          <stop offset="82%" stopColor="#22C55E" stopOpacity="0.52" />
          <stop offset="100%" stopColor="#16A34A" stopOpacity="0.16" />
        </radialGradient>
        <radialGradient id="bitruvius-pose-energy-aura-grad" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#D1FAE5" stopOpacity="0.46" />
          <stop offset="38%" stopColor="#4ADE80" stopOpacity="0.34" />
          <stop offset="72%" stopColor="#10B981" stopOpacity="0.14" />
          <stop offset="100%" stopColor="#059669" stopOpacity="0" />
        </radialGradient>
      </defs>

      {/* Translucent division filter spotlight originating around the faceplate edge; absorbs into faceplate radius when engaged */}
      <g
        data-faceplate-spotlight="true"
        data-spotlight-state={
          shootEased > 0.02
            ? 'emitting'
            : absorbEased > 0.02 || isFaceplateActive
            ? 'absorbing'
            : isCursorStopped
            ? 'max'
            : 'moving'
        }
        data-spotlight-scale={(spotlightMetrics.scale * (1 - 0.82 * absorbEased)).toFixed(2)}
        transform={`translate(${computedJoints.lip.x.toFixed(2)}, ${computedJoints.lip.y.toFixed(2)})`}
        pointerEvents="none"
        style={{
          mixBlendMode: darkMode ? 'soft-light' : 'multiply',
          opacity: Math.max(0.04, 1 - 0.96 * absorbEased),
        }}
      >
        <g
          filter={
            isMotionActive || suppressHeavyFilter
              ? undefined
              : 'url(#bitruvius-division-spotlight-filter)'
          }
          style={{
            transform: `scale(${spotlightMetrics.scale * (1 - 0.82 * absorbEased)})`,
            transformOrigin: '0px 0px',
            transition:
              absorbEased > 0.01 ? undefined : 'transform 420ms cubic-bezier(0.22, 1, 0.36, 1)',
          }}
        >
          <circle
            r={spotlightMetrics.baseRadiusPx}
            fill="url(#bitruvius-faceplate-spotlight-grad)"
          />
        </g>
      </g>
      {/* Selected joint parent reference axis ray */}
      {selectedJoint && selectedJoint.parentX !== null && selectedJoint.parentY !== null && (
        <line
          x1={selectedJoint.parentX}
          y1={selectedJoint.parentY}
          x2={
            selectedJoint.parentX +
            Math.cos(((selectedJoint.worldAngle - selectedJoint.localAngle) * Math.PI) / 180) * 68
          }
          y2={
            selectedJoint.parentY +
            Math.sin(((selectedJoint.worldAngle - selectedJoint.localAngle) * Math.PI) / 180) * 68
          }
          stroke={greenGlow}
          strokeOpacity={0.48}
          strokeWidth={1.1}
          strokeDasharray="4 3"
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
        />
      )}

      {/* High-energy green pose aura around kinetic center while held */}
      {highEnergyCharge > 0.01 && !isFaceplateActive && poseEnergyCentroid && (
        <g
          data-pose-energy-aura="true"
          data-pose-energy-charge={highEnergyCharge.toFixed(2)}
          transform={`translate(${poseEnergyCentroid.x.toFixed(2)}, ${poseEnergyCentroid.y.toFixed(2)})`}
          pointerEvents="none"
          style={{ mixBlendMode: darkMode ? 'screen' : 'multiply' }}
        >
          <circle
            r={64 + highEnergyCharge * 84}
            fill="url(#bitruvius-pose-energy-aura-grad)"
            opacity={0.38 + highEnergyCharge * 0.44}
          />
          <circle
            r={28 + highEnergyCharge * 38}
            fill="none"
            stroke="#34D399"
            strokeOpacity={0.28 + highEnergyCharge * 0.52}
            strokeWidth={1.6}
            strokeDasharray="6 4"
            vectorEffect="non-scaling-stroke"
          />
        </g>
      )}

      {/* Body silhouette with natural ink-on-paper multiply wash & subtle capillary edge feathering (live filter bypassed during active transitions/drags/intro) */}
      <g
        data-ink-bleed-body="true"
        filter={isMotionActive || suppressHeavyFilter ? undefined : 'url(#bitruvius-ink-bleed)'}
        opacity={inkOpacity}
        style={{ mixBlendMode: blendMode }}
      >
      {/* Pelvis / Waist Core matching body_pose_full_b3b6bf24.svg silhouette */}
      <g
        transform={toMatrixAttr(svgMatrices.pelvis)}
        fill={bodyFill}
        stroke={segStroke('pelvis')}
        strokeWidth={segStrokeWidth('pelvis')}
        {...bindSegment('pelvis')}
      >
        <path
          data-shape-id="waist"
          d="M824,953 C808,958 790,968 770,985 C745,1008 735,1032 735,1058 C736,1090 752,1118 780,1132 C800,1140 812,1140 825,1140 C842,1140 862,1138 880,1126 C905,1110 918,1085 918,1058 C918,1030 905,1005 880,980 C862,964 842,956 824,953 Z"
          vectorEffect="non-scaling-stroke"
        />
      </g>

      {/* Right Leg (Anatomical R -> screen left) */}
      <g>
        <g
          transform={toMatrixAttr(svgMatrices.femurR)}
          fill={bodyFill}
          stroke={segStroke('femurR')}
          strokeWidth={segStrokeWidth('femurR')}
          {...bindSegment('femurR')}
        >
          {/* Shifted upper thigh ball from body_pose_full_b3b6bf24.svg, joint pivot at (787, 1100) */}
          <circle cx="780" cy="1100" r="38" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="femur-r"
            points="814.4,1116.2 671.8,1357.1 650.2,1346.9 745.6,1083.8"
            vectorEffect="non-scaling-stroke"
          />
          <circle cx="661" cy="1352" r="12" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.shinR)}
          fill={bodyFill}
          stroke={segStroke('shinR')}
          strokeWidth={segStrokeWidth('shinR')}
          {...bindSegment('shinR')}
        >
          {/* Knee circle radius centered squarely on shinR pivot (661, 1352) */}
          <circle cx="661" cy="1352" r="24" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="shin-r"
            points="683.4,1360.5 557.4,1651.2 540.6,1644.8 638.6,1343.5"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.footR)}
          fill={bodyFill}
          stroke={segStroke('footR')}
          strokeWidth={segStrokeWidth('footR')}
          {...bindSegment('footR')}
        >
          {/* Ankle ball radius centered squarely on footR pivot (548, 1650) */}
          <circle cx="548" cy="1650" r="22" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="foot-r"
            points="367.9,1629.9 545.0,1671.8 551.0,1628.2 370.1,1614.1"
            vectorEffect="non-scaling-stroke"
          />
          <circle cx="369" cy="1622" r="8" vectorEffect="non-scaling-stroke" />
        </g>
      </g>

      {/* Left Leg (Anatomical L -> screen right, mirrored around x = 824) */}
      <g>
        <g
          transform={toMatrixAttr(svgMatrices.femurL)}
          fill={bodyFill}
          stroke={segStroke('femurL')}
          strokeWidth={segStrokeWidth('femurL')}
          {...bindSegment('femurL')}
        >
          <circle cx="780" cy="1100" r="38" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="femur-l"
            points="814.4,1116.2 671.8,1357.1 650.2,1346.9 745.6,1083.8"
            vectorEffect="non-scaling-stroke"
          />
          <circle cx="661" cy="1352" r="12" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.shinL)}
          fill={bodyFill}
          stroke={segStroke('shinL')}
          strokeWidth={segStrokeWidth('shinL')}
          {...bindSegment('shinL')}
        >
          <circle cx="661" cy="1352" r="24" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="shin-l"
            points="683.4,1360.5 557.4,1651.2 540.6,1644.8 638.6,1343.5"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.footL)}
          fill={bodyFill}
          stroke={segStroke('footL')}
          strokeWidth={segStrokeWidth('footL')}
          {...bindSegment('footL')}
        >
          <circle cx="548" cy="1650" r="22" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="foot-l"
            points="367.9,1629.9 545.0,1671.8 551.0,1628.2 370.1,1614.1"
            vectorEffect="non-scaling-stroke"
          />
          <circle cx="369" cy="1622" r="8" vectorEffect="non-scaling-stroke" />
        </g>
      </g>

      {/* Active Hip-Thigh Extension Silhouettes (bodyFill upper-thigh flare + faceFill inner swivel) */}
      <g
        transform={toMatrixAttr(svgMatrices.hipR)}
        fill={bodyFill}
        stroke={segStroke('hipR')}
        strokeWidth={segStrokeWidth('hipR')}
        {...bindSegment('hipR')}
      >
        <path
          data-shape-id="hip-thigh-flare-r"
          d="M824,953 C803,959 778,982 762,1014 C746,1045 741,1078 743,1102 C746,1124 762,1138 782,1138 C802,1138 818,1120 822,1096 C825,1056 826,994 824,953 Z"
          vectorEffect="non-scaling-stroke"
        />
      </g>
      <g
        transform={toMatrixAttr(svgMatrices.hipL)}
        fill={bodyFill}
        stroke={segStroke('hipL')}
        strokeWidth={segStrokeWidth('hipL')}
        {...bindSegment('hipL')}
      >
        <path
          data-shape-id="hip-thigh-flare-l"
          d="M824,953 C803,959 778,982 762,1014 C746,1045 741,1078 743,1102 C746,1124 762,1138 782,1138 C802,1138 818,1120 822,1096 C825,1056 826,994 824,953 Z"
          vectorEffect="non-scaling-stroke"
        />
      </g>
      {/* Two-Bone Rigid Toggle-Hinge Hip Bridge (Left Anchor -> Center Knee P_mid -> Right Anchor) */}
      <g
        fill={faceFill}
        stroke={segStroke('pelvis')}
        strokeWidth={segStrokeWidth('pelvis')}
        data-hip-toggle-state={hipToggle.state}
        style={{ cursor: isPanning ? 'grabbing' : 'ns-resize' }}
        onPointerDown={(e) => {
          if (onPointerDownHipToggle) {
            onPointerDownHipToggle(e);
          } else {
            onPointerDownBone(e, 'pelvis');
          }
        }}
      >
        <polygon
          data-shape-id="hip-bridge-left"
          points={makeBridgePoints(
            hipToggle.pLeft.x,
            hipToggle.pLeft.y,
            hipToggle.pMid.x,
            hipToggle.pMid.y,
            5.0
          )}
          vectorEffect="non-scaling-stroke"
        />
        <polygon
          data-shape-id="hip-bridge-right"
          points={makeBridgePoints(
            hipToggle.pMid.x,
            hipToggle.pMid.y,
            hipToggle.pRight.x,
            hipToggle.pRight.y,
            5.0
          )}
          vectorEffect="non-scaling-stroke"
        />
        <circle
          data-shape-id="hip-toggle-left-pin"
          cx={hipToggle.pLeft.x}
          cy={hipToggle.pLeft.y}
          r={6.5}
          vectorEffect="non-scaling-stroke"
        />
        <circle
          data-shape-id="hip-toggle-knee"
          cx={hipToggle.pMid.x}
          cy={hipToggle.pMid.y}
          r={7.5}
          vectorEffect="non-scaling-stroke"
        />
        <circle
          data-shape-id="hip-toggle-right-pin"
          cx={hipToggle.pRight.x}
          cy={hipToggle.pRight.y}
          r={6.5}
          vectorEffect="non-scaling-stroke"
        />
      </g>
      <g
        transform={toMatrixAttr(svgMatrices.hipR)}
        fill={faceFill}
        stroke={segStroke('hipR')}
        strokeWidth={segStrokeWidth('hipR')}
        {...bindSegment('hipR')}
      >
        <circle cx="824" cy="955" r="10" vectorEffect="non-scaling-stroke" />
        <polygon
          data-shape-id="hip-r"
          points="833.7,957.3 795.7,1102.3 778.3,1097.7 816.3,952.7"
          vectorEffect="non-scaling-stroke"
        />
        <circle cx="787" cy="1100" r="14" vectorEffect="non-scaling-stroke" />
      </g>
      <g
        transform={toMatrixAttr(svgMatrices.hipL)}
        fill={faceFill}
        stroke={segStroke('hipL')}
        strokeWidth={segStrokeWidth('hipL')}
        {...bindSegment('hipL')}
      >
        <circle cx="824" cy="955" r="10" vectorEffect="non-scaling-stroke" />
        <polygon
          data-shape-id="hip-l"
          points="833.7,957.3 795.7,1102.3 778.3,1097.7 816.3,952.7"
          vectorEffect="non-scaling-stroke"
        />
        <circle cx="787" cy="1100" r="14" vectorEffect="non-scaling-stroke" />
      </g>

      {/* Torso Shield (solid bodyFill matching other bones, layered behind active swivels) */}
      <g
        transform={toMatrixAttr(svgMatrices.lumbar)}
        fill={bodyFill}
        stroke={segStroke('lumbar')}
        strokeWidth={segStrokeWidth('lumbar')}
        {...bindSegment('lumbar')}
      >
        <path
          data-shape-id="torso"
          d="M824,652 L844,654 C880,664 912,700 916,760 C919,800 905,860 880,910 C858,945 840,968 824,968 C808,968 790,945 768,910 C743,860 729,800 732,760 C736,700 768,664 804,654 Z"
          vectorEffect="non-scaling-stroke"
        />
      </g>

      {/* Active Spine Swivel Column & Clavicle Hub (faceFill accent) */}
      <g
        transform={toMatrixAttr(svgMatrices.lumbar)}
        fill={faceFill}
        stroke={segStroke('lumbar')}
        strokeWidth={segStrokeWidth('lumbar')}
        {...bindSegment('lumbar')}
      >
        <circle cx="824" cy="955" r="14" vectorEffect="non-scaling-stroke" />
        <rect
          data-shape-id="spine-swivel"
          x="816"
          y="668"
          width="16"
          height="290"
          rx="8"
          vectorEffect="non-scaling-stroke"
        />
      </g>
      <g
        transform={toMatrixAttr(svgMatrices.thorax)}
        fill={faceFill}
        stroke={segStroke('thorax')}
        strokeWidth={segStrokeWidth('thorax')}
        {...bindSegment('thorax')}
      >
        <circle data-shape-id="clavicle-hub" cx="824" cy="683" r="13" vectorEffect="non-scaling-stroke" />
      </g>

      {/* Active Shoulder Swivel Braces (faceFill accent layered on top of solid torso) */}
      <g
        transform={toMatrixAttr(svgMatrices.swivelR)}
        fill={faceFill}
        stroke={segStroke('swivelR')}
        strokeWidth={segStrokeWidth('swivelR')}
        {...bindSegment('swivelR')}
      >
        <circle cx="824" cy="955" r="11" vectorEffect="non-scaling-stroke" />
        <polygon
          data-shape-id="swivel-r"
          points="815.5,953.2 830.5,958.8 930.5,690.8 915.5,685.2"
          vectorEffect="non-scaling-stroke"
        />
        <circle cx="923" cy="688" r="14" vectorEffect="non-scaling-stroke" />
      </g>
      <g
        transform={toMatrixAttr(svgMatrices.swivelL)}
        fill={faceFill}
        stroke={segStroke('swivelL')}
        strokeWidth={segStrokeWidth('swivelL')}
        {...bindSegment('swivelL')}
      >
        <circle cx="824" cy="955" r="11" vectorEffect="non-scaling-stroke" />
        <polygon
          data-shape-id="swivel-l"
          points="815.5,953.2 830.5,958.8 930.5,690.8 915.5,685.2"
          vectorEffect="non-scaling-stroke"
        />
        <circle cx="923" cy="688" r="14" vectorEffect="non-scaling-stroke" />
      </g>

      {/* Right Arm (Anatomical R -> screen left, mirrored from SVG armR) */}
      <g>
        <g
          transform={toMatrixAttr(svgMatrices.braceR)}
          fill={faceFill}
          stroke={segStroke('braceR')}
          strokeWidth={segStrokeWidth('braceR')}
          {...bindSegment('braceR')}
        >
          <ellipse cx="824" cy="683" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="clav-inner-r"
            points={makeBridgePoints(824, 683, 873.5, 685.5, 11.5)}
            vectorEffect="non-scaling-stroke"
          />
          <ellipse cx="873.5" cy="685.5" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.clavOuterR)}
          fill={faceFill}
          stroke={segStroke('clavOuterR')}
          strokeWidth={segStrokeWidth('clavOuterR')}
          {...bindSegment('clavOuterR')}
        >
          <ellipse cx="873.5" cy="685.5" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="clav-outer-r"
            points={makeBridgePoints(873.5, 685.5, 923, 688, 11.5)}
            vectorEffect="non-scaling-stroke"
          />
          <ellipse cx="923" cy="688" rx={(12 / COLLAR_LINK_SCALE).toFixed(2)} ry="12" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.humerusR)}
          fill={bodyFill}
          stroke={segStroke('humerusR')}
          strokeWidth={segStrokeWidth('humerusR')}
          {...bindSegment('humerusR')}
        >
          <circle cx="923" cy="688" r="24" vectorEffect="non-scaling-stroke" />
          <path
            data-shape-id="upper-r"
            d="M916,686 C940,664 1000,655 1060,658 C1090,660 1110,672 1118,688 C1110,704 1090,716 1060,718 C1000,721 940,712 916,686 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.forearmR)}
          fill={bodyFill}
          stroke={segStroke('forearmR')}
          strokeWidth={segStrokeWidth('forearmR')}
          {...bindSegment('forearmR')}
        >
          <circle cx="1113" cy="688" r="14" vectorEffect="non-scaling-stroke" />
          <path
            data-shape-id="fore-r"
            d="M1100,688 C1104,678 1112,672 1126,670 L1262,676 C1278,680 1288,684 1290,688 C1288,692 1278,696 1262,700 L1126,706 C1112,704 1104,698 1100,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.fingerR)}
          fill={bodyFill}
          stroke={segStroke('fingerR')}
          strokeWidth={segStrokeWidth('fingerR')}
          {...bindSegment('fingerR')}
        >
          <path
            data-shape-id="hand-r-fingers"
            d="M1280,688 C1284,680 1292,676 1305,677 L1392,681 L1405,688 L1392,695 L1305,699 C1292,700 1284,696 1280,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.thumbR)}
          fill={thumbFillR}
          data-thumb-lock-strain={thumbStrainR.toFixed(2)}
          stroke={segStroke('thumbR')}
          strokeWidth={segStrokeWidth('thumbR')}
          {...bindSegment('thumbR')}
        >
          <path
            data-shape-id="hand-r-thumb"
            d="M1280,688 C1284,680 1292,676 1305,677 L1355,682 L1368,688 L1355,694 L1305,699 C1292,700 1284,696 1280,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.handR)}
          fill={handStrainFillR}
          data-thumb-lock-strain={thumbStrainR > 0.08 ? thumbStrainR.toFixed(2) : undefined}
          stroke={segStroke('handR')}
          strokeWidth={segStrokeWidth('handR')}
          {...bindSegment('handR')}
        >
          <circle data-shape-id="wrist-r" cx="1283" cy="688" r="10" vectorEffect="non-scaling-stroke" />
        </g>
      </g>

      {/* Left Arm (Anatomical L -> screen right) */}
      <g>
        <g
          transform={toMatrixAttr(svgMatrices.braceL)}
          fill={faceFill}
          stroke={segStroke('braceL')}
          strokeWidth={segStrokeWidth('braceL')}
          {...bindSegment('braceL')}
        >
          <ellipse cx="824" cy="683" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="clav-inner-l"
            points={makeBridgePoints(824, 683, 873.5, 685.5, 11.5)}
            vectorEffect="non-scaling-stroke"
          />
          <ellipse cx="873.5" cy="685.5" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.clavOuterL)}
          fill={faceFill}
          stroke={segStroke('clavOuterL')}
          strokeWidth={segStrokeWidth('clavOuterL')}
          {...bindSegment('clavOuterL')}
        >
          <ellipse cx="873.5" cy="685.5" rx={(11.5 / COLLAR_LINK_SCALE).toFixed(2)} ry="11.5" vectorEffect="non-scaling-stroke" />
          <polygon
            data-shape-id="clav-outer-l"
            points={makeBridgePoints(873.5, 685.5, 923, 688, 11.5)}
            vectorEffect="non-scaling-stroke"
          />
          <ellipse cx="923" cy="688" rx={(12 / COLLAR_LINK_SCALE).toFixed(2)} ry="12" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.humerusL)}
          fill={bodyFill}
          stroke={segStroke('humerusL')}
          strokeWidth={segStrokeWidth('humerusL')}
          {...bindSegment('humerusL')}
        >
          <circle cx="923" cy="688" r="24" vectorEffect="non-scaling-stroke" />
          <path
            data-shape-id="upper-l"
            d="M916,686 C940,664 1000,655 1060,658 C1090,660 1110,672 1118,688 C1110,704 1090,716 1060,718 C1000,721 940,712 916,686 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.forearmL)}
          fill={bodyFill}
          stroke={segStroke('forearmL')}
          strokeWidth={segStrokeWidth('forearmL')}
          {...bindSegment('forearmL')}
        >
          <circle cx="1113" cy="688" r="14" vectorEffect="non-scaling-stroke" />
          <path
            data-shape-id="fore-l"
            d="M1100,688 C1104,678 1112,672 1126,670 L1262,676 C1278,680 1288,684 1290,688 C1288,692 1278,696 1262,700 L1126,706 C1112,704 1104,698 1100,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.fingerL)}
          fill={bodyFill}
          stroke={segStroke('fingerL')}
          strokeWidth={segStrokeWidth('fingerL')}
          {...bindSegment('fingerL')}
        >
          <path
            data-shape-id="hand-l-fingers"
            d="M1280,688 C1284,680 1292,676 1305,677 L1392,681 L1405,688 L1392,695 L1305,699 C1292,700 1284,696 1280,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.thumbL)}
          fill={thumbFillL}
          data-thumb-lock-strain={thumbStrainL.toFixed(2)}
          stroke={segStroke('thumbL')}
          strokeWidth={segStrokeWidth('thumbL')}
          {...bindSegment('thumbL')}
        >
          <path
            data-shape-id="hand-l-thumb"
            d="M1280,688 C1284,680 1292,676 1305,677 L1355,682 L1368,688 L1355,694 L1305,699 C1292,700 1284,696 1280,688 Z"
            vectorEffect="non-scaling-stroke"
          />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.handL)}
          fill={handStrainFillL}
          data-thumb-lock-strain={thumbStrainL > 0.08 ? thumbStrainL.toFixed(2) : undefined}
          stroke={segStroke('handL')}
          strokeWidth={segStrokeWidth('handL')}
          {...bindSegment('handL')}
        >
          <circle data-shape-id="wrist-l" cx="1283" cy="688" r="10" vectorEffect="non-scaling-stroke" />
        </g>
      </g>

      {/* Neck & Head Stack */}
      <g>
        <g
          transform={toMatrixAttr(svgMatrices.neck)}
          fill={bodyFill}
          stroke={segStroke('neck')}
          strokeWidth={segStrokeWidth('neck')}
          {...bindSegment('neck')}
        >
          <rect x="800" y="618" width="48" height="62" rx="20" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.head)}
          fill={bodyFill}
          stroke={segStroke('head')}
          strokeWidth={segStrokeWidth('head')}
          {...bindSegment('head')}
        >
          <rect x="789" y="565" width="70" height="45" rx="22" vectorEffect="non-scaling-stroke" />
          <path
            data-shape-id="skull"
            d="M824,468 C870,468 878,520 878,545 C878,590 866,612 850,620 C840,625 832,626 824,626 C816,626 808,625 798,620 C782,612 770,590 770,545 C770,520 778,468 824,468 Z"
            vectorEffect="non-scaling-stroke"
          />
          <rect x="818" y="540" width="12" height="82" rx="6" vectorEffect="non-scaling-stroke" />
        </g>
        <g
          transform={toMatrixAttr(svgMatrices.lip)}
          fill={faceplateCharge.chargeIntensity > 0.005 ? faceplateCharge.fillHex : faceFill}
          stroke={faceplateCharge.chargeIntensity > 0.005 ? faceplateCharge.rimHex : segStroke('lip')}
          strokeWidth={
            faceplateCharge.chargeIntensity > 0.005
              ? Math.max(segStrokeWidth('lip'), 1.5 + faceplateCharge.chargeIntensity * 1.6)
              : segStrokeWidth('lip')
          }
          {...bindSegment('lip')}
        >
          <circle
            data-shape-id="face-medallion"
            data-faceplate-charge-intensity={faceplateCharge.chargeIntensity.toFixed(3)}
            data-faceplate-fill-hex={faceplateCharge.fillHex}
            cx="824"
            cy="540"
            r="30"
            vectorEffect="non-scaling-stroke"
          />
          {faceplateCharge.coreGlowOpacity > 0.01 && (
            <circle
              data-faceplate-inner-charge="true"
              cx="824"
              cy="540"
              r={16 + faceplateCharge.chargeIntensity * 13.5}
              fill="url(#bitruvius-faceplate-charge-grad)"
              stroke={faceplateCharge.rimHex}
              strokeWidth={1.3}
              opacity={faceplateCharge.coreGlowOpacity}
              pointerEvents="none"
              vectorEffect="non-scaling-stroke"
            />
          )}
          {faceplateGazeTarget &&
            Math.hypot(
              faceplateGazeTarget.x - computedJoints.lip.x,
              faceplateGazeTarget.y - computedJoints.lip.y
            ) > 8 && (() => {
              const gazeWorldDeg =
                (Math.atan2(
                  faceplateGazeTarget.y - computedJoints.lip.y,
                  faceplateGazeTarget.x - computedJoints.lip.x
                ) *
                  180) /
                Math.PI;
              const localGazeDeg = gazeWorldDeg - computedJoints.head.worldAngle;
              const rad = (localGazeDeg * Math.PI) / 180;
              const cx = 824 + Math.cos(rad) * 18;
              const cy = 540 + Math.sin(rad) * 18;
              return (
                <g data-faceplate-sensory-aim="true" pointerEvents="none">
                  <line
                    x1="824"
                    y1="540"
                    x2={cx.toFixed(2)}
                    y2={cy.toFixed(2)}
                    stroke={faceplateCharge.rimHex}
                    strokeWidth={1.6}
                    strokeOpacity={0.85}
                    vectorEffect="non-scaling-stroke"
                  />
                  <circle
                    cx={cx.toFixed(2)}
                    cy={cy.toFixed(2)}
                    r={4.2}
                    fill="#ECFDF5"
                    fillOpacity={0.92}
                    stroke={faceplateCharge.rimHex}
                    strokeWidth={1.2}
                    vectorEffect="non-scaling-stroke"
                  />
                </g>
              );
            })()}
        </g>
      </g>
      </g>

      {/* Interactive Translucent Verdigris/Green Joint Dots Centered Squarely Over Each Radius */}
      <g data-joint-handles="true">
        {jointHandles.map((handle) => {
          const joint = computedJoints[handle.id];
          const runtime = armature.joints[handle.id];
          const isSelected = selectedJointId === handle.id;
          const isHovered = hoveredJointId === handle.id;
          const isRigid = runtime?.physicsMode === 'rigid';
          const isPinnedTarget = Boolean(armature.pinnedTargets?.[handle.id]);
          const isExplicitPin = isPinnedTarget || (joint.mode === 'PIN' && !joint.spec.locked);
          const isIK = joint.mode === 'IK';
          const canDrag =
            !isRigid &&
            (isPinnedTarget ||
              (!isExplicitPin &&
                (!joint.spec.locked ||
                  (joint.spec.isTip &&
                    Boolean(joint.spec.parentId) &&
                    armature.joints[joint.spec.parentId!]?.mode !== 'PIN' &&
                    armature.joints[joint.spec.parentId!]?.physicsMode !== 'rigid'))));

          const collarSnapState = joint.collarSnapState;
          const collarResistanceRatio = joint.collarResistanceRatio;
          const neckCollarPressureRatio =
            handle.id === 'neck' ? (joint.neckCollarPressureRatio ?? 0) : 0;
          const shoulderSwivelPressureRatio =
            handle.id === 'swivelR' || handle.id === 'swivelL'
              ? (joint.shoulderSwivelPressureRatio ?? 0)
              : 0;
          const thumbLockStrainRatio =
            handle.id === 'thumbTipR' || handle.id === 'thumbTipL'
              ? (joint.thumbLockStrainRatio ?? 0)
              : 0;
          const neckTensionMix =
            neckCollarPressureRatio > 0
              ? Math.min(1, Math.pow(neckCollarPressureRatio, 0.72))
              : 0;
          const swivelTensionMix =
            shoulderSwivelPressureRatio > 0
              ? Math.min(1, Math.pow(shoulderSwivelPressureRatio, 0.72))
              : 0;
          const thumbTensionMix =
            thumbLockStrainRatio > 0
              ? Math.min(1, Math.pow(thumbLockStrainRatio, 0.68))
              : 0;
          const strainMix = Math.max(neckTensionMix, swivelTensionMix, thumbTensionMix);
          const isCollarResisting = collarSnapState === 'resisting';
          const isCollarSnapped = collarSnapState === 'snapped';

          const baseRingStroke = isExplicitPin
            ? '#D97706'
            : isCollarResisting
            ? '#D97706'
            : isCollarSnapped
            ? darkMode
              ? DARK_MODE_HIGHLIGHT_PURPLE
              : '#0D9488'
            : isIK
            ? darkMode
              ? DARK_MODE_HIGHLIGHT_PURPLE
              : '#0D9488'
            : greenGlow;

          const ringStroke =
            strainMix > 0
              ? blendHexColors(greenGlow, strainRed, strainMix)
              : baseRingStroke;

          const jointDotFill =
            strainMix > 0
              ? blendHexColors(greenJoint, strainRed, strainMix)
              : isExplicitPin
              ? '#F59E0B'
              : isCollarSnapped
              ? darkMode
                ? DARK_MODE_HIGHLIGHT_PURPLE
                : '#0D9488'
              : isCollarResisting
              ? '#F59E0B'
              : greenJoint;

          return (
            <g
              key={`joint-dot-${handle.id}`}
              data-joint-dot={handle.id}
              data-joint-mode={joint.mode}
              data-radius-center={handle.radiusName}
              data-collar-snap-state={collarSnapState}
              data-collar-resistance={
                collarResistanceRatio !== undefined
                  ? collarResistanceRatio.toFixed(2)
                  : undefined
              }
              data-neck-collar-pressure={neckCollarPressureRatio.toFixed(2)}
              data-shoulder-swivel-pressure={
                handle.id === 'swivelR' || handle.id === 'swivelL'
                  ? shoulderSwivelPressureRatio.toFixed(2)
                  : undefined
              }
              data-thumb-lock-pressure={
                handle.id === 'thumbTipR' || handle.id === 'thumbTipL'
                  ? thumbLockStrainRatio.toFixed(2)
                  : undefined
              }
              data-loin-stretch={
                handle.id === 'pelvis'
                  ? (joint.loinStretchRatio ?? 0).toFixed(2)
                  : undefined
              }
              transform={`translate(${handle.x}, ${handle.y}) scale(${1 / zoom})`}
              onPointerEnter={() => {
                setHoveredJointId(handle.id);
                onHoverJoint?.(handle.id);
              }}
              onPointerLeave={() => {
                setHoveredJointId(null);
                onHoverJoint?.(null);
              }}
              onPointerDown={(e) => onPointerDownJoint(e, handle.id)}
              style={{
                cursor: isPanning
                  ? 'grabbing'
                  : isPinnedTarget
                  ? 'grab'
                  : !canDrag
                  ? 'default'
                  : 'pointer',
              }}
            >
              <circle r={6.5} fill="transparent" />
              {/* Subtle translucent halo on IK/selected/hovered/strained joints */}
              {(isSelected ||
                isHovered ||
                isIK ||
                isExplicitPin ||
                isCollarResisting ||
                isCollarSnapped ||
                strainMix > 0.05) && (
                <circle
                  r={
                    isSelected
                      ? 5.2
                      : strainMix > 0.05
                      ? 4.7 + strainMix * 1.4
                      : isCollarSnapped
                      ? 4.9
                      : isCollarResisting
                      ? 4.7
                      : isHovered
                      ? 4.6
                      : 3.7
                  }
                  fill="none"
                  stroke={ringStroke}
                  strokeOpacity={
                    strainMix > 0.05
                      ? 0.56 + strainMix * 0.42
                      : isSelected
                      ? 0.82
                      : isCollarSnapped
                      ? 0.86
                      : isCollarResisting
                      ? 0.55 + (collarResistanceRatio ?? 0) * 0.35
                      : isHovered
                      ? 0.68
                      : 0.48
                  }
                  strokeWidth={
                    strainMix > 0.05 || isSelected || isCollarSnapped
                      ? 1.35
                      : isHovered
                      ? 1.15
                      : 0.9
                  }
                  strokeDasharray={
                    isExplicitPin || isCollarResisting ? '1.8 1.5' : undefined
                  }
                />
              )}
              <circle
                r={isSelected ? 2.4 + highEnergyCharge * 0.65 : 2.05 + highEnergyCharge * 0.55}
                fill={
                  highEnergyCharge > 0.05 && strainMix <= 0.05 && !isExplicitPin
                    ? blendHexColors(jointDotFill, '#4ADE80', highEnergyCharge * 0.65)
                    : jointDotFill
                }
                fillOpacity={
                  strainMix > 0
                    ? 0.54 + strainMix * 0.44
                    : highEnergyCharge > 0.05
                    ? Math.min(0.98, 0.68 + highEnergyCharge * 0.3)
                    : isSelected || isHovered || isCollarResisting || isCollarSnapped
                    ? 0.82
                    : 0.54
                }
              />
              {isPinnedTarget && (
                <path
                  d="M -2.6 0 H 2.6 M 0 -2.6 V 2.6"
                  fill="none"
                  stroke={darkMode ? '#FDE68A' : '#78350F'}
                  strokeWidth={1.1}
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </g>
          );
        })}

        {(() => {
          const thorax = computedJoints.thorax;
          const neck = computedJoints.neck;
          const sep = armature.neckCollarSeparation ?? { x: 0, y: 0 };
          const sepDist = Math.hypot(sep.x, sep.y);
          const maxSepPx = Math.max(
            1e-4,
            (neck.spec.restTip
              ? Math.hypot(
                  neck.spec.restTip[0] - neck.spec.restPivot[0],
                  neck.spec.restTip[1] - neck.spec.restPivot[1]
                )
              : neck.effectiveLengthPx) *
              0.5 *
              PUPPYT_TO_EVOLVED_SCALE
          );
          const pressure =
            sepDist > 1e-3 ? Math.max(0, Math.min(1, sepDist / maxSepPx)) : 0;
          const tensionMix = pressure > 0 ? Math.min(1, Math.pow(pressure, 0.72)) : 0;
          const strainRed = darkMode ? DARK_MODE_COOL_CRIMSON : REPO_STRAIN_CRIMSON;
          const x = (thorax.x + neck.x) / 2;
          const y = (thorax.y + neck.y) / 2;
          return (
            <g
              data-neck-collar-magnet="true"
              data-neck-collar-pressure={pressure.toFixed(2)}
              transform={`translate(${x}, ${y}) scale(${1 / zoom})`}
              onPointerDown={onPointerDownNeckCollarMagnet}
              onDoubleClick={(event) => {
                event.stopPropagation();
                onResetNeckCollarMagnet();
              }}
              style={{ cursor: isPanning ? 'grabbing' : 'move' }}
            >
              <title>Drag to separate the neck and collar group; double-click to reconnect</title>
              <circle r={8} fill="transparent" />
              <circle
                r={3.5}
                fill="none"
                stroke={blendHexColors(greenGlow, strainRed, tensionMix)}
                strokeOpacity={tensionMix > 0 ? 0.52 + tensionMix * 0.42 : 0.38}
                strokeWidth={1.15}
              />
              <path
                d="M-1.6,-1.7 V1.7 M1.6,-1.7 V1.7"
                fill="none"
                stroke={blendHexColors(greenJoint, strainRed, tensionMix)}
                strokeOpacity={tensionMix > 0 ? 0.75 + tensionMix * 0.25 : 1}
                strokeWidth={1.15}
                strokeLinecap="round"
              />
            </g>
          );
        })()}

        {/* Bottom Shoulder Swivel Magnetic Pressure Engine */}
        {(() => {
          const swivelR = computedJoints.swivelR;
          const swivelL = computedJoints.swivelL;
          const sep = armature.shoulderSwivelSeparation ?? { x: 0, y: 0 };
          const sepDist = Math.hypot(sep.x, sep.y);
          const maxSepPx = Math.max(1e-4, getShoulderSwivelMaxSeparationPx());
          const pressure =
            sepDist > 1e-3 ? Math.max(0, Math.min(1, sepDist / maxSepPx)) : 0;
          const tensionMix = pressure > 0 ? Math.min(1, Math.pow(pressure, 0.72)) : 0;
          const x = (swivelR.x + swivelL.x) / 2;
          const y = (swivelR.y + swivelL.y) / 2;
          return (
            <g
              data-shoulder-swivel-magnet="true"
              data-shoulder-swivel-pressure={pressure.toFixed(2)}
              transform={`translate(${x}, ${y}) scale(${1 / zoom})`}
              onPointerDown={(e) => onPointerDownShoulderSwivelMagnet?.(e)}
              onDoubleClick={(event) => {
                event.stopPropagation();
                onResetShoulderSwivelMagnet?.();
              }}
              style={{ cursor: isPanning ? 'grabbing' : 'move' }}
            >
              <title>Drag to stretch the bottom of the shoulder swivels; double-click to reconnect</title>
              <circle r={8} fill="transparent" />
              <circle
                r={3.5}
                fill="none"
                stroke={blendHexColors(greenGlow, strainRed, tensionMix)}
                strokeOpacity={tensionMix > 0 ? 0.52 + tensionMix * 0.42 : 0.38}
                strokeWidth={1.15}
              />
              <path
                d="M-1.6,-1.7 V1.7 M1.6,-1.7 V1.7"
                fill="none"
                stroke={blendHexColors(greenJoint, strainRed, tensionMix)}
                strokeOpacity={tensionMix > 0 ? 0.75 + tensionMix * 0.25 : 1}
                strokeWidth={1.15}
                strokeLinecap="round"
              />
            </g>
          );
        })()}

        {/* Pain-compliance radiating bursts when a thumb is grabbed/twisted */}
        {(['R', 'L'] as const).map((side) => {
          const strain = side === 'R' ? thumbStrainR : thumbStrainL;
          if (strain <= 0.04) return null;
          const thumb = computedJoints[side === 'R' ? 'thumbR' : 'thumbL'];
          const tip = computedJoints[side === 'R' ? 'thumbTipR' : 'thumbTipL'];
          const cx = (thumb.x + tip.x) * 0.5;
          const cy = (thumb.y + tip.y) * 0.5;
          const burstScale = 0.75 + strain * 0.55;
          const opacity = Math.min(0.95, 0.28 + strain * 0.67);
          const rays = [
            { a: -138, r1: 8, r2: 22 },
            { a: -96, r1: 9, r2: 25 },
            { a: -42, r1: 8, r2: 21 },
            { a: 36, r1: 8, r2: 22 },
            { a: 94, r1: 9, r2: 24 },
            { a: 146, r1: 8, r2: 20 },
          ];
          return (
            <g
              key={`thumb-lock-burst-${side}`}
              data-thumb-lock-burst={side}
              data-thumb-lock-strain={strain.toFixed(2)}
              transform={`translate(${cx}, ${cy}) scale(${(1 / Math.max(0.45, zoom)) * burstScale})`}
              pointerEvents="none"
            >
              {rays.map((ray, idx) => {
                const rad = (ray.a * Math.PI) / 180;
                const x1 = Math.cos(rad) * ray.r1;
                const y1 = Math.sin(rad) * ray.r1;
                const x2 = Math.cos(rad) * ray.r2;
                const y2 = Math.sin(rad) * ray.r2;
                return (
                  <line
                    key={idx}
                    x1={x1.toFixed(2)}
                    y1={y1.toFixed(2)}
                    x2={x2.toFixed(2)}
                    y2={y2.toFixed(2)}
                    stroke={strainRed}
                    strokeOpacity={opacity}
                    strokeWidth={1.65}
                    strokeLinecap="round"
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
            </g>
          );
        })}

        {/* Interactive Center Toggle Hinge ("knee") for the 2-bone hip bridge */}
        <g
          data-hip-toggle-dot="true"
          data-hip-toggle-state={hipToggle.state}
          transform={`translate(${hipToggle.pMid.x}, ${hipToggle.pMid.y}) scale(${1 / zoom})`}
          onPointerDown={(e) => onPointerDownHipToggle?.(e)}
          style={{ cursor: isPanning ? 'grabbing' : 'ns-resize' }}
        >
          <circle r={6.5} fill="transparent" />
          <circle
            r={3.9}
            fill="none"
            stroke={greenGlow}
            strokeOpacity={0.56}
            strokeWidth={0.95}
          />
          <circle
            r={2.1}
            fill={greenJoint}
            fillOpacity={0.76}
          />
        </g>

        {/* Per-Arm Axial Reverse Swivel Handles (click to flip 180°, drag to swivel smoothly) */}
        {armSwivelHandles.map((sw) => {
          const isReversed = sw.reverseFactor < 0;
          const accent = isReversed
            ? darkMode
              ? DARK_MODE_HIGHLIGHT_PURPLE
              : '#0D9488'
            : greenGlow;
          return (
            <g
              key={`arm-swivel-dot-${sw.side}`}
              data-arm-swivel-dot={sw.side}
              data-arm-swivel-deg={sw.deg.toFixed(1)}
              data-arm-reversed={isReversed ? 'true' : 'false'}
              transform={`translate(${sw.x}, ${sw.y}) scale(${1 / zoom})`}
              onPointerDown={(e) => onPointerDownArmSwivel?.(e, sw.side)}
              style={{ cursor: isPanning ? 'grabbing' : 'ns-resize' }}
            >
              <circle r={6.5} fill="transparent" />
              <circle
                r={3.9}
                fill="none"
                stroke={accent}
                strokeOpacity={isReversed ? 0.84 : 0.52}
                strokeWidth={isReversed ? 1.25 : 0.9}
                strokeDasharray={isReversed ? undefined : '2.1 1.4'}
              />
              <circle
                r={1.85}
                fill={isReversed ? accent : greenJoint}
                fillOpacity={isReversed ? 0.86 : 0.62}
              />
            </g>
          );
        })}
        <g
          data-torso-ik-handle="true"
          transform={`translate(${torsoCenter.x}, ${torsoCenter.y}) scale(${1 / zoom})`}
          onPointerEnter={() => setHoveredJointId('lumbar')}
          onPointerLeave={() => setHoveredJointId(null)}
          onPointerDown={(e) => onPointerDownTorso(e, torsoCenter)}
          style={{ cursor: isPanning ? 'grabbing' : 'move' }}
        >
          <title>Drag to balance the torso with the whole figure</title>
          <circle r={8} fill="transparent" />
          <circle
            r={4.5}
            fill="none"
            stroke={activeAccent}
            strokeOpacity={selectedJointId === 'lumbar' ? 0.9 : 0.58}
            strokeWidth={selectedJointId === 'lumbar' ? 1.35 : 1}
          />
          <circle r={1.7} fill={greenJoint} fillOpacity={0.78} />
        </g>
        <g
          data-faceplate-green-emission="true"
          data-spotlight-reach={
            (faceplateRadiusPx * FACEPLATE_SPOTLIGHT_REACH_MULTIPLIER).toFixed(1)
          }
          transform={`translate(${computedJoints.lip.x.toFixed(2)}, ${computedJoints.lip.y.toFixed(2)})`}
          pointerEvents="none"
          style={{
            mixBlendMode: 'screen',
            opacity:
              shootEased > 0.005
                ? Math.min(1, shootEased * (0.84 + faceplateLightProgress * 0.16))
                : 0,
          }}
        >
          <g
            style={{
              transform: `scale(${0.12 + shootEased * 0.88})`,
              transformOrigin: '0px 0px',
            }}
          >
            <circle
              r={faceplateRadiusPx * FACEPLATE_SPOTLIGHT_REACH_MULTIPLIER}
              fill="url(#bitruvius-faceplate-emission-grad)"
            />
          </g>
        </g>
      </g>
    </g>
  );
});
