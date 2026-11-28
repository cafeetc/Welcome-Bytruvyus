import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CANVAS_ORIGIN } from '../engine/PoseEngine.ts';
import { computeArmature, createPosePreset } from './kinematics.ts';
import {
  HIGH_ENERGY_POSE_THRESHOLD,
  PROJECT_FPS,
  PoseFrame60,
  SIM_FPS,
  SIM_FRAMES_PER_PROJECTED,
  computeBurstSequenceDurationMs,
  computeCursorPaceSimFrames,
  computeEnergyBurstVisualFrame,
  computePoseEnergy,
  evaluateBurstCorrectionFrame,
  selectStrongestPoseFromWindow,
} from './frameProjection.ts';

function poseWithAngles(angles: Partial<Record<'humerusR' | 'humerusL' | 'forearmR' | 'forearmL' | 'femurR' | 'lumbar', number>>) {
  const base = {
    ...createPosePreset('tpose'),
    rootX: DEFAULT_CANVAS_ORIGIN.x,
    rootY: DEFAULT_CANVAS_ORIGIN.y,
    isAnchorPinned: true,
  };
  const nextJoints = { ...base.joints };
  for (const [key, val] of Object.entries(angles)) {
    const id = key as keyof typeof angles;
    if (val !== undefined && nextJoints[id]) {
      nextJoints[id] = { ...nextJoints[id], localAngle: val };
    }
  }
  return { ...base, joints: nextJoints };
}

describe('frameProjection 60fps sim to 12fps strongest-pose projector', () => {
  it('configures 60fps simulation and 12fps projection (5:1 ratio)', () => {
    assert.equal(SIM_FPS, 60);
    assert.equal(PROJECT_FPS, 12);
    assert.equal(SIM_FRAMES_PER_PROJECTED, 5);
  });

  it('selects the strongest peak pose inside a 5-frame window rather than blindly picking every fifth frame', () => {
    const prevProjected = poseWithAngles({ humerusR: 15 });
    const f0 = poseWithAngles({ humerusR: 35, forearmR: 25 });
    const f1 = poseWithAngles({ humerusR: 72, forearmR: 58, humerusL: -42 });
    const f2Peak = poseWithAngles({ humerusR: 118, forearmR: 92, humerusL: -95, lumbar: 22 }); // dramatic apex at index 2!
    const f3 = poseWithAngles({ humerusR: 60, forearmR: 40 });
    const f4 = poseWithAngles({ humerusR: 28, forearmR: 18 }); // 5th frame is weaker settling in-between

    const frames: PoseFrame60[] = [f0, f1, f2Peak, f3, f4].map((armature, idx) => ({
      simFrameIndex: idx,
      armature,
      energy: computePoseEnergy(armature).normalized,
    }));

    const selected = selectStrongestPoseFromWindow(frames, prevProjected);
    assert.equal(selected.sourceOffset, 2, 'Expected mid-window apex frame (offset 2), not blind 5th frame (offset 4)');
    assert.notEqual(selected.sourceOffset, 4);
  });

  it('scales internal 60fps simulation frame advance with user cursor pace', () => {
    const idle = computeCursorPaceSimFrames(0.1, 16.6);
    const gentle = computeCursorPaceSimFrames(4, 16.6);
    const fast = computeCursorPaceSimFrames(30, 16.6);

    assert.equal(idle.simFrames, 0);
    assert.ok(gentle.simFrames >= 1 && gentle.simFrames < fast.simFrames);
    assert.ok(fast.speedPxPerSec > gentle.speedPxPerSec);
  });
});

describe('frameProjection pose energy and burst-and-correct sequence', () => {
  it('detects calm T-pose as low energy and dynamic pose as high energy green pose', () => {
    const rest = poseWithAngles({});
    const restComp = computeArmature(rest, DEFAULT_CANVAS_ORIGIN);
    const restEnergy = computePoseEnergy(rest, restComp, 0);
    assert.equal(restEnergy.isHighEnergy, false);
    assert.ok(restEnergy.normalized < HIGH_ENERGY_POSE_THRESHOLD);

    const dynamic = poseWithAngles({
      humerusR: 105,
      forearmR: -75,
      humerusL: -92,
      forearmL: 65,
      femurR: 48,
      lumbar: 20,
    });
    const dynComp = computeArmature(dynamic, DEFAULT_CANVAS_ORIGIN);
    const dynEnergy = computePoseEnergy(dynamic, dynComp, 900);
    assert.equal(dynEnergy.isHighEnergy, true);
    assert.ok(dynEnergy.normalized >= HIGH_ENERGY_POSE_THRESHOLD);
  });

  it('bursts outward in a green ball and corrects pose back to T-Pose within the same sequence', () => {
    const rest = poseWithAngles({});
    const dynamic = poseWithAngles({
      humerusR: 100,
      forearmR: -80,
      humerusL: -95,
      lumbar: 18,
    });
    const energy = computePoseEnergy(dynamic).normalized;
    const durationMs = computeBurstSequenceDurationMs(energy);
    assert.ok(durationMs >= 500 && durationMs <= 700);

    // At t = 0.07 (initial burst impulse), pose coils/bursts outward and ball expands rapidly
    const recoilPose = evaluateBurstCorrectionFrame(dynamic, rest, 0.07, energy);
    assert.ok(
      Math.abs(recoilPose.joints.humerusR.localAngle) >= Math.abs(dynamic.joints.humerusR.localAngle),
      'Initial burst should recoil outward rather than jumping straight backward'
    );

    const ballEarly = computeEnergyBurstVisualFrame(0.08, energy, { x: 681.5, y: 740 });
    const ballPeak = computeEnergyBurstVisualFrame(0.35, energy, { x: 681.5, y: 740 });
    const ballEnd = computeEnergyBurstVisualFrame(1.0, energy, { x: 681.5, y: 740 });

    assert.equal(ballEarly.active, true);
    assert.ok(ballPeak.outerRadiusPx > ballEarly.outerRadiusPx);
    assert.ok(ballPeak.particles.length >= 10);
    assert.equal(ballEnd.active, false);
    assert.equal(ballEnd.outerOpacity, 0);

    // At t = 1.0, pose is completely corrected to canonical T-Pose
    const finalPose = evaluateBurstCorrectionFrame(dynamic, rest, 1.0, energy);
    assert.equal(finalPose.joints.humerusR.localAngle, rest.joints.humerusR.localAngle);
    assert.equal(finalPose.joints.humerusL.localAngle, rest.joints.humerusL.localAngle);
    assert.equal(finalPose.joints.lumbar.localAngle, rest.joints.lumbar.localAngle);
  });
});
