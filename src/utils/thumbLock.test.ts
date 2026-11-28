import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_CANVAS_ORIGIN } from '../engine/PoseEngine.ts';
import {
  THUMB_LOCK_OFFHAND_FRAMES,
  buildThumbLockOffhandTransition,
  computeArmature,
  createPosePreset,
  hasArmaturePoseDelta,
  interpolateThumbLockSequence,
  solveThumbLockIK,
} from './kinematics.ts';

function setJointLocal(
  armature: ReturnType<typeof createPosePreset>,
  id: 'humerusR' | 'humerusL' | 'forearmR' | 'forearmL',
  localAngle: number
) {
  return {
    ...armature,
    joints: {
      ...armature.joints,
      [id]: {
        ...armature.joints[id],
        localAngle,
      },
    },
  };
}

describe('solveThumbLockIK bilateral elbow tuck and fingertip-to-thumb-base lock', () => {
  it('moves both elbows inward and brings left fingertip to right thumb base from T-pose', () => {
    const base = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    const baseComp = computeArmature(base, DEFAULT_CANVAS_ORIGIN);
    const initialElbowRDist = Math.abs(baseComp.forearmR.x - baseComp.thorax.x);
    const initialElbowLDist = Math.abs(baseComp.forearmL.x - baseComp.thorax.x);

    const targetX = baseComp.thumbR.x + 28;
    const targetY = baseComp.thumbR.y + 85;
    const locked = solveThumbLockIK(base, 'thumbR', targetX, targetY, DEFAULT_CANVAS_ORIGIN);
    const comp = computeArmature(locked, DEFAULT_CANVAS_ORIGIN);

    const lockedElbowRDist = Math.abs(comp.forearmR.x - comp.thorax.x);
    const lockedElbowLDist = Math.abs(comp.forearmL.x - comp.thorax.x);
    assert.ok(
      lockedElbowRDist < initialElbowRDist * 0.55,
      `Right elbow should tuck inward (${lockedElbowRDist.toFixed(1)} vs ${initialElbowRDist.toFixed(1)})`
    );
    assert.ok(
      lockedElbowLDist < initialElbowLDist * 0.55,
      `Left elbow should tuck inward (${lockedElbowLDist.toFixed(1)} vs ${initialElbowLDist.toFixed(1)})`
    );

    const tipToBaseDist = Math.hypot(
      comp.fingerTipL.x - comp.thumbR.x,
      comp.fingerTipL.y - comp.thumbR.y
    );
    assert.ok(
      tipToBaseDist < 6,
      `Left fingertip must meet base of locked right thumb (dist=${tipToBaseDist.toFixed(2)})`
    );
  });

  it('draws a high-raised opposite arm elbow down and inward and still meets thumb base', () => {
    let raised = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    raised = setJointLocal(raised, 'humerusL', -88);
    const raisedComp = computeArmature(raised, DEFAULT_CANVAS_ORIGIN);
    assert.ok(
      raisedComp.forearmL.y < raisedComp.humerusL.y - 30,
      'Precondition: left elbow starts raised high above shoulder'
    );

    const targetX = raisedComp.thumbR.x + 30;
    const targetY = raisedComp.thumbR.y + 92;
    const locked = solveThumbLockIK(raised, 'thumbR', targetX, targetY, DEFAULT_CANVAS_ORIGIN);
    const comp = computeArmature(locked, DEFAULT_CANVAS_ORIGIN);

    assert.ok(
      comp.forearmL.y > comp.humerusL.y + 20,
      `Raised left elbow must drop toward torso side (elbowY=${comp.forearmL.y.toFixed(1)}, shoulderY=${comp.humerusL.y.toFixed(1)})`
    );
    assert.ok(
      Math.abs(comp.forearmL.x - comp.thorax.x) < Math.abs(raisedComp.humerusL.x - raisedComp.thorax.x) + 32,
      'Left elbow must remain tucked inward toward torso side'
    );

    const tipToBaseDist = Math.hypot(
      comp.fingerTipL.x - comp.thumbR.x,
      comp.fingerTipL.y - comp.thumbR.y
    );
    assert.ok(
      tipToBaseDist < 6,
      `Left fingertip must meet right thumb base even when opposite arm started overhead (dist=${tipToBaseDist.toFixed(2)})`
    );
  });

  it('works symmetrically when dragging thumbL while right arm starts raised overhead', () => {
    let raised = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    raised = setJointLocal(raised, 'humerusR', 88);
    const raisedComp = computeArmature(raised, DEFAULT_CANVAS_ORIGIN);
    assert.ok(raisedComp.forearmR.y < raisedComp.humerusR.y - 30);

    const targetX = raisedComp.thumbL.x - 30;
    const targetY = raisedComp.thumbL.y + 92;
    const locked = solveThumbLockIK(raised, 'thumbTipL', targetX, targetY, DEFAULT_CANVAS_ORIGIN);
    const comp = computeArmature(locked, DEFAULT_CANVAS_ORIGIN);

    assert.ok(
      comp.forearmR.y > comp.humerusR.y + 20,
      `Raised right elbow must drop toward torso side (elbowY=${comp.forearmR.y.toFixed(1)}, shoulderY=${comp.humerusR.y.toFixed(1)})`
    );
    const tipToBaseDist = Math.hypot(
      comp.fingerTipR.x - comp.thumbL.x,
      comp.fingerTipR.y - comp.thumbL.y
    );
    assert.ok(
      tipToBaseDist < 6,
      `Right fingertip must meet left thumb base (dist=${tipToBaseDist.toFixed(2)})`
    );
  });

  it('keeps the locked thumb anchored to the cursor instead of snapping away, bringing the whole character toward it', () => {
    const base = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    const baseComp = computeArmature(base, DEFAULT_CANVAS_ORIGIN);
    // Pull right thumb (screen left) outward-and-down toward cursor
    const targetX = baseComp.thumbTipR.x - 45;
    const targetY = baseComp.thumbTipR.y + 65;

    const locked = solveThumbLockIK(base, 'thumbTipR', targetX, targetY, DEFAULT_CANVAS_ORIGIN);
    const comp = computeArmature(locked, DEFAULT_CANVAS_ORIGIN);

    // Locked thumb tip stays right at cursor target (does not snap away to torso)
    const cursorError = Math.hypot(comp.thumbTipR.x - targetX, comp.thumbTipR.y - targetY);
    assert.ok(
      cursorError < 2.0,
      `Locked thumb tip must stay at cursor target instead of snapping away (err=${cursorError.toFixed(2)})`
    );

    // Whole character (pelvis & thorax) is drawn leftward toward the locked thumb
    assert.ok(
      comp.thorax.x < baseComp.thorax.x - 80,
      `Whole character must translate inward toward the locked thumb (thorax.x ${comp.thorax.x.toFixed(1)} vs ${baseComp.thorax.x.toFixed(1)})`
    );
    assert.ok(
      comp.pelvis.x < baseComp.pelvis.x - 80,
      `Pelvis must follow whole-character pull toward the cursor (pelvis.x ${comp.pelvis.x.toFixed(1)} vs ${baseComp.pelvis.x.toFixed(1)})`
    );

    // Upper torso leans slightly away (+X relative to pelvis) as though fighting to pull away
    assert.ok(
      comp.thorax.x - comp.pelvis.x > 6,
      `Character torso should recoil away from lock while pulled in (dx=${(comp.thorax.x - comp.pelvis.x).toFixed(1)})`
    );
  });

  it('transitions the offhand over exactly six frames while keeping the locked thumb anchored', () => {
    assert.equal(THUMB_LOCK_OFFHAND_FRAMES, 6);
    const base = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    const baseComp = computeArmature(base, DEFAULT_CANVAS_ORIGIN);
    const targetX = baseComp.thumbR.x + 25;
    const targetY = baseComp.thumbR.y + 88;

    const frames = buildThumbLockOffhandTransition(
      base,
      'thumbR',
      targetX,
      targetY,
      DEFAULT_CANVAS_ORIGIN
    );
    assert.equal(frames.length, 6, 'Offhand transition must have exactly 6 frames');

    const tipDistances = frames.map((f) => {
      const c = computeArmature(f, DEFAULT_CANVAS_ORIGIN);
      const handleErr = Math.hypot(c.thumbR.x - targetX, c.thumbR.y - targetY);
      assert.ok(handleErr < 2, `Frame locked thumb must stay anchored to cursor (err=${handleErr.toFixed(2)})`);
      return Math.hypot(c.fingerTipL.x - c.thumbR.x, c.fingerTipL.y - c.thumbR.y);
    });

    assert.ok(tipDistances[0] > tipDistances[2], 'Offhand must progress across early frames');
    assert.ok(tipDistances[2] > tipDistances[5], 'Offhand must progress across later frames');
    assert.ok(tipDistances[5] < 6, `Frame 6 offhand fingertip must reach thumb base (dist=${tipDistances[5].toFixed(2)})`);
  });

  it('always produces at least one intermediate frame between point A and point B and starts continuously', () => {
    const base = {
      ...createPosePreset('tpose'),
      rootX: DEFAULT_CANVAS_ORIGIN.x,
      rootY: DEFAULT_CANVAS_ORIGIN.y,
      isAnchorPinned: true,
    };
    const baseComp = computeArmature(base, DEFAULT_CANVAS_ORIGIN);
    const pointA = { x: baseComp.thumbR.x, y: baseComp.thumbR.y };
    const pointB = { x: baseComp.thumbR.x + 2, y: baseComp.thumbR.y + 3 };
    // Even for a tiny 3.6px move, there must be at least 1 intermediate pose strictly in between
    const shortSeq = interpolateThumbLockSequence(base, 'thumbR', pointA, pointB, DEFAULT_CANVAS_ORIGIN);
    assert.ok(shortSeq.length >= 2, `Expected >=2 frames between A and B, got ${shortSeq.length}`);
    assert.ok(hasArmaturePoseDelta(shortSeq[0], shortSeq[shortSeq.length - 1]));

    // At pullDist=0, thumb stays continuous with base pose (no initial jump)
    const zeroPull = solveThumbLockIK(base, 'thumbR', pointA.x, pointA.y, DEFAULT_CANVAS_ORIGIN);
    assert.ok(
      Math.abs(zeroPull.joints.thumbR.localAngle - base.joints.thumbR.localAngle) < 0.01,
      'Zero pull must start continuously from base thumb angle'
    );
  });
});
