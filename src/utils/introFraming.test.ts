import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  INTRO_DRAG_PROMPT_LINE_1,
  INTRO_DRAG_PROMPT_LINE_2,
  INTRO_GREETING_LINE_1_SETTLED,
  INTRO_GREETING_PART_2,
  SPOTLIGHT_ABSORB_DURATION_MS,
  SPOTLIGHT_RELEASE_DURATION_MS,
  SPOTLIGHT_SHOOT_DURATION_MS,
  computeFaceplateGreenCharge,
  computeHaloAbsorptionState,
  computeSpotlightBeamState,
  getSpotlightPhaseLabel,
  stepSpotlightTransition,
} from './introFraming.ts';

describe('introFraming spotlight transition', () => {
  it('absorbs halo completely before emitting spotlight cone', () => {
    let state = { absorbProgress: 0, shootProgress: 0 };
    assert.equal(getSpotlightPhaseLabel(state), 'idle');

    // Midway through absorption, shootProgress must still be 0
    state = stepSpotlightTransition(state, true, SPOTLIGHT_ABSORB_DURATION_MS * 0.5);
    assert.ok(state.absorbProgress > 0.45 && state.absorbProgress < 0.55);
    assert.equal(state.shootProgress, 0);
    assert.equal(getSpotlightPhaseLabel(state), 'absorbing');

    // Finish absorption
    state = stepSpotlightTransition(state, true, SPOTLIGHT_ABSORB_DURATION_MS * 0.5);
    assert.ok(state.absorbProgress >= 0.99);
    assert.equal(getSpotlightPhaseLabel(state), 'emitting');

    // Complete emission
    state = stepSpotlightTransition(state, true, SPOTLIGHT_SHOOT_DURATION_MS);
    assert.equal(state.absorbProgress, 1);
    assert.equal(state.shootProgress, 1);
  });

  it('retracts beam cleanly before releasing halo', () => {
    let state = { absorbProgress: 1, shootProgress: 1 };
    state = stepSpotlightTransition(state, false, SPOTLIGHT_RELEASE_DURATION_MS * 0.4);
    assert.ok(state.shootProgress < 0.7 && state.shootProgress > 0.4);
    assert.equal(state.absorbProgress, 1);

    state = stepSpotlightTransition(state, false, SPOTLIGHT_RELEASE_DURATION_MS * 2.5);
    assert.equal(state.shootProgress, 0);
    assert.equal(state.absorbProgress, 0);
    assert.equal(getSpotlightPhaseLabel(state), 'idle');
  });

  it('shrinks halo into exact faceplate radius and fades out cleanly', () => {
    const navel = { x: 681.5, y: 800 };
    const faceplate = { x: 681.5, y: 547 };
    const start = computeHaloAbsorptionState(navel, faceplate, 25.5, 420, 0);
    assert.equal(start.scale, 1);
    assert.equal(start.opacity, 1);
    assert.deepEqual(start.center, navel);

    const end = computeHaloAbsorptionState(navel, faceplate, 25.5, 420, 1);
    assert.ok(Math.abs(end.scale - 25.5 / 420) < 0.01);
    assert.equal(end.opacity, 0);
    assert.ok(Math.hypot(end.center.x - faceplate.x, end.center.y - faceplate.y) < 0.1);
  });

  it('charges faceplate progressively brighter green during absorption and emission', () => {
    const rest = computeFaceplateGreenCharge(0, 0, false);
    const midAbsorb = computeFaceplateGreenCharge(0.5, 0, false);
    const fullAbsorb = computeFaceplateGreenCharge(1, 0, false);
    const fullEmit = computeFaceplateGreenCharge(1, 1, false);

    assert.equal(rest.chargeIntensity, 0);
    assert.ok(midAbsorb.chargeIntensity > 0.4 && midAbsorb.chargeIntensity < 0.6);
    assert.equal(fullAbsorb.chargeIntensity, 1);
    assert.notEqual(rest.fillHex, fullAbsorb.fillHex);
    assert.notEqual(fullAbsorb.fillHex, fullEmit.fillHex);
  });

  it('shoots spotlight cone along gaze direction with dark dimmed backdrop', () => {
    const beamIdle = computeSpotlightBeamState(
      { x: 681.5, y: 547 },
      { x: 541.5, y: 463 },
      { x: 681.5, y: 760 },
      0,
      25.5,
      360,
      false
    );
    assert.equal(beamIdle.pathD, '');
    assert.equal(beamIdle.stageDimOpacity, 0);

    const beamFull = computeSpotlightBeamState(
      { x: 681.5, y: 547 },
      { x: 541.5, y: 463 },
      { x: 681.5, y: 760 },
      1,
      25.5,
      360,
      false
    );
    assert.ok(beamFull.pathD.startsWith('M '));
    assert.ok(beamFull.stageDimOpacity >= 0.7);
    assert.ok(beamFull.target.x < 681.5);
  });
});

describe('introFraming unbroken greeting & prompt text', () => {
  it('provides clean non-split greeting and drag prompt lines', () => {
    assert.equal(INTRO_GREETING_LINE_1_SETTLED, 'Greetings, pyrson.');
    assert.equal(INTRO_GREETING_PART_2, 'Have you no name?');
    assert.ok(!INTRO_DRAG_PROMPT_LINE_1.endsWith('ch'));
    assert.ok(INTRO_DRAG_PROMPT_LINE_1.includes('choose.'));
    assert.equal(INTRO_DRAG_PROMPT_LINE_2, 'Hands are reserved for spelling.');
  });
});
