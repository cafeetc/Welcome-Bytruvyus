import React, { useEffect, useState } from 'react';
import { Point2D } from '../types/rig';
import {
  DOUBLE_LINE_TOP_WORLD_Y,
  FaceplateChoiceEvaluation,
  INTRO_DRAG_PROMPT_LINE_1,
  INTRO_DRAG_PROMPT_LINE_2,
  INTRO_GREETING_LINE_1_SETTLED,
  INTRO_GREETING_PART_1,
  INTRO_GREETING_PART_2,
  INTRO_N_LABEL,
  INTRO_Y_LABEL,
  IntroChoice,
  NameOptimizationStep,
  OPTIMIZING_NAME_BANNER,
  PLANQUETTE_TITLE,
  PLANQUETTE_WARNING,
  TARGET_OPTIMIZED_NAME,
  computePlanquetteArc,
  getIntroTargetPoints,
  getRandomYExclamation,
} from '../utils/introFraming';
import { PYXL_PX } from '../utils/proportions';

export type IntroStage =
  | 'greeting_1'
  | 'greeting_2'
  | 'prompt'
  | 'n_response'
  | 'input_name'
  | 'optimizing'
  | 'welcomed'
  | 'complete';

const INTRO_LINE_TYPING_MS = 900;
const INTRO_LINE_2_TYPING_MS = 780;
const WELCOME_TEXT_TYPING_MS = 900;
const NAME_PROMPT_TYPING_MS = 650;

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() =>
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  );

  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') {
      return;
    }
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener('change', onChange);
    return () => mq.removeEventListener('change', onChange);
  }, []);

  return reduced;
}

function useTimedTyping(
  text: string,
  startDelayMs = 1000,
  targetDurationMs = 1000
): { displayed: string; isComplete: boolean; isTyping: boolean } {
  const reducedMotion = usePrefersReducedMotion();
  const [typingState, setTypingState] = useState<{
    targetText: string;
    count: number;
    started: boolean;
  }>(() => ({
    targetText: text,
    count: reducedMotion ? text.length : 0,
    started: reducedMotion,
  }));

  useEffect(() => {
    if (reducedMotion || targetDurationMs <= 0) {
      setTypingState({
        targetText: text,
        count: text.length,
        started: Boolean(text),
      });
      return;
    }

    setTypingState({
      targetText: text,
      count: 0,
      started: false,
    });
    if (!text) return;

    let typeTimer: number | null = null;
    const delayTimer = window.setTimeout(() => {
      setTypingState({ targetText: text, count: 0, started: true });
      const charTime = Math.max(14, Math.round(targetDurationMs / Math.max(1, text.length)));
      let current = 0;
      typeTimer = window.setInterval(() => {
        current += 1;
        setTypingState({ targetText: text, count: current, started: true });
        if (current >= text.length && typeTimer !== null) {
          window.clearInterval(typeTimer);
          typeTimer = null;
        }
      }, charTime);
    }, startDelayMs);

    return () => {
      window.clearTimeout(delayTimer);
      if (typeTimer !== null) {
        window.clearInterval(typeTimer);
      }
    };
  }, [reducedMotion, startDelayMs, targetDurationMs, text]);

  const synced = typingState.targetText === text;
  const count = synced
    ? typingState.count
    : reducedMotion || targetDurationMs <= 0
    ? text.length
    : 0;
  const started = synced
    ? typingState.started
    : Boolean(text) && (reducedMotion || targetDurationMs <= 0);

  const isComplete = Boolean(text) && started && count >= text.length;
  const isTyping = Boolean(text) && started && !isComplete;

  return {
    displayed: text.slice(0, count),
    isComplete,
    isTyping,
  };
}

interface FirstScreenSvgOverlayProps {
  restLip: Point2D;
  currentLip: Point2D;
  evaluation: FaceplateChoiceEvaluation;
  isDraggingFaceplate: boolean;
  hoveredChoice: IntroChoice | null;
  darkMode: boolean;
}

export const FirstScreenSvgOverlay: React.FC<FirstScreenSvgOverlayProps> = ({
  restLip,
  currentLip,
  evaluation,
  isDraggingFaceplate,
  hoveredChoice,
  darkMode,
}) => {
  const { targetY, targetN, axisY } = getIntroTargetPoints(restLip);
  const leftX = targetY.x;
  const rightX = targetN.x;

  const baseInk = darkMode ? '#FAF6FF' : '#16001E';
  const activeAccent = darkMode ? '#6EE7B7' : '#0F766E';
  const leftActive =
    evaluation.choice === ('Y' as IntroChoice) || hoveredChoice === ('Y' as IntroChoice);
  const rightActive =
    evaluation.choice === ('N' as IntroChoice) || hoveredChoice === ('N' as IntroChoice);

  const leftColor = leftActive ? activeAccent : baseInk;
  const rightColor = rightActive ? activeAccent : baseInk;

  const leftOpacity = leftActive
    ? 1
    : 0.8 + Math.max(evaluation.progressY, hoveredChoice === ('Y' as IntroChoice) ? 1 : 0) * 0.2;
  const rightOpacity = rightActive
    ? 1
    : 0.8 + Math.max(evaluation.progressN, hoveredChoice === ('N' as IntroChoice) ? 1 : 0) * 0.2;

  const dwellRadius = 34;
  const circleCircumference = 2 * Math.PI * dwellRadius;
  const showIdleBeacon = !isDraggingFaceplate && !hoveredChoice && !evaluation.choice;

  return (
    <g data-first-screen-targets="true">
      {/* Dynamic faceplate drag connector (only appears while dragging) */}
      {Math.hypot(currentLip.x - restLip.x, currentLip.y - restLip.y) > 2 && (
        <line
          x1={restLip.x}
          y1={restLip.y}
          x2={currentLip.x}
          y2={currentLip.y}
          stroke={
            evaluation.choice
              ? activeAccent
              : darkMode
              ? '#D8B4FE'
              : '#583168'
          }
          strokeOpacity={0.88}
          strokeWidth={1.8}
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
        />
      )}

      {/* Subtle focus beacon on faceplate when idle */}
      {showIdleBeacon && (
        <g transform={`translate(${restLip.x}, ${restLip.y})`} pointerEvents="none">
          <circle
            r={44}
            fill="none"
            stroke={activeAccent}
            strokeWidth={1.8}
            strokeDasharray="5 4"
            className="animate-focus-beacon"
            vectorEffect="non-scaling-stroke"
          />
          <text
            x={0}
            y={66}
            textAnchor="middle"
            fill={activeAccent}
            fillOpacity={0.95}
            fontSize={24}
            fontWeight={700}
            fontFamily="Bitstream Vera Sans Mono, monospace"
            letterSpacing="2"
          >
            GRAB
          </text>
        </g>
      )}

      {/* Faceplate drag locator indicator */}
      <g transform={`translate(${currentLip.x}, ${currentLip.y})`} pointerEvents="none">
        <circle
          r={34}
          fill="none"
          stroke={
            evaluation.choice
              ? activeAccent
              : isDraggingFaceplate
              ? darkMode
                ? '#D8B4FE'
                : '#583168'
              : baseInk
          }
          strokeOpacity={evaluation.choice ? 0.95 : isDraggingFaceplate ? 0.85 : 0.38}
          strokeWidth={evaluation.choice ? 2 : 1.2}
          strokeDasharray={evaluation.choice ? undefined : '4 3'}
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M -40 -4 L -46 0 L -40 4"
          fill="none"
          stroke={leftActive ? activeAccent : baseInk}
          strokeOpacity={leftActive ? 0.95 : 0.45}
          strokeWidth={1.4}
          strokeLinecap="square"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M 40 -4 L 46 0 L 40 4"
          fill="none"
          stroke={rightActive ? activeAccent : baseInk}
          strokeOpacity={rightActive ? 0.95 : 0.45}
          strokeWidth={1.4}
          strokeLinecap="square"
          vectorEffect="non-scaling-stroke"
        />
      </g>

      {/* Left target & text: Y */}
      <g
        data-intro-target="Y"
        data-active={leftActive ? 'true' : 'false'}
        aria-label="Yes, I have no name. Only the faceplate can select this response."
        transform={`translate(${leftX}, ${axisY})`}
        pointerEvents="none"
      >
        <circle r={44} fill="transparent" />

        <circle
          r={dwellRadius}
          fill="none"
          stroke={activeAccent}
          strokeWidth={2.8}
          strokeDasharray={circleCircumference}
          strokeDashoffset={hoveredChoice === 'Y' ? 0 : circleCircumference}
          strokeLinecap="round"
          transform="rotate(-90)"
          style={{
            transition:
              hoveredChoice === 'Y'
                ? 'stroke-dashoffset 1000ms linear'
                : 'stroke-dashoffset 160ms ease-out',
          }}
          vectorEffect="non-scaling-stroke"
        />

        <path
          d="M -25 -16 L -25 -25 L -16 -25 M 16 -25 L 25 -25 L 25 -16 M -25 16 L -25 25 L -16 25 M 16 25 L 25 25 L 25 16"
          fill="none"
          stroke={leftColor}
          strokeOpacity={leftOpacity}
          strokeWidth={leftActive ? 2.4 : 1.5}
          vectorEffect="non-scaling-stroke"
        />

        <text
          x={0}
          y={16}
          textAnchor="middle"
          fill={leftColor}
          fillOpacity={leftOpacity}
          fontSize={48}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
        >
          Y
        </text>

        <text
          x={-42}
          y={11}
          textAnchor="end"
          fill={leftColor}
          fillOpacity={leftActive ? 1 : 0.94}
          fontSize={32}
          fontWeight={leftActive ? 700 : 600}
          fontFamily="Bitstream Vera Sans Mono, monospace"
          letterSpacing="0"
        >
          {INTRO_Y_LABEL}
        </text>
      </g>

      {/* Right target & text: N */}
      <g
        data-intro-target="N"
        data-active={rightActive ? 'true' : 'false'}
        aria-label="No, I have a name. Only the faceplate can select this response."
        transform={`translate(${rightX}, ${axisY})`}
        pointerEvents="none"
      >
        <circle r={44} fill="transparent" />

        <circle
          r={dwellRadius}
          fill="none"
          stroke={activeAccent}
          strokeWidth={2.8}
          strokeDasharray={circleCircumference}
          strokeDashoffset={hoveredChoice === 'N' ? 0 : circleCircumference}
          strokeLinecap="round"
          transform="rotate(-90)"
          style={{
            transition:
              hoveredChoice === 'N'
                ? 'stroke-dashoffset 1000ms linear'
                : 'stroke-dashoffset 160ms ease-out',
          }}
          vectorEffect="non-scaling-stroke"
        />

        <path
          d="M -25 -16 L -25 -25 L -16 -25 M 16 -25 L 25 -25 L 25 -16 M -25 16 L -25 25 L -16 25 M 16 25 L 25 25 L 25 16"
          fill="none"
          stroke={rightColor}
          strokeOpacity={rightOpacity}
          strokeWidth={rightActive ? 2.4 : 1.5}
          vectorEffect="non-scaling-stroke"
        />

        <text
          x={0}
          y={16}
          textAnchor="middle"
          fill={rightColor}
          fillOpacity={rightOpacity}
          fontSize={48}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
        >
          N
        </text>

        <text
          x={42}
          y={11}
          textAnchor="start"
          fill={rightColor}
          fillOpacity={rightActive ? 1 : 0.94}
          fontSize={32}
          fontWeight={rightActive ? 700 : 600}
          fontFamily="Bitstream Vera Sans Mono, monospace"
          letterSpacing="0"
        >
          {INTRO_N_LABEL}
        </text>
      </g>
    </g>
  );
};

interface FirstScreenPlanquetteSvgOverlayProps {
  origin: Point2D;
  lipWorld: Point2D;
  handRWorld?: Point2D;
  handLWorld?: Point2D;
  hoveredIndex: number | null;
  cursorWorld: Point2D | null;
  source: 'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL' | null;
  darkMode: boolean;
}

function describeWorldArc(
  cx: number,
  cy: number,
  radius: number,
  startDeg: number,
  endDeg: number
): string {
  const sRad = (startDeg * Math.PI) / 180;
  const eRad = (endDeg * Math.PI) / 180;
  const x1 = cx + radius * Math.sin(sRad);
  const y1 = cy - radius * Math.cos(sRad);
  const x2 = cx + radius * Math.sin(eRad);
  const y2 = cy - radius * Math.cos(eRad);
  return `M ${x1.toFixed(2)} ${y1.toFixed(2)} A ${radius} ${radius} 0 0 1 ${x2.toFixed(2)} ${y2.toFixed(2)}`;
}

export const FirstScreenPlanquetteSvgOverlay: React.FC<FirstScreenPlanquetteSvgOverlayProps> = ({
  origin,
  lipWorld,
  handRWorld,
  handLWorld,
  hoveredIndex,
  cursorWorld,
  source,
  darkMode,
}) => {
  const arc = computePlanquetteArc(origin.x, origin.y);
  const baseInk = darkMode ? '#FAF6FF' : '#16001E';
  const activeAccent = darkMode ? '#6EE7B7' : '#0F766E';
  const ringCircumference = 2 * Math.PI * 22;
  const trackSpan = arc.halfSpanDeg + 2.4;

  return (
    <g data-planquette-ouija-arc="true" pointerEvents="none">
      {/* Subtle focus beacons on faceplate and hands when idle */}
      {!source && (
        <g data-planquette-beacons="true">
          {[handRWorld, handLWorld]
            .filter((pt): pt is Point2D => Boolean(pt))
            .map((pt, idx) => (
              <circle
                key={`pq-beacon-${idx}`}
                cx={pt.x}
                cy={pt.y}
                r={26}
                fill="none"
                stroke={activeAccent}
                strokeWidth={1.6}
                strokeDasharray="4 4"
                className="animate-focus-beacon"
                vectorEffect="non-scaling-stroke"
              />
            ))}
        </g>
      )}

      {/* Classic Ouija-board hairline guide arcs (no tiles) */}
      <path
        d={describeWorldArc(arc.centerX, arc.centerY, arc.radius + 26, -trackSpan, trackSpan)}
        fill="none"
        stroke={baseInk}
        strokeOpacity={darkMode ? 0.24 : 0.2}
        strokeWidth={1.1}
        vectorEffect="non-scaling-stroke"
      />
      <path
        d={describeWorldArc(arc.centerX, arc.centerY, arc.radius - 26, -trackSpan, trackSpan)}
        fill="none"
        stroke={baseInk}
        strokeOpacity={darkMode ? 0.16 : 0.14}
        strokeWidth={0.9}
        strokeDasharray="4 6"
        vectorEffect="non-scaling-stroke"
      />

      {arc.letters.map((letter) => {
        const isHovered = hoveredIndex === letter.index;
        return (
          <g
            key={`ouija-letter-${letter.index}`}
            data-planquette-letter={letter.index}
            data-planquette-char={letter.char}
            data-hovered={isHovered ? 'true' : 'false'}
            transform={`translate(${letter.x.toFixed(2)}, ${letter.y.toFixed(2)}) rotate(${letter.angleDeg.toFixed(2)})${isHovered ? ' scale(1.18)' : ''}`}
          >
            {isHovered && (
              <circle
                key={`arc-dwell-${letter.index}`}
                r={22}
                fill={activeAccent}
                fillOpacity={darkMode ? 0.18 : 0.14}
                stroke={activeAccent}
                strokeWidth={2.3}
                strokeDasharray={ringCircumference}
                strokeLinecap="round"
                transform="rotate(-90)"
                style={{
                  animation: 'planquetteArcRingFill 1000ms linear forwards',
                }}
                vectorEffect="non-scaling-stroke"
              />
            )}
            <text
              x={0}
              y={letter.isSpace ? 9 : 13}
              textAnchor="middle"
              fill={isHovered ? activeAccent : baseInk}
              fillOpacity={isHovered ? 1 : 0.95}
              fontSize={letter.isSpace ? 32 : arc.fontSize}
              fontWeight={700}
              fontFamily="UMTypewriter, Courier New, monospace"
            >
              {letter.label}
            </text>
            {letter.isSpace && (
              <text
                x={0}
                y={25}
                textAnchor="middle"
                fill={isHovered ? activeAccent : baseInk}
                fillOpacity={isHovered ? 0.98 : 0.65}
                fontSize={13}
                fontWeight={700}
                fontFamily="Bitstream Vera Sans Mono, monospace"
                letterSpacing="0.6"
              >
                SPC
              </text>
            )}
          </g>
        );
      })}

      {/* Faceplate sightline + functional world cursor reticle */}
      {cursorWorld && (
        <g>
          {source === 'faceplate' && (
            <line
              x1={lipWorld.x}
              y1={lipWorld.y}
              x2={cursorWorld.x}
              y2={cursorWorld.y}
              stroke={activeAccent}
              strokeOpacity={0.75}
              strokeWidth={1.6}
              strokeDasharray="4 4"
              vectorEffect="non-scaling-stroke"
            />
          )}
          <g
            data-planquette-cursor="true"
            data-planquette-source={source ?? ''}
            transform={`translate(${cursorWorld.x.toFixed(2)}, ${cursorWorld.y.toFixed(2)})`}
          >
            <circle
              r={16}
              fill="none"
              stroke={activeAccent}
              strokeWidth={2}
              strokeOpacity={0.95}
              vectorEffect="non-scaling-stroke"
            />
            <circle r={3.4} fill={activeAccent} />
          </g>
        </g>
      )}
    </g>
  );
};

export interface FirstScreenStageSvgOverlayProps {
  stage: IntroStage;
  origin: Point2D;
  restLip: Point2D;
  currentLip: Point2D;
  handRWorld?: Point2D;
  handLWorld?: Point2D;
  evaluation: FaceplateChoiceEvaluation;
  isDraggingFaceplate: boolean;
  hoveredChoice: IntroChoice | null;
  committedName: string | null;
  planquetteName: string;
  planquetteHoveredIndex: number | null;
  planquetteHoveredChar?: string | null;
  planquetteCursorWorld: Point2D | null;
  planquetteSource: 'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL' | null;
  optimizingStep?: NameOptimizationStep | null;
  darkMode: boolean;
  onSubmitName: (name: string) => void;
  onGreetingSequenceComplete: () => void;
  onNResponseComplete?: () => void;
  onBeginPosing?: () => void;
  onTypingStateChange?: (isTyping: boolean) => void;
}

export const FirstScreenStageSvgOverlay: React.FC<FirstScreenStageSvgOverlayProps> = ({
  stage,
  origin,
  restLip,
  currentLip,
  handRWorld,
  handLWorld,
  evaluation,
  isDraggingFaceplate,
  hoveredChoice,
  committedName,
  planquetteName,
  planquetteHoveredIndex,
  planquetteHoveredChar,
  planquetteCursorWorld,
  planquetteSource,
  optimizingStep,
  darkMode,
  onSubmitName,
  onGreetingSequenceComplete,
  onNResponseComplete,
  onBeginPosing,
  onTypingStateChange,
}) => {
  const [yExclamation] = useState(() => getRandomYExclamation());

  let textToType = '';
  let startDelayMs = 0;
  let targetDurationMs = 900;

  if (stage === 'greeting_1') {
    textToType = INTRO_GREETING_PART_1;
    startDelayMs = 260;
    targetDurationMs = INTRO_LINE_TYPING_MS;
  } else if (stage === 'greeting_2') {
    textToType = INTRO_GREETING_PART_2;
    startDelayMs = 140;
    targetDurationMs = INTRO_LINE_2_TYPING_MS;
  } else if (stage === 'prompt') {
    textToType = INTRO_GREETING_PART_2;
    startDelayMs = 0;
    targetDurationMs = 0;
  } else if (stage === 'n_response') {
    textToType = `${yExclamation} Tell me your name.`;
    startDelayMs = 100;
    targetDurationMs = INTRO_LINE_TYPING_MS;
  } else if (stage === 'input_name') {
    textToType = PLANQUETTE_TITLE;
    startDelayMs = 0;
    targetDurationMs = NAME_PROMPT_TYPING_MS;
  } else if (stage === 'welcomed') {
    textToType = 'Welcome, Bytruvyus.';
    startDelayMs = 0;
    targetDurationMs = WELCOME_TEXT_TYPING_MS;
  }

  const typed = useTimedTyping(textToType, startDelayMs, targetDurationMs);

  useEffect(() => {
    onTypingStateChange?.(typed.isTyping);
  }, [typed.isTyping, onTypingStateChange]);

  useEffect(() => {
    if (stage === 'greeting_1' && typed.isComplete) {
      const t = window.setTimeout(() => {
        onGreetingSequenceComplete();
      }, 550);
      return () => window.clearTimeout(t);
    }
    if (stage === 'greeting_2' && typed.isComplete) {
      const t = window.setTimeout(() => {
        onGreetingSequenceComplete();
      }, 350);
      return () => window.clearTimeout(t);
    }
    if (stage === 'n_response' && typed.isComplete && onNResponseComplete) {
      const t = window.setTimeout(() => {
        onNResponseComplete();
      }, 850);
      return () => window.clearTimeout(t);
    }
    return undefined;
  }, [stage, typed.isComplete, onGreetingSequenceComplete, onNResponseComplete]);

  if (stage === 'complete') return null;

  const baseInk = darkMode ? '#FAF6FF' : '#16001E';
  const accentInk = darkMode ? '#6EE7B7' : '#0F766E';
  const gridSpanHalf = PYXL_PX * 4;

  const helpSurfaceFill = darkMode ? '#14091C' : '#FAF7F0';
  const helpBorderInk = darkMode ? '#D8B4FE' : '#16001E';

  if (stage === 'welcomed') {
    return (
      <g
        data-first-screen-overlay="true"
        data-intro-stage={stage}
        data-welcome-title-screen="true"
        pointerEvents="none"
      >
        {/* Grid-aligned datum ticks resting cleanly on the 2nd box top line (y = 370) without any enclosing box */}
        <path
          d={`M ${origin.x - gridSpanHalf} ${DOUBLE_LINE_TOP_WORLD_Y - 10} V ${DOUBLE_LINE_TOP_WORLD_Y} H ${origin.x + gridSpanHalf} V ${DOUBLE_LINE_TOP_WORLD_Y - 10}`}
          fill="none"
          stroke={baseInk}
          strokeOpacity={darkMode ? 0.42 : 0.34}
          strokeWidth={1.15}
          vectorEffect="non-scaling-stroke"
        />
        <text
          x={origin.x}
          y={DOUBLE_LINE_TOP_WORLD_Y - 16}
          textAnchor="middle"
          fill={baseInk}
          fontSize={74}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
          letterSpacing="2"
          pointerEvents={onBeginPosing ? 'all' : 'none'}
          style={onBeginPosing ? { cursor: 'pointer' } : undefined}
          onClick={
            onBeginPosing
              ? (e) => {
                  e.stopPropagation();
                  onBeginPosing();
                }
              : undefined
          }
        >
          <tspan>{typed.displayed}</tspan>
          {!typed.isComplete && (
            <tspan className="animate-pulse" fillOpacity={0.75}>
              _
            </tspan>
          )}
        </text>
        <g
          data-intro-help-plate="true"
          pointerEvents={onBeginPosing ? 'all' : 'none'}
          style={onBeginPosing ? { cursor: 'pointer' } : undefined}
          onClick={
            onBeginPosing
              ? (e) => {
                  e.stopPropagation();
                  onBeginPosing();
                }
              : undefined
          }
        >
          <rect
            x={origin.x - 420}
            y={DOUBLE_LINE_TOP_WORLD_Y + 18}
            width={840}
            height={42}
            rx={2}
            fill={helpSurfaceFill}
            fillOpacity={0.95}
            stroke={helpBorderInk}
            strokeOpacity={darkMode ? 0.5 : 0.4}
            strokeWidth={1.25}
            vectorEffect="non-scaling-stroke"
          />
          <text
            x={origin.x}
            y={DOUBLE_LINE_TOP_WORLD_Y + 46}
            textAnchor="middle"
            fill={baseInk}
            fontSize={22}
            fontWeight={700}
            fontFamily="Bitstream Vera Sans Mono, monospace"
            letterSpacing="0.4"
          >
            <tspan fill={accentInk}>Guide · </tspan>
            <tspan>Click &quot;Welcome, Bytruvyus.&quot; or drag any joint to begin posing</tspan>
          </text>
        </g>
      </g>
    );
  }

  if (stage === 'optimizing') {
    const step = optimizingStep ?? {
      text: TARGET_OPTIMIZED_NAME,
      activeIndex: TARGET_OPTIMIZED_NAME.length,
      action: 'done' as const,
      keyLabel: '⏎',
      dwellMs: 900,
    };
    const chars = Array.from(step.text);
    const activeIdx = step.activeIndex;
    const action = step.action;
    const keyLabel = step.keyLabel;
    const isDone = action === 'done';
    const caretPos =
      action === 'backspace'
        ? activeIdx
        : action === 'type' || action === 'morph'
        ? activeIdx + 1
        : -1;
    const slotW = 44;
    const rowWidth = Math.max(slotW, chars.length * slotW);
    const startX = origin.x - rowWidth / 2 + slotW / 2;
    const baselineY = 334;
    const actionLabel =
      action === 'twist'
        ? 'cube twist'
        : action === 'backspace'
        ? 'correcting'
        : action === 'morph'
        ? 'similar shift'
        : action === 'done'
        ? 'locked'
        : 'typing';

    return (
      <g
        data-first-screen-overlay="true"
        data-intro-stage="optimizing"
        data-optimizing-step={action}
        pointerEvents="none"
      >
        <text
          x={origin.x}
          y={264}
          textAnchor="middle"
          fill="#EF4444"
          fontSize={34}
          fontWeight={700}
          fontFamily="Bitstream Vera Sans Mono, monospace"
          letterSpacing="3.4"
          className="animate-optimizing-red"
          data-optimizing-banner="true"
        >
          {OPTIMIZING_NAME_BANNER}
        </text>

        <g data-optimizing-text="true">
          {chars.map((ch, idx) => {
            const cx = startX + idx * slotW;
            const isEditedChar = !isDone && idx === activeIdx;
            const slotFill = isEditedChar
              ? action === 'twist'
                ? '#F59E0B'
                : '#EF4444'
              : isDone
              ? accentInk
              : baseInk;
            return (
              <g key={`opt-slot-${idx}`} transform={`translate(${cx.toFixed(1)}, ${baselineY})`}>
                <text
                  x={0}
                  y={0}
                  textAnchor="middle"
                  fill={slotFill}
                  fontSize={66}
                  fontWeight={700}
                  fontFamily="UMTypewriter, Courier New, monospace"
                >
                  {ch === ' ' ? '␣' : ch}
                </text>
                {isEditedChar && (
                  <line
                    x1={-15}
                    y1={8}
                    x2={15}
                    y2={8}
                    stroke={slotFill}
                    strokeWidth={3.2}
                    vectorEffect="non-scaling-stroke"
                  />
                )}
              </g>
            );
          })}

          {!isDone && caretPos >= 0 && (
            <rect
              x={startX - slotW / 2 + Math.min(chars.length, caretPos) * slotW - 2}
              y={baselineY - 50}
              width={4}
              height={56}
              fill="#EF4444"
              className="animate-pulse"
            />
          )}
        </g>

        {keyLabel && (
          <text
            x={origin.x}
            y={372}
            textAnchor="middle"
            fill={isDone ? accentInk : '#EF4444'}
            fillOpacity={0.94}
            fontSize={24}
            fontWeight={700}
            fontFamily="Bitstream Vera Sans Mono, monospace"
            letterSpacing="2"
          >
            [{keyLabel === ' ' ? 'SPC' : keyLabel}] {actionLabel.toUpperCase()}
          </text>
        )}
      </g>
    );
  }

  if (stage === 'input_name') {
    const canClaim = planquetteName.trim().length > 0;
    const formattedName = planquetteName ? planquetteName.replace(/ /g, '␣') : '';
    const hoveredDisplay =
      planquetteHoveredChar === ' ' ? '␣' : planquetteHoveredChar ?? null;

    return (
      <g
        data-first-screen-overlay="true"
        data-intro-stage={stage}
        data-planquette-active="true"
      >
        {/* Prominent hairline instruction plate above the planquette title */}
        <g data-intro-help-plate="true" pointerEvents="none">
          <rect
            x={origin.x - 455}
            y={152}
            width={910}
            height={44}
            rx={2}
            fill={helpSurfaceFill}
            fillOpacity={0.95}
            stroke={helpBorderInk}
            strokeOpacity={darkMode ? 0.52 : 0.42}
            strokeWidth={1.25}
            vectorEffect="non-scaling-stroke"
          />
          <text
            x={origin.x}
            y={181}
            textAnchor="middle"
            fill={baseInk}
            fontSize={21}
            fontWeight={700}
            fontFamily="Bitstream Vera Sans Mono, monospace"
            letterSpacing="0.3"
          >
            <tspan fill={accentInk}>Guide · </tspan>
            <tspan>Drag hands, fingers, or thumbs along the arc · Hold 1s or release · Select Claim</tspan>
          </text>
        </g>

        {/* Title, flashing magenta-red warning, and on-canvas readout strictly above arc */}
        <text
          x={origin.x}
          y={260}
          textAnchor="middle"
          fill={baseInk}
          fontSize={60}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
          letterSpacing="1.6"
          pointerEvents="none"
        >
          {PLANQUETTE_TITLE}
        </text>

        <text
          x={origin.x}
          y={300}
          textAnchor="middle"
          fill="#ff006e"
          fontSize={30}
          fontWeight={700}
          fontFamily="Bitstream Vera Sans Mono, monospace"
          letterSpacing="2.4"
          className="animate-warning-flash"
          pointerEvents="none"
        >
          {PLANQUETTE_WARNING}
        </text>

        {/* On-canvas architectural underline readout */}
        <line
          x1={origin.x - 320}
          y1={350}
          x2={origin.x + 180}
          y2={350}
          stroke={baseInk}
          strokeOpacity={darkMode ? 0.55 : 0.48}
          strokeWidth={1.6}
          vectorEffect="non-scaling-stroke"
          pointerEvents="none"
        />
        <text
          x={origin.x - 70}
          y={342}
          textAnchor="middle"
          fill={baseInk}
          fillOpacity={formattedName ? 0.98 : 0.68}
          fontSize={formattedName ? 42 : 25}
          fontWeight={formattedName ? 700 : 600}
          fontFamily={
            formattedName
              ? 'UMTypewriter, Courier New, monospace'
              : 'Bitstream Vera Sans Mono, monospace'
          }
          letterSpacing={formattedName ? '2.5' : '0.3'}
          pointerEvents="none"
        >
          {formattedName || 'Drag hands, fingers, or thumbs along the arc'}
        </text>

        {hoveredDisplay && (
          <text
            x={origin.x - 344}
            y={344}
            textAnchor="end"
            fill={accentInk}
            fontSize={36}
            fontWeight={700}
            fontFamily="UMTypewriter, Courier New, monospace"
            pointerEvents="none"
          >
            [{hoveredDisplay}]
          </text>
        )}

        {/* 5-second idle commit progress bar on canvas */}
        {canClaim && (
          <rect
            key={`pq-idle-${planquetteName}`}
            data-planquette-countdown="true"
            x={origin.x - 320}
            y={356}
            width={500}
            height={5}
            rx={2.5}
            fill={accentInk}
            fillOpacity={0.88}
            style={{
              transformBox: 'fill-box',
              transformOrigin: 'left center',
              animation: 'planquetteIdleCountdown 5000ms linear forwards',
            }}
            pointerEvents="none"
          />
        )}

        {/* On-canvas Claim trigger (open architectural bracket, no heavy box) */}
        <g
          role="button"
          tabIndex={0}
          aria-disabled={!canClaim}
          data-planquette-claim="true"
          transform={`translate(${origin.x + 270}, 338)`}
          style={{
            cursor: canClaim ? 'pointer' : 'not-allowed',
            opacity: canClaim ? 1 : 0.35,
          }}
          pointerEvents="all"
          onPointerDown={(e) => e.stopPropagation()}
          onClick={(e) => {
            e.stopPropagation();
            if (canClaim) {
              onSubmitName(planquetteName);
            }
          }}
        >
          <rect x={-72} y={-28} width={144} height={50} fill="transparent" />
          <path
            d="M -56 -18 H -66 V 16 H -56 M 56 -18 H 66 V 16 H 56"
            fill="none"
            stroke={canClaim ? accentInk : baseInk}
            strokeWidth={2}
            vectorEffect="non-scaling-stroke"
          />
          <text
            x={0}
            y={8}
            textAnchor="middle"
            fill={canClaim ? accentInk : baseInk}
            fontSize={30}
            fontWeight={700}
            fontFamily="Bitstream Vera Sans Mono, monospace"
            letterSpacing="1.2"
          >
            Claim
          </text>
        </g>

        <FirstScreenPlanquetteSvgOverlay
          origin={origin}
          lipWorld={currentLip}
          handRWorld={handRWorld}
          handLWorld={handLWorld}
          hoveredIndex={planquetteHoveredIndex}
          cursorWorld={planquetteCursorWorld}
          source={planquetteSource}
          darkMode={darkMode}
        />
      </g>
    );
  }

  const activeChoiceCue =
    hoveredChoice === 'Y' || evaluation.choice === 'Y'
      ? 'Targeting Y · Yes, I have no name'
      : hoveredChoice === 'N' || evaluation.choice === 'N'
      ? 'Targeting N · No, I have a name'
      : null;

  const isTwoLineGreeting = stage === 'greeting_2' || stage === 'prompt';
  const greetingLine1 = isTwoLineGreeting ? INTRO_GREETING_LINE_1_SETTLED : '';
  const greetingLine2 =
    stage === 'prompt'
      ? INTRO_GREETING_PART_2
      : stage === 'greeting_2'
      ? typed.displayed
      : '';
  const nSplitIdx = yExclamation.length;
  const nLine1 = stage === 'n_response' ? typed.displayed.slice(0, nSplitIdx) : '';
  const nLine2 = stage === 'n_response' ? typed.displayed.slice(nSplitIdx + 1) : '';

  return (
    <g
      data-first-screen-overlay="true"
      data-intro-stage={stage}
      pointerEvents="none"
    >
      {stage === 'greeting_1' && (
        <text
          x={origin.x}
          y={334}
          textAnchor="middle"
          fill={baseInk}
          fillOpacity={0.97}
          fontSize={92}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
          letterSpacing="1.5"
        >
          <tspan>{typed.displayed}</tspan>
          {!typed.isComplete && (
            <tspan className="animate-pulse" fillOpacity={0.75}>
              _
            </tspan>
          )}
        </text>
      )}

      {isTwoLineGreeting && (
        <text
          x={origin.x}
          y={258}
          textAnchor="middle"
          fill={baseInk}
          fillOpacity={0.97}
          fontSize={64}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
          letterSpacing="1"
        >
          <tspan x={origin.x} dy={0}>
            {greetingLine1}
          </tspan>
          <tspan x={origin.x} dy={62}>
            {greetingLine2}
            {stage === 'greeting_2' && !typed.isComplete && (
              <tspan className="animate-pulse" fillOpacity={0.75}>
                _
              </tspan>
            )}
          </tspan>
        </text>
      )}

      {stage === 'n_response' && (
        <text
          x={origin.x}
          y={278}
          textAnchor="middle"
          fill={baseInk}
          fillOpacity={0.97}
          fontSize={68}
          fontWeight={700}
          fontFamily="UMTypewriter, Courier New, monospace"
          letterSpacing="1"
        >
          <tspan x={origin.x} dy={0}>
            {nLine1}
            {!typed.isComplete && typed.displayed.length <= nSplitIdx && (
              <tspan className="animate-pulse" fillOpacity={0.75}>
                _
              </tspan>
            )}
          </tspan>
          <tspan x={origin.x} dy={72}>
            {nLine2}
            {!typed.isComplete && typed.displayed.length > nSplitIdx && (
              <tspan className="animate-pulse" fillOpacity={0.75}>
                _
              </tspan>
            )}
          </tspan>
        </text>
      )}

      {stage === 'prompt' && (
        <>
          <g data-intro-help-plate="true">
            <rect
              x={origin.x - 360}
              y={338}
              width={720}
              height={68}
              rx={2}
              fill={helpSurfaceFill}
              fillOpacity={0.96}
              stroke={activeChoiceCue ? accentInk : helpBorderInk}
              strokeOpacity={activeChoiceCue ? 0.92 : darkMode ? 0.55 : 0.45}
              strokeWidth={1.35}
              vectorEffect="non-scaling-stroke"
            />
            {activeChoiceCue ? (
              <text
                x={origin.x}
                y={380}
                textAnchor="middle"
                fill={accentInk}
                fontSize={28}
                fontWeight={700}
                fontFamily="Bitstream Vera Sans Mono, monospace"
                letterSpacing="0.5"
              >
                {activeChoiceCue}
              </text>
            ) : (
              <text
                x={origin.x}
                y={366}
                textAnchor="middle"
                fill={baseInk}
                fontSize={24}
                fontWeight={700}
                fontFamily="Bitstream Vera Sans Mono, monospace"
                letterSpacing="0.3"
              >
                <tspan x={origin.x} dy={0}>
                  <tspan fill={accentInk}>Guide · </tspan>
                  <tspan>{INTRO_DRAG_PROMPT_LINE_1}</tspan>
                </tspan>
                <tspan x={origin.x} dy={28} fontSize={22} fontWeight={600} fillOpacity={0.86}>
                  {INTRO_DRAG_PROMPT_LINE_2}
                </tspan>
              </text>
            )}
          </g>
          <FirstScreenSvgOverlay
            restLip={restLip}
            currentLip={currentLip}
            evaluation={evaluation}
            isDraggingFaceplate={isDraggingFaceplate}
            hoveredChoice={hoveredChoice}
            darkMode={darkMode}
          />
        </>
      )}
    </g>
  );
};
