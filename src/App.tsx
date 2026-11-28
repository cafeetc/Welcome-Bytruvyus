import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Anchor,
  HelpCircle,
  Maximize2,
  Minus,
  Moon,
  Plus,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sun,
  X,
} from 'lucide-react';
import {
  BookStageCanvas,
  DragEndReleaseInfo,
  ProjectionTelemetry,
} from './components/BookStageCanvas';
import {
  FirstScreenStageSvgOverlay,
  IntroStage,
} from './components/FirstScreenIntro';
import { JOINT_SPEC_MAP } from './data/digitalRig';
import {
  DEFAULT_CANVAS_ORIGIN,
  PoseEngineSnapshot,
  createPoseEngine,
} from './engine/PoseEngine';
import { GridConfig, PageId } from './types/canvas';
import { ArmatureState, JointId, Point2D, RigSystemsConfig } from './types/rig';
import {
  DEFAULT_POSE_TRANSITION_MS,
  DEFAULT_TOGGLE_TRANSITION_MS,
  ELASTI_HOSE_TRANSITION_MS,
  TransitionEasing,
  computePoseTransitionFrame,
  createPosePreset,
  hasArmaturePoseDelta,
  solveFaceplateLookIK,
} from './utils/kinematics';
import {
  SIM_FRAMES_PER_PROJECTED,
  SIM_FRAME_MS,
  EnergyBurstVisualFrame,
  PoseFrame60,
  computeBurstSequenceDurationMs,
  computeEnergyBurstVisualFrame,
  computePoseEnergy,
  evaluateBurstCorrectionFrame,
  selectStrongestPoseFromWindow,
} from './utils/frameProjection';
import {
  INTRO_FACEPLATE_THRESHOLD_PX,
  IntroChoice,
  NameOptimizationStep,
  PLANQUETTE_IDLE_COMMIT_MS,
  TARGET_OPTIMIZED_NAME,
  buildNameOptimizationSteps,
  canEnterNameArc,
  canSelectIntroChoice,
  computeIntroCamera,
  computeWelcomeCamera,
  computePlanquetteArc,
  computePlanquetteCamera,
  evaluateFaceplateChoice,
  getIntroTargetPoints,
  hitTestPlanquetteArc,
  resolveFaceplateTargetChoice,
  WELCOME_TRANSITION_MS,
} from './utils/introFraming';
import {
  PYXL_PX,
  computeSymmetricalCenterPan,
  computeSymmetricalFitZoom,
  formatSignedNum,
} from './utils/proportions';

const INITIAL_PAGE: PageId = 'page-22';

const DEFAULT_GRID: GridConfig = {
  showSubpyxl: true,
  showPyxl: true,
  showMegapyxl: true,
  showVitruvianGuide: true,
  showWorkingSquare: true,
  showEightHeadGuide: true,
};

const SOLVER_ORDER: readonly RigSystemsConfig['solver'][] = [
  'analytical',
  'fabrik',
  'ccd',
];

const SOLVER_LABELS: Record<RigSystemsConfig['solver'], string> = {
  analytical: 'Analytical',
  fabrik: 'FABRIK',
  ccd: 'CCD',
};

export default function App() {
  const [pageId] = useState<PageId>(INITIAL_PAGE);
  const [darkMode, setDarkMode] = useState(false);
  const [viewportSize, setViewportSize] = useState({ width: 1440, height: 780 });
  const viewportSizeRef = useRef(viewportSize);
  viewportSizeRef.current = viewportSize;

  const cursorXRef = useRef<HTMLSpanElement | null>(null);
  const cursorYRef = useRef<HTMLSpanElement | null>(null);

  const engineRef = useRef<ReturnType<typeof createPoseEngine> | null>(null);
  if (!engineRef.current) {
    engineRef.current = createPoseEngine({ canvasOrigin: DEFAULT_CANVAS_ORIGIN });
  }
  const engine = engineRef.current;

  const restLipRef = useRef<{ x: number; y: number } | null>(null);
  if (!restLipRef.current) {
    const initialLip = engine.getJoint('lip');
    restLipRef.current = { x: initialLip.x, y: initialLip.y };
  }
  const restLip = restLipRef.current;

  const [snapshot, setSnapshot] = useState<PoseEngineSnapshot>(() =>
    engine.getSnapshot()
  );
  const [selectedJointId, setSelectedJointId] = useState<JointId>('lip');
  const [isPoseTransitioning, setIsPoseTransitioning] = useState(false);

  const [initialAutostart] = useState(() =>
    typeof window !== 'undefined' &&
    new URLSearchParams(window.location.search).get('autostart') === '1'
  );
  const [introStage, setIntroStage] = useState<IntroStage>(() =>
    initialAutostart ? 'complete' : 'greeting_1'
  );
  const introStageRef = useRef<IntroStage>(introStage);
  introStageRef.current = introStage;
  const [showHelp, setShowHelp] = useState(false);
  const [showQuickGuide, setShowQuickGuide] = useState(true);
  const [isDraggingFaceplate, setIsDraggingFaceplate] = useState(false);
  const isDraggingFaceplateRef = useRef(false);
  const isDraggingFingerPromptRef = useRef(false);
  const lastFingerWorldPromptRef = useRef<Point2D | null>(null);
  const [hoveredChoice, setHoveredChoice] = useState<IntroChoice | null>(null);
  const hoveredChoiceRef = useRef<IntroChoice | null>(null);
  const faceplateDragWorldRef = useRef<{ pointer: Point2D; target: Point2D } | null>(null);
  const hoverDwellTimerRef = useRef<number | null>(null);
  const nResponseFallbackTimerRef = useRef<number | null>(null);
  const [pyrsonName, setPyrsonName] = useState<string | null>(() =>
    initialAutostart ? 'Bytruvyus' : null
  );
  const [optimizingStep, setOptimizingStep] = useState<NameOptimizationStep | null>(null);
  const welcomeTimerRef = useRef<number | null>(null);
  const welcomeCameraFrameRef = useRef<number | null>(null);
  const introTimersRef = useRef<number[]>([]);

  const [planquetteName, setPlanquetteName] = useState('');
  const [planquetteHoveredIndex, setPlanquetteHoveredIndex] = useState<number | null>(null);
  const [planquetteHoveredChar, setPlanquetteHoveredChar] = useState<string | null>(null);
  const planquetteHoveredIndexRef = useRef<number | null>(null);
  const planquetteHoveredCharRef = useRef<string | null>(null);
  const planquetteDwellTimerRef = useRef<number | null>(null);
  const planquetteIdleCommitTimerRef = useRef<number | null>(null);
  const dwellCommittedTileIdxRef = useRef<number | null>(null);
  const [planquetteSource, setPlanquetteSource] = useState<
    'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL' | null
  >(
    null
  );
  const [planquetteCursorWorld, setPlanquetteCursorWorld] = useState<Point2D | null>(null);

  const [camera, setCamera] = useState(() => {
    if (initialAutostart) {
      const fitZoom = computeSymmetricalFitZoom(1440, 780);
      return {
        zoom: fitZoom,
        pan: computeSymmetricalCenterPan(
          1440,
          780,
          DEFAULT_CANVAS_ORIGIN.x,
          DEFAULT_CANVAS_ORIGIN.y,
          fitZoom
        ),
        userEdited: false,
      };
    }
    const introCam = computeIntroCamera(1440, 780, DEFAULT_CANVAS_ORIGIN);
    return {
      zoom: introCam.zoom,
      pan: introCam.pan,
      userEdited: false,
    };
  });
  const cameraRef = useRef(camera);
  cameraRef.current = camera;

  const [energyBurstVisual, setEnergyBurstVisual] = useState<EnergyBurstVisualFrame | null>(null);
  const [transitionTelemetry, setTransitionTelemetry] = useState<ProjectionTelemetry | null>(null);
  const historyRef = useRef<ArmatureState[]>([]);
  const transitionRef = useRef<{
    from: ArmatureState;
    to: ArmatureState;
    startMs: number;
    durationMs: number;
    targetPreset: 'tpose' | null;
    easing: TransitionEasing;
    burst?: { energy: number; centroid: Point2D };
    totalSimSteps: number;
    processedSimSteps: number;
    projectedCount: number;
    lastProjectedOffset: number;
    lastProjectedArmature: ArmatureState;
    windowFrames: PoseFrame60[];
    rafId: number;
  } | null>(null);

  useEffect(() => {
    return engine.subscribe((next) => {
      setSnapshot(next);
    });
  }, [engine]);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', darkMode);
  }, [darkMode]);

  const cancelPoseTransition = useCallback(() => {
    if (transitionRef.current) {
      cancelAnimationFrame(transitionRef.current.rafId);
      transitionRef.current = null;
      setIsPoseTransitioning(false);
    }
    setEnergyBurstVisual(null);
    setTransitionTelemetry(null);
  }, []);

  useEffect(() => {
    return () => {
      cancelPoseTransition();
      if (welcomeCameraFrameRef.current !== null) {
        cancelAnimationFrame(welcomeCameraFrameRef.current);
        welcomeCameraFrameRef.current = null;
      }
      if (hoverDwellTimerRef.current !== null) {
        window.clearTimeout(hoverDwellTimerRef.current);
      }
      if (nResponseFallbackTimerRef.current !== null) {
        window.clearTimeout(nResponseFallbackTimerRef.current);
      }
      if (planquetteDwellTimerRef.current !== null) {
        window.clearTimeout(planquetteDwellTimerRef.current);
      }
      if (planquetteIdleCommitTimerRef.current !== null) {
        window.clearTimeout(planquetteIdleCommitTimerRef.current);
      }
      if (welcomeTimerRef.current !== null) {
        window.clearTimeout(welcomeTimerRef.current);
      }
      for (const id of introTimersRef.current) {
        window.clearTimeout(id);
      }
    };
  }, [cancelPoseTransition]);

  const handleCursorMove = useCallback(
    (coords: { x: number; y: number } | null) => {
      if (cursorXRef.current) {
        cursorXRef.current.textContent = coords
          ? `${formatSignedNum(coords.x / PYXL_PX)} pyx`
          : '+0.00 pyx';
      }
      if (cursorYRef.current) {
        cursorYRef.current.textContent = coords
          ? `${formatSignedNum(coords.y / PYXL_PX)} pyx`
          : '+0.00 pyx';
      }
    },
    []
  );

  const handleViewportResize = useCallback(
    (nextSize: { width: number; height: number }) => {
      const prevSize = viewportSizeRef.current;
      if (prevSize.width === nextSize.width && prevSize.height === nextSize.height) {
        return;
      }
      viewportSizeRef.current = nextSize;
      setViewportSize(nextSize);
      if (
        introStageRef.current === 'welcomed' &&
        welcomeCameraFrameRef.current !== null
      ) {
        cancelAnimationFrame(welcomeCameraFrameRef.current);
        welcomeCameraFrameRef.current = null;
      }
      setCamera((prev) => {
        if (!prev.userEdited) {
          if (introStageRef.current === 'input_name') {
            const planCam = computePlanquetteCamera(
              nextSize.width,
              nextSize.height,
              DEFAULT_CANVAS_ORIGIN.x,
              DEFAULT_CANVAS_ORIGIN.y
            );
            return {
              zoom: planCam.zoom,
              pan: planCam.pan,
              userEdited: false,
            };
          }
          if (introStageRef.current === 'welcomed') {
            const welcomeCam = computeWelcomeCamera(
              nextSize.width,
              nextSize.height,
              DEFAULT_CANVAS_ORIGIN
            );
            return { zoom: welcomeCam.zoom, pan: welcomeCam.pan, userEdited: false };
          }
          if (
            introStageRef.current === 'greeting_1' ||
            introStageRef.current === 'greeting_2' ||
            introStageRef.current === 'prompt' ||
            introStageRef.current === 'n_response'
          ) {
            const introCam = computeIntroCamera(
              nextSize.width,
              nextSize.height,
              DEFAULT_CANVAS_ORIGIN
            );
            return {
              zoom: introCam.zoom,
              pan: introCam.pan,
              userEdited: false,
            };
          }
          const nextZoom = computeSymmetricalFitZoom(nextSize.width, nextSize.height);
          return {
            zoom: nextZoom,
            pan: computeSymmetricalCenterPan(
              nextSize.width,
              nextSize.height,
              DEFAULT_CANVAS_ORIGIN.x,
              DEFAULT_CANVAS_ORIGIN.y,
              nextZoom
            ),
            userEdited: false,
          };
        }
        return {
          ...prev,
          pan: {
            x: prev.pan.x + (nextSize.width - prevSize.width) / 2,
            y: prev.pan.y + (nextSize.height - prevSize.height) / 2,
          },
        };
      });
    },
    []
  );

  const fitSymmetricalView = useCallback((size = viewportSizeRef.current) => {
    const nextZoom = computeSymmetricalFitZoom(size.width, size.height);
    const nextPan = computeSymmetricalCenterPan(
      size.width,
      size.height,
      DEFAULT_CANVAS_ORIGIN.x,
      DEFAULT_CANVAS_ORIGIN.y,
      nextZoom
    );
    setCamera({ zoom: nextZoom, pan: nextPan, userEdited: false });
  }, []);

  const handleZoomChange = useCallback((nextZoom: number) => {
    setCamera((prev) => ({ ...prev, zoom: nextZoom, userEdited: true }));
  }, []);

  const handlePanChange = useCallback((nextPan: { x: number; y: number }) => {
    setCamera((prev) => ({ ...prev, pan: nextPan, userEdited: true }));
  }, []);

  const handleZoomStep = useCallback((factor: number) => {
    const size = viewportSizeRef.current;
    setCamera((prev) => {
      const minZoom = computeSymmetricalFitZoom(size.width, size.height);
      const nextZoom = Math.max(minZoom, Math.min(2.4, prev.zoom * factor));
      const cx = size.width / 2;
      const cy = size.height / 2;
      const worldX = (cx - prev.pan.x) / prev.zoom;
      const worldY = (cy - prev.pan.y) / prev.zoom;
      return {
        zoom: nextZoom,
        pan: {
          x: cx - worldX * nextZoom,
          y: cy - worldY * nextZoom,
        },
        userEdited: true,
      };
    });
  }, []);

  const handleSetExactZoom = useCallback((targetZoom: number) => {
    const size = viewportSizeRef.current;
    const minZoom = computeSymmetricalFitZoom(size.width, size.height);
    const nextZoom = Math.max(minZoom, Math.min(2.4, targetZoom));
    setCamera({
      zoom: nextZoom,
      pan: computeSymmetricalCenterPan(
        size.width,
        size.height,
        DEFAULT_CANVAS_ORIGIN.x,
        DEFAULT_CANVAS_ORIGIN.y,
        nextZoom
      ),
      userEdited: true,
    });
  }, []);

  const commitPoseHistory = useCallback(() => {
    const current = transitionRef.current
      ? transitionRef.current.to
      : engine.getArmature();
    historyRef.current = [...historyRef.current.slice(-24), structuredClone(current)];
  }, [engine]);

  const animateArmatureTo = useCallback(
    (
      targetArmature: ArmatureState,
      durationMs: number = DEFAULT_POSE_TRANSITION_MS,
      targetPreset: 'tpose' | null = null,
      easing: TransitionEasing = 'smooth',
      burstConfig?: { energy: number; centroid: Point2D }
    ) => {
      const fromArmature = engine.getArmature();
      if (durationMs <= 0 || (!burstConfig && !hasArmaturePoseDelta(fromArmature, targetArmature))) {
        cancelPoseTransition();
        if (targetPreset === 'tpose') {
          engine.resetToTPose({ preserveConstraints: true });
        } else {
          engine.setArmature(targetArmature, targetPreset);
        }
        return;
      }

      cancelPoseTransition();
      setIsPoseTransitioning(true);

      const totalSimSteps = Math.max(2, Math.round(durationMs / SIM_FRAME_MS));
      const transition = {
        from: fromArmature,
        to: targetArmature,
        startMs: performance.now(),
        durationMs,
        targetPreset,
        easing,
        burst: burstConfig,
        totalSimSteps,
        processedSimSteps: 0,
        projectedCount: 0,
        lastProjectedOffset: 0,
        lastProjectedArmature: fromArmature,
        windowFrames: [] as PoseFrame60[],
        rafId: 0,
      };
      transitionRef.current = transition;
      if (burstConfig) {
        setEnergyBurstVisual(
          computeEnergyBurstVisualFrame(0.01, burstConfig.energy, burstConfig.centroid)
        );
      }

      const step = (now: number) => {
        if (transitionRef.current !== transition) return;
        const elapsedMs = Math.max(0, now - transition.startMs);
        const progress = Math.min(1, elapsedMs / Math.max(1, transition.durationMs));
        const targetSimStep = Math.min(
          transition.totalSimSteps,
          Math.max(1, Math.floor(elapsedMs / SIM_FRAME_MS) + 1)
        );

        while (transition.processedSimSteps < targetSimStep) {
          transition.processedSimSteps += 1;
          const stepIndex = transition.processedSimSteps;
          const stepProgress = stepIndex / transition.totalSimSteps;
          const simArmature = transition.burst
            ? evaluateBurstCorrectionFrame(
                transition.from,
                transition.to,
                stepProgress,
                transition.burst.energy
              )
            : computePoseTransitionFrame(
                transition.from,
                transition.to,
                stepIndex * SIM_FRAME_MS,
                transition.durationMs,
                transition.easing
              ).armature;

          transition.windowFrames.push({
            simFrameIndex: stepIndex,
            armature: simArmature,
            energy: computePoseEnergy(simArmature).normalized,
            isFinalFrame: stepIndex === transition.totalSimSteps,
          });

          if (transition.windowFrames.length >= SIM_FRAMES_PER_PROJECTED) {
            const bucket = transition.windowFrames.splice(0, SIM_FRAMES_PER_PROJECTED);
            const selection = selectStrongestPoseFromWindow(
              bucket,
              transition.lastProjectedArmature
            );
            transition.projectedCount += 1;
            transition.lastProjectedOffset = selection.sourceOffset;
            transition.lastProjectedArmature = selection.frame.armature;
            engine.setArmature(selection.frame.armature, null);
          }
        }

        if (transition.burst) {
          setEnergyBurstVisual(
            computeEnergyBurstVisualFrame(
              progress,
              transition.burst.energy,
              transition.burst.centroid
            )
          );
        }

        setTransitionTelemetry({
          simFrame: transition.processedSimSteps,
          projectedFrame: transition.projectedCount,
          sourceOffset: transition.lastProjectedOffset,
        });

        if (elapsedMs >= transition.durationMs || transition.processedSimSteps >= transition.totalSimSteps) {
          if (transition.windowFrames.length > 0) {
            const remaining = transition.windowFrames.map((f, idx) =>
              idx === transition.windowFrames.length - 1 ? { ...f, isFinalFrame: true } : f
            );
            transition.windowFrames = [];
            const selection = selectStrongestPoseFromWindow(
              remaining,
              transition.lastProjectedArmature
            );
            transition.projectedCount += 1;
            transition.lastProjectedOffset = selection.sourceOffset;
            engine.setArmature(selection.frame.armature, null);
          }
          transitionRef.current = null;
          setIsPoseTransitioning(false);
          setEnergyBurstVisual(null);
          setTransitionTelemetry(null);
          if (transition.targetPreset === 'tpose') {
            engine.resetToTPose({ preserveConstraints: true });
          } else {
            engine.setArmature(transition.to, transition.targetPreset);
          }
        } else {
          transition.rafId = requestAnimationFrame(step);
        }
      };

      transition.rafId = requestAnimationFrame(step);
    },
    [cancelPoseTransition, engine]
  );

  const handleUpdateArmature = useCallback(
    (next: ArmatureState) => {
      cancelPoseTransition();
      engine.setArmature(next, null);
    },
    [cancelPoseTransition, engine]
  );

  const handleAnimateArmature = useCallback(
    (next: ArmatureState, durationMs: number = DEFAULT_TOGGLE_TRANSITION_MS) => {
      animateArmatureTo(next, durationMs, null);
    },
    [animateArmatureTo]
  );

  const handleElastiHoseSnap = useCallback(
    (releaseInfo?: DragEndReleaseInfo) => {
      const canBurst =
        introStageRef.current === 'complete' || introStageRef.current === 'welcomed';
      if (introStageRef.current === 'welcomed') {
        setIntroStage('complete');
      }
      commitPoseHistory();
      const currentArmature = releaseInfo?.armature ?? engine.getArmature();
      const currentComputed = engine.getSnapshot().computedJoints;
      const energyMetrics =
        releaseInfo?.energy ?? computePoseEnergy(currentArmature, currentComputed, 0);

      const target = createPosePreset('tpose', {
        ...currentArmature,
        rootX: DEFAULT_CANVAS_ORIGIN.x,
        rootY: DEFAULT_CANVAS_ORIGIN.y,
        isAnchorPinned: true,
        hipToggleSign: 1,
      });

      if (canBurst && energyMetrics.isHighEnergy) {
        const burstDurationMs = computeBurstSequenceDurationMs(energyMetrics.normalized);
        animateArmatureTo(target, burstDurationMs, 'tpose', 'elastic', {
          energy: energyMetrics.normalized,
          centroid: energyMetrics.centroid,
        });
      } else {
        animateArmatureTo(target, ELASTI_HOSE_TRANSITION_MS, 'tpose', 'elastic');
      }
    },
    [animateArmatureTo, commitPoseHistory, engine]
  );

  const handleResetTPose = useCallback(() => {
    handleElastiHoseSnap();
  }, [handleElastiHoseSnap]);

  const handleUpdateRigSystems = useCallback(
    (patch: Partial<RigSystemsConfig>) => {
      engine.setConstraints(patch);
    },
    [engine]
  );

  const handleCycleSolver = useCallback(() => {
    const current = engine.getConstraints().solver;
    const nextIdx = (SOLVER_ORDER.indexOf(current) + 1) % SOLVER_ORDER.length;
    engine.setConstraints({ solver: SOLVER_ORDER[nextIdx] });
  }, [engine]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.tagName === 'SELECT')
      ) {
        return;
      }
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        const last = historyRef.current[historyRef.current.length - 1];
        if (last) {
          e.preventDefault();
          historyRef.current = historyRef.current.slice(0, -1);
          animateArmatureTo(last, DEFAULT_TOGGLE_TRANSITION_MS, null);
        }
        return;
      }
      if (e.key === 'Escape') {
        setShowHelp(false);
        return;
      }
      if (e.key === '?' && (introStageRef.current === 'welcomed' || introStageRef.current === 'complete')) {
        e.preventDefault();
        setShowHelp((prev) => !prev);
        return;
      }
      if (e.key === 'ArrowLeft' && e.shiftKey) {
        e.preventDefault();
        commitPoseHistory();
        engine.nudgeJointAngle(selectedJointId, -5);
      } else if (e.key === 'ArrowRight' && e.shiftKey) {
        e.preventDefault();
        commitPoseHistory();
        engine.nudgeJointAngle(selectedJointId, 5);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [animateArmatureTo, commitPoseHistory, engine, selectedJointId]);

  const selectedSpec = useMemo(() => JOINT_SPEC_MAP[selectedJointId], [selectedJointId]);
  const { pose, computedJoints, constraints } = snapshot;

  const faceplateEvaluation = useMemo(
    () =>
      evaluateFaceplateChoice(
        computedJoints.lip.x,
        restLip.x,
        INTRO_FACEPLATE_THRESHOLD_PX,
        computedJoints.lip.y,
        restLip.y
      ),
    [computedJoints.lip.x, computedJoints.lip.y, restLip.x, restLip.y]
  );

  const resetRigToNeutralTPose = useCallback(
    (durationMs = DEFAULT_TOGGLE_TRANSITION_MS) => {
      const target = createPosePreset('tpose', {
        ...engine.getArmature(),
        rootX: DEFAULT_CANVAS_ORIGIN.x,
        rootY: DEFAULT_CANVAS_ORIGIN.y,
        isAnchorPinned: true,
        hipToggleSign: 1,
      });
      animateArmatureTo(target, durationMs, 'tpose');
    },
    [animateArmatureTo, engine]
  );

  const clearHoverDwell = useCallback(() => {
    if (hoverDwellTimerRef.current !== null) {
      window.clearTimeout(hoverDwellTimerRef.current);
      hoverDwellTimerRef.current = null;
    }
  }, []);

  const animateWelcomeCamera = useCallback((size = viewportSizeRef.current) => {
    if (welcomeCameraFrameRef.current !== null) {
      cancelAnimationFrame(welcomeCameraFrameRef.current);
    }
    const start = { ...cameraRef.current };
    const target = computeWelcomeCamera(size.width, size.height, DEFAULT_CANVAS_ORIGIN);
    const startMs = performance.now();
    const step = (now: number) => {
      const t = Math.min(1, (now - startMs) / WELCOME_TRANSITION_MS);
      const eased = t * t * (3 - 2 * t);
      setCamera({
        zoom: start.zoom + (target.zoom - start.zoom) * eased,
        pan: {
          x: start.pan.x + (target.pan.x - start.pan.x) * eased,
          y: start.pan.y + (target.pan.y - start.pan.y) * eased,
        },
        userEdited: false,
      });
      if (t < 1) {
        welcomeCameraFrameRef.current = requestAnimationFrame(step);
      } else {
        welcomeCameraFrameRef.current = null;
      }
    };
    welcomeCameraFrameRef.current = requestAnimationFrame(step);
  }, []);

  const clearPlanquetteDwell = useCallback(() => {
    if (planquetteDwellTimerRef.current !== null) {
      window.clearTimeout(planquetteDwellTimerRef.current);
      planquetteDwellTimerRef.current = null;
    }
  }, []);

  const resetPlanquetteTracking = useCallback(() => {
    clearPlanquetteDwell();
    planquetteHoveredIndexRef.current = null;
    planquetteHoveredCharRef.current = null;
    dwellCommittedTileIdxRef.current = null;
    setPlanquetteHoveredIndex(null);
    setPlanquetteHoveredChar(null);
    setPlanquetteCursorWorld(null);
    setPlanquetteSource(null);
  }, [clearPlanquetteDwell]);

  useEffect(() => {
    if (introStage === 'input_name' && !cameraRef.current.userEdited) {
      const planCam = computePlanquetteCamera(
        viewportSizeRef.current.width,
        viewportSizeRef.current.height,
        DEFAULT_CANVAS_ORIGIN.x,
        DEFAULT_CANVAS_ORIGIN.y
      );
      setCamera({
        zoom: planCam.zoom,
        pan: planCam.pan,
        userEdited: false,
      });
    }
  }, [introStage]);

  const handleGreetingSequenceComplete = useCallback(() => {
    if (introStageRef.current === 'greeting_1') {
      setIntroStage('greeting_2');
    } else if (introStageRef.current === 'greeting_2') {
      setIntroStage('prompt');
    }
  }, []);

  const handleNResponseComplete = useCallback(() => {
    if (nResponseFallbackTimerRef.current !== null) {
      window.clearTimeout(nResponseFallbackTimerRef.current);
      nResponseFallbackTimerRef.current = null;
    }
    if (introStageRef.current === 'n_response') {
      setIntroStage('input_name');
    }
  }, []);

  const handleChooseIntroSide = useCallback(
    (choice: IntroChoice) => {
      clearHoverDwell();
      hoveredChoiceRef.current = null;
      faceplateDragWorldRef.current = null;
      setHoveredChoice(null);
      const base = createPosePreset('tpose', {
        ...engine.getArmature(),
        rootX: DEFAULT_CANVAS_ORIGIN.x,
        rootY: DEFAULT_CANVAS_ORIGIN.y,
        isAnchorPinned: true,
        hipToggleSign: 1,
      });
      const { targetY, targetN } = getIntroTargetPoints(restLip);
      const chosenPt = choice === 'Y' ? targetY : targetN;
      const targetX = restLip.x + (chosenPt.x - restLip.x) * 0.82;
      const targetYCoord = restLip.y + (chosenPt.y - restLip.y) * 0.82;
      const looked = solveFaceplateLookIK(
        base,
        targetX,
        targetYCoord,
        DEFAULT_CANVAS_ORIGIN
      );
      animateArmatureTo(looked, DEFAULT_TOGGLE_TRANSITION_MS, null);

      if (choice === 'Y') {
        setIntroStage('n_response');
        if (nResponseFallbackTimerRef.current !== null) {
          window.clearTimeout(nResponseFallbackTimerRef.current);
        }
        nResponseFallbackTimerRef.current = window.setTimeout(() => {
          nResponseFallbackTimerRef.current = null;
          if (introStageRef.current === 'n_response') {
            setIntroStage('input_name');
          }
        }, 3200);
      } else {
        setIntroStage('input_name');
      }
    },
    [animateArmatureTo, clearHoverDwell, engine, restLip]
  );

  const handleHoverChoice = useCallback(
    (choice: IntroChoice | null) => {
      const hasActiveController =
        isDraggingFaceplateRef.current || isDraggingFingerPromptRef.current;
      const gatedChoice =
        hasActiveController && introStageRef.current === 'prompt' ? choice : null;
      if (hoveredChoiceRef.current === gatedChoice) return;
      hoveredChoiceRef.current = gatedChoice;
      setHoveredChoice(gatedChoice);
      clearHoverDwell();
      if (gatedChoice) {
        hoverDwellTimerRef.current = window.setTimeout(() => {
          hoverDwellTimerRef.current = null;
          hoveredChoiceRef.current = null;
          handleChooseIntroSide(gatedChoice);
        }, 1000);
      }
    },
    [clearHoverDwell, handleChooseIntroSide]
  );

  const handleFaceplateDragMove = useCallback(
    (drag: { pointer: Point2D; target: Point2D }) => {
      faceplateDragWorldRef.current = drag;
      if (!isDraggingFaceplateRef.current || introStageRef.current !== 'prompt') {
        if (!isDraggingFingerPromptRef.current) {
          handleHoverChoice(null);
        }
        return;
      }
      const currentLip = engine.getJoint('lip');
      const nextChoice = resolveFaceplateTargetChoice(true, restLip, [
        drag.pointer,
        drag.target,
        currentLip,
      ]);
      handleHoverChoice(nextChoice);
    },
    [engine, handleHoverChoice, restLip]
  );

  const handleFaceplateDragChange = useCallback(
    (isDragging: boolean) => {
      isDraggingFaceplateRef.current = isDragging;
      setIsDraggingFaceplate(isDragging);

      if (isDragging) {
        faceplateDragWorldRef.current = null;
        if (introStageRef.current === 'prompt') {
          const currentLip = engine.getJoint('lip');
          handleHoverChoice(resolveFaceplateTargetChoice(true, restLip, [currentLip]));
        }
        return;
      }

      const lastDrag = faceplateDragWorldRef.current;
      faceplateDragWorldRef.current = null;
      handleHoverChoice(null);

      if (introStageRef.current !== 'prompt') return;

      const currentLip = engine.getJoint('lip');
      const placedChoice = resolveFaceplateTargetChoice(true, restLip, [
        lastDrag?.pointer,
        lastDrag?.target,
        currentLip,
      ]);
      if (placedChoice) {
        handleChooseIntroSide(placedChoice);
      } else {
        handleElastiHoseSnap();
      }
    },
    [engine, handleChooseIntroSide, handleElastiHoseSnap, handleHoverChoice, restLip]
  );

  const handlePlanquetteDragMove = useCallback(
    (info: {
      source: 'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL';
      effectorJointId: 'lip' | 'handR' | 'handL' | 'fingerTipR' | 'fingerTipL';
      effectorWorld: Point2D;
      headWorld?: Point2D;
      lipWorld?: Point2D;
      pointerWorld: Point2D;
      pointerScreen: Point2D;
    }) => {
      // Prompt stage: fingers/hands have zero extended range; effector itself must be on Y or N
      if (
        introStageRef.current === 'prompt' &&
        !canSelectIntroChoice(info.source)
      ) {
        return;
      }
      if (introStageRef.current !== 'input_name') return;
      if (!canEnterNameArc(info.source)) return;

      const arc = computePlanquetteArc(DEFAULT_CANVAS_ORIGIN.x, DEFAULT_CANVAS_ORIGIN.y);

      let functionalCursorWorld: Point2D;
      functionalCursorWorld =
        info.source === 'thumbR' || info.source === 'thumbL'
          ? info.pointerWorld
          : info.effectorWorld;

      setPlanquetteSource(info.source);
      setPlanquetteCursorWorld(functionalCursorWorld);

      const letter = hitTestPlanquetteArc(
        functionalCursorWorld.x,
        functionalCursorWorld.y,
        arc
      );
      const nextIdx = letter ? letter.index : null;
      if (nextIdx !== planquetteHoveredIndexRef.current) {
        clearPlanquetteDwell();
        dwellCommittedTileIdxRef.current = null;
        planquetteHoveredIndexRef.current = nextIdx;
        planquetteHoveredCharRef.current = letter ? letter.char : null;
        setPlanquetteHoveredIndex(nextIdx);
        setPlanquetteHoveredChar(letter ? letter.char : null);

        if (letter) {
          const committedIdx = letter.index;
          const committedChar = letter.char;
          planquetteDwellTimerRef.current = window.setTimeout(() => {
            planquetteDwellTimerRef.current = null;
            if (introStageRef.current !== 'input_name') return;
            if (planquetteHoveredIndexRef.current !== committedIdx) return;
            dwellCommittedTileIdxRef.current = committedIdx;
            setPlanquetteName((prev) => (prev.length < 32 ? prev + committedChar : prev));
          }, 1000);
        }
      }
    },
    [clearPlanquetteDwell, engine, handleHoverChoice, restLip]
  );

  const handlePlanquetteDragChange = useCallback(
    (info: {
      isDragging: boolean;
      source: 'faceplate' | 'handR' | 'handL' | 'thumbR' | 'thumbL' | null;
    }) => {
      if (info.isDragging) {
        if (introStageRef.current === 'input_name') {
          setPlanquetteSource(
            info.source && canEnterNameArc(info.source) ? info.source : null
          );
        }
        return;
      }

      isDraggingFingerPromptRef.current = false;
      lastFingerWorldPromptRef.current = null;

      if (introStageRef.current === 'input_name') {
        const hoveredIdx = planquetteHoveredIndexRef.current;
        const hoveredChar = planquetteHoveredCharRef.current;
        if (
          hoveredIdx !== null &&
          hoveredIdx !== dwellCommittedTileIdxRef.current &&
          hoveredChar !== null
        ) {
          setPlanquetteName((prev) => (prev.length < 32 ? prev + hoveredChar : prev));
        }
      }
      resetPlanquetteTracking();
    },
    [
      handleChooseIntroSide,
      handleElastiHoseSnap,
      handleHoverChoice,
      resetPlanquetteTracking,
      restLip,
    ]
  );

  const handleSubmitPyrsonName = useCallback(
    (rawName: string) => {
      if (planquetteIdleCommitTimerRef.current !== null) {
        window.clearTimeout(planquetteIdleCommitTimerRef.current);
        planquetteIdleCommitTimerRef.current = null;
      }
      resetPlanquetteTracking();
      setPlanquetteName('');
      handleElastiHoseSnap();

      const steps = buildNameOptimizationSteps(rawName, TARGET_OPTIMIZED_NAME);
      setOptimizingStep(steps[0]);
      setIntroStage('optimizing');

      if (!cameraRef.current.userEdited) {
        fitSymmetricalView(viewportSizeRef.current);
      }

      for (const id of introTimersRef.current) {
        window.clearTimeout(id);
      }
      if (welcomeTimerRef.current !== null) {
        window.clearTimeout(welcomeTimerRef.current);
        welcomeTimerRef.current = null;
      }

      const ids: number[] = [];
      let elapsedMs = 0;

      for (let idx = 0; idx < steps.length; idx++) {
        const step = steps[idx];
        if (idx > 0) {
          const triggerAt = elapsedMs;
          ids.push(
            window.setTimeout(() => {
              setOptimizingStep(step);
            }, triggerAt)
          );
        }
        elapsedMs += step.dwellMs;
      }

      ids.push(
        window.setTimeout(() => {
          setOptimizingStep(null);
          setPyrsonName(TARGET_OPTIMIZED_NAME);
          // The welcome screen is a stable pose state, not the endpoint of the
          // preceding elastic animation (which may still be in flight).
          cancelPoseTransition();
          engine.resetToTPose({ preserveConstraints: true });
          setIntroStage('welcomed');
          animateWelcomeCamera(viewportSizeRef.current);
        }, elapsedMs)
      );
      introTimersRef.current = ids;
    },
    [
      cancelPoseTransition,
      engine,
      animateWelcomeCamera,
      handleElastiHoseSnap,
      resetPlanquetteTracking,
    ]
  );

  // Wait until the name is either submitted via Claim or has stayed unchanged for 5 seconds
  useEffect(() => {
    if (planquetteIdleCommitTimerRef.current !== null) {
      window.clearTimeout(planquetteIdleCommitTimerRef.current);
      planquetteIdleCommitTimerRef.current = null;
    }
    if (introStage !== 'input_name' || !planquetteName.trim()) {
      return;
    }
    const pendingName = planquetteName;
    planquetteIdleCommitTimerRef.current = window.setTimeout(() => {
      planquetteIdleCommitTimerRef.current = null;
      if (introStageRef.current === 'input_name' && pendingName.trim()) {
        handleSubmitPyrsonName(pendingName);
      }
    }, PLANQUETTE_IDLE_COMMIT_MS);

    return () => {
      if (planquetteIdleCommitTimerRef.current !== null) {
        window.clearTimeout(planquetteIdleCommitTimerRef.current);
        planquetteIdleCommitTimerRef.current = null;
      }
    };
  }, [introStage, planquetteName, handleSubmitPyrsonName]);

  const showChrome = introStage === 'welcomed' || introStage === 'complete';
  const handleBeginPosing = useCallback(() => {
    setIntroStage('complete');
    fitSymmetricalView(viewportSizeRef.current);
  }, [fitSymmetricalView]);

  return (
    <div className="pose-studio h-[100dvh] w-screen flex flex-col overflow-hidden">
      {/* Top Control Bar — Hidden during initial intro, slides down when welcomed */}
      <header
        data-chrome-visible={showChrome ? 'true' : 'false'}
        aria-hidden={!showChrome}
        className={`studio-header px-3 sm:px-6 border-b flex items-center justify-between gap-2 sm:gap-4 shrink-0 z-20 overflow-hidden transition-all duration-500 ease-out ${
          showChrome
            ? 'h-10 border-b opacity-100 translate-y-0'
            : 'h-0 border-b-0 opacity-0 -translate-y-full pointer-events-none'
        }`}
      >
        <div className="flex items-center gap-2.5 shrink-0 min-w-0">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              fitSymmetricalView();
            }}
            data-testid="link-studio-home"
            aria-label="Fit the Bitruvius posing canvas"
            className="studio-wordmark font-typewriter font-bold text-xs sm:text-base text-[#F4EFF9] whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-[#D8B4FE]"
          >
            <span className="studio-seal" aria-hidden="true"><span>B</span></span>
            <span>BITRUVIUS</span>
          </a>
          {pyrsonName && (
            <span className="font-typewriter text-xs sm:text-sm text-[#D8B4FE] truncate">
              · {pyrsonName}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <span className="hidden lg:flex items-center gap-2 mr-2 font-vera text-[9px] tracking-[0.18em] text-[#9F8EAA]">
            <span className="inline-block h-1.5 w-1.5 rounded-full bg-[#79B98B]" />
            ARCHIVE PLATE / 22
          </span>
          <button
            type="button"
            onClick={handleCycleSolver}
            data-testid="button-cycle-solver"
            title="Cycle IK solver (Analytical · FABRIK · CCD)"
            className="studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border bg-[#1D1026] border-[#EBE0F5]/14 text-[#D9CBE8] hover:text-[#FAF6FF] hover:bg-[#2A1D36] flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>IK: {SOLVER_LABELS[constraints.solver]}</span>
          </button>

          <button
            type="button"
            aria-pressed={constraints.softLimits}
            data-testid="button-toggle-limits"
            onClick={() =>
              handleUpdateRigSystems({ softLimits: !constraints.softLimits })
            }
            title="Toggle anatomical joint angle limits"
            className={`studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              constraints.softLimits
                ? 'bg-[#2C143B] border-[#D8B4FE]/40 text-[#FAF6FF]'
                : 'bg-[#1D1026] border-[#EBE0F5]/14 text-[#B8A9C9] hover:text-[#FAF6FF]'
            }`}
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Limits</span>
          </button>

          <button
            type="button"
            aria-pressed={constraints.floorSnap}
            data-testid="button-toggle-floor-snap"
            onClick={() =>
              handleUpdateRigSystems({ floorSnap: !constraints.floorSnap })
            }
            title="Toggle ground floor snap constraint"
            className={`studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              constraints.floorSnap
                ? 'bg-[#2C143B] border-[#D8B4FE]/40 text-[#FAF6FF]'
                : 'bg-[#1D1026] border-[#EBE0F5]/14 text-[#B8A9C9] hover:text-[#FAF6FF]'
            }`}
          >
            <Anchor className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Floor Snap</span>
          </button>

          <span className="h-4 w-px bg-[#EBE0F5]/14 mx-0.5" aria-hidden="true" />

          <button
            type="button"
            onClick={handleResetTPose}
            data-testid="button-reset-t-pose"
            title="Reset rig to canonical T-Pose"
            className="studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border bg-[#1D1026] border-[#EBE0F5]/20 text-[#EFEAF4] hover:text-white hover:bg-[#2C143B] flex items-center gap-1.5 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>T-Pose</span>
          </button>

          <button
            type="button"
            aria-pressed={darkMode}
            data-testid="button-toggle-lighting"
            onClick={() => setDarkMode((prev) => !prev)}
            title="Toggle Dark Mode"
            className={`studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              darkMode
                ? 'bg-[#FAF6FF] border-white text-[#16001E]'
                : 'bg-[#1D1026] border-[#EBE0F5]/20 text-[#EFEAF4] hover:text-white'
            }`}
          >
            {darkMode ? <Sun className="w-3.5 h-3.5" /> : <Moon className="w-3.5 h-3.5" />}
            <span className="hidden sm:inline">{darkMode ? 'Light' : 'Dark'}</span>
          </button>

          <button
            type="button"
            aria-expanded={showHelp}
            data-testid="button-toggle-help"
            onClick={() => setShowHelp((prev) => !prev)}
            title="Toggle Pose Studio Guide (?)"
            className={`studio-control px-2.5 py-1.5 font-vera text-[10px] font-bold rounded-[2px] border flex items-center gap-1.5 whitespace-nowrap shrink-0 transition-colors cursor-pointer ${
              showHelp
                ? 'bg-[#2C143B] border-[#6EE7B7] text-[#FAF6FF]'
                : 'bg-[#1D1026] border-[#EBE0F5]/20 text-[#EFEAF4] hover:text-white hover:bg-[#2C143B]'
            }`}
          >
            <HelpCircle className="w-3.5 h-3.5 text-[#6EE7B7]" />
            <span>Help</span>
          </button>
        </div>
      </header>

      {/* Primary Interactive Posing Canvas */}
      <main className="flex-1 w-full min-w-0 min-h-0 flex flex-col relative">
        <BookStageCanvas
          pageId={pageId}
          grid={DEFAULT_GRID}
          darkMode={darkMode}
          zoom={camera.zoom}
          pan={camera.pan}
          armature={pose.armature}
          computedJoints={computedJoints}
          selectedJointId={selectedJointId}
          onZoomChange={handleZoomChange}
          onPanChange={handlePanChange}
          onViewportResize={handleViewportResize}
          onCursorMove={handleCursorMove}
          onSelectJoint={setSelectedJointId}
          onUpdateArmature={handleUpdateArmature}
          onAnimateArmature={handleAnimateArmature}
          isPoseTransitioning={isPoseTransitioning}
          onCommitPoseHistory={commitPoseHistory}
          rigSystems={constraints}
          onUpdateRigSystems={handleUpdateRigSystems}
          planquetteReachActive={introStage === 'input_name'}
          onFaceplateDragChange={handleFaceplateDragChange}
          onFaceplateDragMove={handleFaceplateDragMove}
          onPlanquetteDragChange={handlePlanquetteDragChange}
          onPlanquetteDragMove={handlePlanquetteDragMove}
          onDragEnd={handleElastiHoseSnap}
          energyBurstVisual={energyBurstVisual}
          transitionTelemetry={transitionTelemetry}
          suppressHeavyFilter={introStage !== 'complete' || Boolean(energyBurstVisual?.active)}
          worldOverlay={
            introStage !== 'complete' ? (
              <FirstScreenStageSvgOverlay
                stage={introStage}
                origin={DEFAULT_CANVAS_ORIGIN}
                restLip={restLip}
                currentLip={computedJoints.lip}
                handRWorld={computedJoints.handR}
                handLWorld={computedJoints.handL}
                evaluation={faceplateEvaluation}
                isDraggingFaceplate={isDraggingFaceplate}
                hoveredChoice={hoveredChoice}
                committedName={pyrsonName}
                planquetteName={planquetteName}
                planquetteHoveredIndex={planquetteHoveredIndex}
                planquetteHoveredChar={planquetteHoveredChar}
                planquetteCursorWorld={planquetteCursorWorld}
                planquetteSource={planquetteSource}
                optimizingStep={optimizingStep}
                darkMode={darkMode}
                onSubmitName={handleSubmitPyrsonName}
                onGreetingSequenceComplete={handleGreetingSequenceComplete}
                onNResponseComplete={handleNResponseComplete}
                onBeginPosing={handleBeginPosing}
              />
            ) : undefined
          }
        />

        {showChrome && showHelp && (
          <aside
            data-testid="help-panel"
            aria-label="Pose Studio Help"
            className="absolute top-3 right-3 z-30 w-[min(360px,calc(100vw-24px))] rounded-[2px] border border-[#EBE0F5]/30 bg-[#14091C]/95 text-[#FAF6FF] shadow-lg backdrop-blur-sm"
          >
            <div className="px-3.5 py-2.5 border-b border-[#EBE0F5]/18 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <HelpCircle className="w-4 h-4 text-[#6EE7B7] shrink-0" />
                <h2 className="font-typewriter text-sm font-bold text-[#FAF6FF]">
                  Pose Studio Guide
                </h2>
              </div>
              <button
                type="button"
                aria-label="Close help guide"
                data-testid="button-close-help"
                onClick={() => setShowHelp(false)}
                className="p-1 rounded-[2px] text-[#D9CBE8] hover:text-white hover:bg-[#2A1D36] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <dl className="px-3.5 py-3 space-y-2.5 font-vera text-[11.5px] leading-relaxed">
              <div>
                <dt className="font-bold text-[#6EE7B7]">Joints &amp; Limbs</dt>
                <dd className="text-[#E9DFF3]">
                  Drag any green joint dot or limb segment to pose with IK or FK.
                </dd>
              </div>
              <div>
                <dt className="font-bold text-[#6EE7B7]">Faceplate Spotlight</dt>
                <dd className="text-[#E9DFF3]">
                  Hold and drag the faceplate to look; the warm halo absorbs into the faceplate before casting a green beam.
                </dd>
              </div>
              <div>
                <dt className="font-bold text-[#6EE7B7]">Thumb Lock</dt>
                <dd className="text-[#E9DFF3]">
                  Drag a thumb or thumb tip to draw the figure inward toward the lock while the offhand meets the thumb base over six frames.
                </dd>
              </div>
              <div>
                <dt className="font-bold text-[#6EE7B7]">Energy Burst &amp; Projection</dt>
                <dd className="text-[#E9DFF3]">
                  Releasing a high-energy green pose fires an emerald energy burst that snaps back to T-Pose across strongest-pose 12 fps key projection.
                </dd>
              </div>
              <div>
                <dt className="font-bold text-[#6EE7B7]">Limits, Undo &amp; Ground</dt>
                <dd className="text-[#E9DFF3]">
                  Hold Shift while dragging to bypass limits. Press Cmd/Ctrl+Z to undo, or drag the green ground line vertically.
                </dd>
              </div>
            </dl>
          </aside>
        )}

        {introStage === 'complete' && showQuickGuide && !showHelp && (
          <div
            data-testid="quick-help-banner"
            className="absolute bottom-3 left-1/2 -translate-x-1/2 z-20 max-w-[calc(100vw-24px)] rounded-[2px] border border-[#EBE0F5]/30 bg-[#14091C]/92 text-[#FAF6FF] px-3.5 py-2 flex items-center gap-3 shadow-md"
          >
            <span className="font-vera text-[11.5px] text-[#F4EFF9] truncate">
              <strong className="text-[#6EE7B7]">Guide:</strong> Drag joints to pose · Drag faceplate for spotlight · Drag thumbs for thumb lock · Shift bypasses limits
            </span>
            <button
              type="button"
              onClick={() => setShowHelp(true)}
              className="font-vera text-[11px] font-bold text-[#6EE7B7] hover:underline whitespace-nowrap shrink-0 cursor-pointer"
            >
              Full guide
            </button>
            <button
              type="button"
              aria-label="Dismiss quick guide"
              onClick={() => setShowQuickGuide(false)}
              className="p-0.5 text-[#D9CBE8] hover:text-white cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}
      </main>

      {/* Bottom Coordinate & Camera Bar — Hidden during initial intro, slides in when welcomed */}
      <footer
        data-chrome-visible={showChrome ? 'true' : 'false'}
        aria-hidden={!showChrome}
        className={`studio-footer px-3 sm:px-6 border-t flex items-center justify-between gap-2 sm:gap-4 shrink-0 z-20 text-[11px] overflow-hidden transition-all duration-500 ease-out ${
          showChrome
            ? 'h-9 border-t opacity-100 translate-y-0'
            : 'h-0 border-t-0 opacity-0 translate-y-full pointer-events-none'
        }`}
      >
        <div className="flex items-center gap-3 min-w-0 overflow-hidden whitespace-nowrap font-vera tabular-nums">
          <span data-testid="text-cursor-x">
            <span className="text-[#9E8EB3] mr-1">X</span>
            <span ref={cursorXRef} className="font-typewriter font-bold text-[#FAF6FF]">
              +0.00 pyx
            </span>
          </span>
          <span data-testid="text-cursor-y">
            <span className="text-[#9E8EB3] mr-1">Y</span>
            <span ref={cursorYRef} className="font-typewriter font-bold text-[#FAF6FF]">
              +0.00 pyx
            </span>
          </span>
          <span className="hidden sm:inline text-[#9E8EB3]">·</span>
          <span data-testid="text-selected-joint" className="hidden sm:inline text-[#C8B2E0]">
            {selectedSpec ? `${selectedSpec.label} (${selectedSpec.shortCode})` : selectedJointId}
          </span>
        </div>

        <div className="flex items-center gap-1 shrink-0 tabular-nums">
          <button
            type="button"
            onClick={() => handleZoomStep(0.85)}
            data-testid="button-zoom-out"
            aria-label="Zoom out"
            title="Zoom out"
            className="p-1.5 text-[#E6DCF0] hover:bg-[#2A1D36] rounded-[2px] cursor-pointer"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => handleSetExactZoom(1.0)}
            data-testid="button-zoom-exact"
            title="Set 100% scale"
            className="px-2 py-0.5 font-typewriter font-bold text-[11px] text-[#FAF6FF] hover:bg-[#2A1D36] rounded-[2px] cursor-pointer min-w-[48px] text-center whitespace-nowrap"
          >
            {(camera.zoom * 100).toFixed(0)}%
          </button>
          <button
            type="button"
            onClick={() => handleZoomStep(1.18)}
            data-testid="button-zoom-in"
            aria-label="Zoom in"
            title="Zoom in"
            className="p-1.5 text-[#E6DCF0] hover:bg-[#2A1D36] rounded-[2px] cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => fitSymmetricalView()}
            data-testid="button-fit-canvas"
            title="Fit symmetrically to window"
            className="px-2 py-0.5 font-vera font-bold text-[10.5px] text-[#D8B4FE] hover:bg-[#2A1D36] rounded-[2px] flex items-center gap-1 cursor-pointer whitespace-nowrap"
          >
            <Maximize2 className="w-3 h-3" />
            <span>Fit</span>
          </button>
        </div>
      </footer>
    </div>
  );
}
