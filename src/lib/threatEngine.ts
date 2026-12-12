export type DepartmentName =
  | 'Police & Armed Security'
  | 'Fire & Rescue Brigade'
  | 'Medical & Ambulance Unit'
  | 'Bomb Squad & Control Room'
  | 'Central Security Command';

export type DispatchStatus = 'DRY_RUN' | 'SENT' | 'FAILED';
export type InferenceMode = 'YOLO' | 'SAHI';
export type ComputeDevice = 'MPS' | 'CUDA' | 'CPU';

export interface SystemConfig {
  cameraSource: string;
  cameraZone: string;
  confidenceThreshold: number;
  persistenceFrames: number;
  alertCooldownSeconds: number;
  modelPath: string;
  fallbackModelName: string;
  useSahi: boolean;
  dryRunAlerts: boolean;
  sahiSliceSize: number;
  sahiOverlapRatio: number;
}

export interface BoundingBox {
  x: number; // normalized 0..1
  y: number;
  w: number;
  h: number;
}

export interface FrameDetection {
  id: string;
  label: string;
  confidence: number;
  bbox: BoundingBox;
  isThreat: boolean;
  department: DepartmentName;
}

export interface IncidentRecord {
  id: number;
  timestamp: string;
  cameraZone: string;
  threatType: string;
  confidence: number;
  department: DepartmentName;
  snapshotFilename: string;
  snapshotDataUrl?: string;
  dispatchStatus: DispatchStatus;
  inferenceMode: InferenceMode;
  device: ComputeDevice;
}

export interface IncidentFilters {
  department: string;
  threatType: string;
  cameraZone: string;
  minConfidence: number;
  searchQuery: string;
}

export interface DashboardKpis {
  totalThreats: number;
  activeZones: number;
  mostFrequentThreat: string;
  departmentsAlerted: number;
}

export interface TrackerState {
  streaks: Record<string, number>;
  lastAlertMs: Record<string, number>;
}

export interface EvaluationOutcome {
  nextState: TrackerState;
  triggered: Array<{
    threatType: string;
    confidence: number;
    department: DepartmentName;
    streak: number;
  }>;
}

export const DEPARTMENT_ROUTING: Record<string, DepartmentName> = {
  gun: 'Police & Armed Security',
  rifle: 'Police & Armed Security',
  pistol: 'Police & Armed Security',
  knife: 'Police & Armed Security',
  scissors: 'Police & Armed Security',
  fire: 'Fire & Rescue Brigade',
  smoke: 'Fire & Rescue Brigade',
  fallen_person: 'Medical & Ambulance Unit',
  unattended_bag: 'Bomb Squad & Control Room',
};

export const DEPARTMENT_ACCENTS: Record<
  DepartmentName,
  { stroke: string; textClass: string; bgSubtle: string; code: string }
> = {
  'Police & Armed Security': {
    stroke: '#ef4444',
    textClass: 'text-red-700',
    bgSubtle: 'bg-red-50',
    code: 'POL',
  },
  'Fire & Rescue Brigade': {
    stroke: '#f97316',
    textClass: 'text-orange-700',
    bgSubtle: 'bg-orange-50',
    code: 'FIR',
  },
  'Medical & Ambulance Unit': {
    stroke: '#0284c7',
    textClass: 'text-sky-700',
    bgSubtle: 'bg-sky-50',
    code: 'MED',
  },
  'Bomb Squad & Control Room': {
    stroke: '#d97706',
    textClass: 'text-amber-700',
    bgSubtle: 'bg-amber-50',
    code: 'EOD',
  },
  'Central Security Command': {
    stroke: '#64748b',
    textClass: 'text-slate-700',
    bgSubtle: 'bg-slate-100',
    code: 'CMD',
  },
};

export const DEFAULT_CONFIG: SystemConfig = {
  cameraSource: '0',
  cameraZone: 'Main Plaza - Gate North',
  confidenceThreshold: 0.45,
  persistenceFrames: 5,
  alertCooldownSeconds: 30,
  modelPath: 'models/best.pt',
  fallbackModelName: 'yolo26n.pt',
  useSahi: false,
  dryRunAlerts: true,
  sahiSliceSize: 512,
  sahiOverlapRatio: 0.2,
};

export function normalizeThreatLabel(raw: string): string {
  return raw.trim().toLowerCase().replace(/[\s-]+/g, '_');
}

export function isMonitoredThreat(raw: string): boolean {
  return normalizeThreatLabel(raw) in DEPARTMENT_ROUTING;
}

export function resolveDepartment(raw: string): DepartmentName {
  const normalized = normalizeThreatLabel(raw);
  return DEPARTMENT_ROUTING[normalized] ?? 'Central Security Command';
}

export function formatThreatLabel(raw: string): string {
  return normalizeThreatLabel(raw)
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

export function createInitialTrackerState(): TrackerState {
  return {
    streaks: {},
    lastAlertMs: {},
  };
}

/**
 * Mirrors TemporalPersistenceFilter + PerClassCooldownTimer from detector_engine.py.
 * Pure, deterministic state transition for unit testing and live browser simulation.
 */
export function evaluateFrameDetections(
  state: TrackerState,
  detections: FrameDetection[],
  cfg: Pick<SystemConfig, 'confidenceThreshold' | 'persistenceFrames' | 'alertCooldownSeconds'>,
  nowMs: number,
): EvaluationOutcome {
  const maxConfByThreat: Record<string, number> = {};

  for (const det of detections) {
    const normalized = normalizeThreatLabel(det.label);
    if (!isMonitoredThreat(normalized)) continue;
    if (det.confidence < cfg.confidenceThreshold) continue;
    const prev = maxConfByThreat[normalized] ?? 0;
    if (det.confidence > prev) {
      maxConfByThreat[normalized] = det.confidence;
    }
  }

  const nextStreaks: Record<string, number> = {};
  for (const key of Object.keys(state.streaks)) {
    nextStreaks[key] = key in maxConfByThreat ? (state.streaks[key] ?? 0) + 1 : 0;
  }
  for (const key of Object.keys(maxConfByThreat)) {
    if (!(key in nextStreaks)) {
      nextStreaks[key] = 1;
    }
  }

  const nextLastAlertMs: Record<string, number> = { ...state.lastAlertMs };
  const required = Math.max(1, Math.floor(cfg.persistenceFrames));
  const cooldownMs = Math.max(0, cfg.alertCooldownSeconds * 1000);
  const triggered: EvaluationOutcome['triggered'] = [];

  for (const [threatType, confidence] of Object.entries(maxConfByThreat)) {
    const streak = nextStreaks[threatType] ?? 0;
    if (streak < required) continue;

    const lastSent = nextLastAlertMs[threatType];
    const cooldownCleared = lastSent === undefined || nowMs - lastSent >= cooldownMs;
    if (cooldownCleared) {
      nextLastAlertMs[threatType] = nowMs;
      triggered.push({
        threatType,
        confidence,
        department: resolveDepartment(threatType),
        streak,
      });
    }
  }

  return {
    nextState: {
      streaks: nextStreaks,
      lastAlertMs: nextLastAlertMs,
    },
    triggered,
  };
}

export function getCooldownRemainingSec(
  state: TrackerState,
  threatType: string,
  cooldownSeconds: number,
  nowMs: number,
): number {
  const key = normalizeThreatLabel(threatType);
  const last = state.lastAlertMs[key];
  if (last === undefined) return 0;
  const elapsedSec = (nowMs - last) / 1000;
  return Math.max(0, cooldownSeconds - elapsedSec);
}

export function filterIncidents(
  incidents: IncidentRecord[],
  filters: IncidentFilters,
): IncidentRecord[] {
  const query = filters.searchQuery.trim().toLowerCase();
  return incidents.filter((inc) => {
    if (filters.department !== 'ALL' && inc.department !== filters.department) {
      return false;
    }
    if (filters.threatType !== 'ALL' && inc.threatType !== filters.threatType) {
      return false;
    }
    if (filters.cameraZone !== 'ALL' && inc.cameraZone !== filters.cameraZone) {
      return false;
    }
    if (inc.confidence < filters.minConfidence) {
      return false;
    }
    if (query) {
      const haystack = `${inc.id} ${inc.threatType} ${inc.department} ${inc.cameraZone} ${inc.dispatchStatus} ${inc.snapshotFilename}`.toLowerCase();
      if (!haystack.includes(query)) return false;
    }
    return true;
  });
}

export function computeKpis(incidents: IncidentRecord[]): DashboardKpis {
  if (incidents.length === 0) {
    return {
      totalThreats: 0,
      activeZones: 0,
      mostFrequentThreat: 'None',
      departmentsAlerted: 0,
    };
  }

  const zones = new Set<string>();
  const depts = new Set<string>();
  const counts = new Map<string, number>();

  for (const inc of incidents) {
    zones.add(inc.cameraZone);
    depts.add(inc.department);
    counts.set(inc.threatType, (counts.get(inc.threatType) ?? 0) + 1);
  }

  let topThreat = incidents[0].threatType;
  let topCount = -1;
  for (const [threat, count] of counts.entries()) {
    if (count > topCount) {
      topCount = count;
      topThreat = threat;
    }
  }

  return {
    totalThreats: incidents.length,
    activeZones: zones.size,
    mostFrequentThreat: formatThreatLabel(topThreat),
    departmentsAlerted: depts.size,
  };
}

export function formatTerminalDispatchLog(inc: IncidentRecord): string {
  const divider = '='.repeat(68);
  const note =
    inc.dispatchStatus === 'DRY_RUN'
      ? 'DRY_RUN_ALERTS=True (logged to SQLite & saved snapshot)'
      : 'Telegram sendPhoto delivered';
  return [
    divider,
    `[DISPATCH ALERT #${inc.id}] STATUS: ${inc.dispatchStatus}`,
    `  Target Department : ${inc.department}`,
    `  Detected Threat   : ${inc.threatType.toUpperCase()} (${(inc.confidence * 100).toFixed(1)}%)`,
    `  Camera Zone       : ${inc.cameraZone}`,
    `  Inference / Device: ${inc.inferenceMode} / ${inc.device}`,
    `  Timestamp (UTC)   : ${inc.timestamp}`,
    `  Evidence Snapshot : evidence_snapshots/${inc.snapshotFilename}`,
    `  Delivery Note     : ${note}`,
    divider,
  ].join('\n');
}

export function applyConfigToPythonSource(baseConfigPy: string, cfg: SystemConfig): string {
  const escapedZone = cfg.cameraZone.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  const escapedSource = cfg.cameraSource.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
  const escapedFallback = cfg.fallbackModelName.replace(/\\/g, '\\\\').replace(/"/g, '\\"');

  return baseConfigPy
    .replace(
      /FALLBACK_MODEL_NAME: str = os\.getenv\("FALLBACK_MODEL_NAME", "[^"]*"\)/,
      `FALLBACK_MODEL_NAME: str = os.getenv("FALLBACK_MODEL_NAME", "${escapedFallback}")`,
    )
    .replace(
      /CAMERA_SOURCE: Union\[int, str\] = _parse_camera_source\(os\.getenv\("CAMERA_SOURCE", "[^"]*"\)\)/,
      `CAMERA_SOURCE: Union[int, str] = _parse_camera_source(os.getenv("CAMERA_SOURCE", "${escapedSource}"))`,
    )
    .replace(
      /CAMERA_ZONE: str = os\.getenv\("CAMERA_ZONE", "[^"]*"\)/,
      `CAMERA_ZONE: str = os.getenv("CAMERA_ZONE", "${escapedZone}")`,
    )
    .replace(
      /CONFIDENCE_THRESHOLD: float = float\(os\.getenv\("CONFIDENCE_THRESHOLD", "[^"]*"\)\)/,
      `CONFIDENCE_THRESHOLD: float = float(os.getenv("CONFIDENCE_THRESHOLD", "${cfg.confidenceThreshold.toFixed(2)}"))`,
    )
    .replace(
      /PERSISTENCE_FRAMES: int = int\(os\.getenv\("PERSISTENCE_FRAMES", "[^"]*"\)\)/,
      `PERSISTENCE_FRAMES: int = int(os.getenv("PERSISTENCE_FRAMES", "${cfg.persistenceFrames}"))`,
    )
    .replace(
      /ALERT_COOLDOWN_SECONDS: int = int\(os\.getenv\("ALERT_COOLDOWN_SECONDS", "[^"]*"\)\)/,
      `ALERT_COOLDOWN_SECONDS: int = int(os.getenv("ALERT_COOLDOWN_SECONDS", "${cfg.alertCooldownSeconds}"))`,
    )
    .replace(
      /USE_SAHI: bool = os\.getenv\("USE_SAHI", "[^"]*"\)/,
      `USE_SAHI: bool = os.getenv("USE_SAHI", "${cfg.useSahi ? 'true' : 'false'}")`,
    )
    .replace(
      /SAHI_SLICE_HEIGHT: int = int\(os\.getenv\("SAHI_SLICE_HEIGHT", "[^"]*"\)\)/,
      `SAHI_SLICE_HEIGHT: int = int(os.getenv("SAHI_SLICE_HEIGHT", "${cfg.sahiSliceSize}"))`,
    )
    .replace(
      /SAHI_SLICE_WIDTH: int = int\(os\.getenv\("SAHI_SLICE_WIDTH", "[^"]*"\)\)/,
      `SAHI_SLICE_WIDTH: int = int(os.getenv("SAHI_SLICE_WIDTH", "${cfg.sahiSliceSize}"))`,
    )
    .replace(
      /DRY_RUN_ALERTS: bool = os\.getenv\("DRY_RUN_ALERTS", "[^"]*"\)/,
      `DRY_RUN_ALERTS: bool = os.getenv("DRY_RUN_ALERTS", "${cfg.dryRunAlerts ? 'true' : 'false'}")`,
    );
}

export const SEED_INCIDENTS: IncidentRecord[] = [
  {
    id: 104,
    timestamp: '2026-12-12 08:24:11 UTC',
    cameraZone: 'Main Plaza - Gate North',
    threatType: 'knife',
    confidence: 0.89,
    department: 'Police & Armed Security',
    snapshotFilename: '20261212_082411_Main_Plaza_Gate_North_knife.jpg',
    dispatchStatus: 'DRY_RUN',
    inferenceMode: 'YOLO',
    device: 'MPS',
  },
  {
    id: 103,
    timestamp: '2026-12-12 08:19:42 UTC',
    cameraZone: 'Concourse B - Escalators',
    threatType: 'unattended_bag',
    confidence: 0.82,
    department: 'Bomb Squad & Control Room',
    snapshotFilename: '20261212_081942_Concourse_B_Escalators_unattended_bag.jpg',
    dispatchStatus: 'DRY_RUN',
    inferenceMode: 'SAHI',
    device: 'MPS',
  },
  {
    id: 102,
    timestamp: '2026-12-12 08:11:05 UTC',
    cameraZone: 'East Transit Platform',
    threatType: 'fallen_person',
    confidence: 0.78,
    department: 'Medical & Ambulance Unit',
    snapshotFilename: '20261212_081105_East_Transit_Platform_fallen_person.jpg',
    dispatchStatus: 'DRY_RUN',
    inferenceMode: 'YOLO',
    device: 'MPS',
  },
  {
    id: 101,
    timestamp: '2026-12-12 07:56:29 UTC',
    cameraZone: 'Atrium Food Court',
    threatType: 'smoke',
    confidence: 0.84,
    department: 'Fire & Rescue Brigade',
    snapshotFilename: '20261212_075629_Atrium_Food_Court_smoke.jpg',
    dispatchStatus: 'DRY_RUN',
    inferenceMode: 'SAHI',
    device: 'MPS',
  },
];
