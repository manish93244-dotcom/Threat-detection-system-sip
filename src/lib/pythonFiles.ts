import configPyRaw from '../../threat_detection_system/config.py?raw';
import alertDispatcherPyRaw from '../../threat_detection_system/alert_dispatcher.py?raw';
import detectorEnginePyRaw from '../../threat_detection_system/detector_engine.py?raw';
import dashboardPyRaw from '../../threat_detection_system/dashboard.py?raw';
import { applyConfigToPythonSource, type SystemConfig } from './threatEngine';

export interface PythonProjectFile {
  id: 'config.py' | 'alert_dispatcher.py' | 'detector_engine.py' | 'dashboard.py';
  filename: string;
  role: string;
  summary: string;
  content: string;
}

export const FOLDER_TREE = `threat_detection_system/
├── config.py           # Settings, MPS/CUDA/CPU & routing
├── alert_dispatcher.py # SQLite DB, snapshots & Gmail/TG
├── detector_engine.py  # OpenCV + YOLO/SAHI + HUD engine
├── dashboard.py        # Streamlit command center & video UI
├── models/             # Optional best.pt (else yolo26n.pt)
├── evidence_snapshots/ # Annotated JPEG threat captures
└── incidents.db        # Auto-created SQLite incident log`;

export const TERMINAL_COMMANDS = {
  detectorDefault: 'python detector_engine.py',
  detectorSahi: 'python detector_engine.py --source 0 --zone "Main Plaza - Gate North" --sahi',
  detectorVideo: 'python detector_engine.py --source ./sample_cctv.mp4 --zone "Concourse B"',
  dashboard: 'streamlit run dashboard.py',
  liveGmail: `export DRY_RUN_ALERTS=false
export SMTP_SENDER_EMAIL="your.alerts.account@gmail.com"
export SMTP_APP_PASSWORD="xxxx xxxx xxxx xxxx"
# Instant Gmail test (no webcam required):
python alert_dispatcher.py --threat knife --to your.inbox@gmail.com --live
# Live webcam detection with automated Gmail alerts:
python detector_engine.py --live-alerts`,
};

export function getPythonProjectFiles(activeConfig: SystemConfig): PythonProjectFile[] {
  return [
    {
      id: 'config.py',
      filename: 'config.py',
      role: 'Central Configuration & Department Gmail Directory',
      summary: 'Apple Silicon MPS auto-detection, camera settings, SAHI slice parameters, department routing, and Gmail SMTP settings.',
      content: applyConfigToPythonSource(configPyRaw, activeConfig),
    },
    {
      id: 'alert_dispatcher.py',
      filename: 'alert_dispatcher.py',
      role: 'SQLite Persistence & Gmail / Telegram Alert Router',
      summary: 'WAL-mode SQLite schema, annotated JPEG snapshot saver, automated Gmail SMTP HTML+JPEG alerts per department, and dry-run fallback.',
      content: alertDispatcherPyRaw,
    },
    {
      id: 'detector_engine.py',
      filename: 'detector_engine.py',
      role: 'Real-Time YOLO / SAHI Inference Engine',
      summary: 'Loads models/best.pt or yolo26n.pt, enforces temporal persistence and per-class cooldowns, and draws the tactical HUD.',
      content: detectorEnginePyRaw,
    },
    {
      id: 'dashboard.py',
      filename: 'dashboard.py',
      role: 'Streamlit Command-Center Web Dashboard',
      summary: 'Reads incidents.db live, shows 4 KPI metrics, Gmail dispatch table, evidence gallery, department Gmail directory, and video upload.',
      content: dashboardPyRaw,
    },
  ];
}

export function downloadTextFile(filename: string, content: string, mimeType = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

/**
 * Generates a self-extracting bash script for macOS that creates the entire
 * threat_detection_system/ directory with all 4 production Python files.
 */
export function buildMacSetupScript(files: PythonProjectFile[]): string {
  const blocks = files.map((file) => {
    const marker = `EOF_${file.filename.replace(/[^A-Za-z0-9]/g, '_').toUpperCase()}`;
    return `cat <<'${marker}' > threat_detection_system/${file.filename}\n${file.content.trimEnd()}\n${marker}`;
  });

  return [
    '#!/usr/bin/env bash',
    'set -euo pipefail',
    '',
    'mkdir -p threat_detection_system/models threat_detection_system/evidence_snapshots',
    '',
    ...blocks,
    '',
    'echo "Created threat_detection_system/ with all 4 Python modules."',
    'echo "Next:"',
    'echo "  cd threat_detection_system"',
    'echo "  python detector_engine.py"',
    'echo "  streamlit run dashboard.py"',
  ].join('\n');
}
