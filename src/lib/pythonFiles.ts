import configPyRaw from '../../threat_detection_system/config.py?raw';
import alertDispatcherPyRaw from '../../threat_detection_system/alert_dispatcher.py?raw';
import detectorEnginePyRaw from '../../threat_detection_system/detector_engine.py?raw';
import dashboardPyRaw from '../../threat_detection_system/dashboard.py?raw';
import trainThreatModelPyRaw from '../../threat_detection_system/train_threat_model.py?raw';
import { applyConfigToPythonSource, type SystemConfig } from './threatEngine';

export interface PythonProjectFile {
  id: 'config.py' | 'alert_dispatcher.py' | 'detector_engine.py' | 'dashboard.py' | 'train_threat_model.py';
  filename: string;
  role: string;
  summary: string;
  content: string;
}

export const FOLDER_TREE = `threat_detection_system/
├── config.py             # MPS/CUDA/CPU, YOLO-World & Gmail routing
├── alert_dispatcher.py   # SQLite DB, snapshots & Gmail/Telegram
├── detector_engine.py    # YOLO-World / Custom YOLO + distractor filter
├── dashboard.py          # Streamlit command center & video UI
├── train_threat_model.py # 2-stage MPS trainer & hard-negative collector
├── models/               # Custom trained best.pt (auto-loaded)
├── evidence_snapshots/   # Annotated JPEG threat captures
└── incidents.db          # Auto-created SQLite incident log`;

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
  advancedModel: `# 1. Enable YOLO-World v2 (detects knife, gun, fire, smoke & ignores glasses immediately):
pip install git+https://github.com/ultralytics/CLIP.git
python detector_engine.py

# 2. Custom-train an advanced model on Apple Silicon MPS (auto-deploys to models/best.pt):
python train_threat_model.py --init-dataset
python train_threat_model.py --collect-negatives --count 40
python train_threat_model.py --train --base-model yolo11m.pt --epochs 80`,
};

export function getPythonProjectFiles(activeConfig: SystemConfig): PythonProjectFile[] {
  return [
    {
      id: 'config.py',
      filename: 'config.py',
      role: 'Central Config, Open-Vocab Prompts & Gmail Directory',
      summary: 'Apple Silicon MPS detection, YOLO-World v2 threat/distractor prompts, per-class confidence thresholds, and Gmail SMTP settings.',
      content: applyConfigToPythonSource(configPyRaw, activeConfig),
    },
    {
      id: 'alert_dispatcher.py',
      filename: 'alert_dispatcher.py',
      role: 'SQLite Persistence & Gmail / Telegram Alert Router',
      summary: 'WAL-mode SQLite schema, annotated JPEG snapshot saver, automated Gmail SMTP HTML+JPEG alerts per department, and CLI self-test.',
      content: alertDispatcherPyRaw,
    },
    {
      id: 'detector_engine.py',
      filename: 'detector_engine.py',
      role: 'YOLO-World / Custom YOLO Inference & False-Positive Filter',
      summary: '3-tier loader (best.pt -> YOLO-World v2 -> yolo26m.pt), IoU distractor suppression (glasses/phones), persistence, cooldown, and HUD.',
      content: detectorEnginePyRaw,
    },
    {
      id: 'dashboard.py',
      filename: 'dashboard.py',
      role: 'Streamlit Command-Center Web Dashboard',
      summary: 'Reads incidents.db live, shows 4 KPI metrics, Gmail dispatch table, evidence gallery, department Gmail directory, and video upload.',
      content: dashboardPyRaw,
    },
    {
      id: 'train_threat_model.py',
      filename: 'train_threat_model.py',
      role: 'Advanced 2-Stage MPS Model Trainer & Hard-Negative Miner',
      summary: 'Scaffolds 9-class dataset, captures webcam hard-negatives (glasses/phones), runs 2-stage CCTV fine-tuning, and deploys models/best.pt.',
      content: trainThreatModelPyRaw,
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
 * threat_detection_system/ directory with all 5 production Python files.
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
    'echo "Updated threat_detection_system/ with all 5 Python modules."',
    'echo "Next:"',
    'echo "  cd threat_detection_system"',
    'echo "  pip install git+https://github.com/ultralytics/CLIP.git  # enables YOLO-World v2"',
    'echo "  python detector_engine.py"',
    'echo "  streamlit run dashboard.py"',
  ].join('\n');
}
