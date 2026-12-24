# SENTINEL AI — Threat AlertGrid
### Automated Public-Space Threat Detection & Response Command Center

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Command%20Center-FF4B4B?logo=streamlit&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-incidents.db-003B57?logo=sqlite&logoColor=white)
![Alerts](https://img.shields.io/badge/Alerts-Gmail%20SMTP%20%7C%20DRY__RUN-EA4335?logo=gmail&logoColor=white)

A real-time, computer-vision safety monitoring and incident-response command center powered by **`threat_yoloe26s.pt` (Offline Open-Vocab + Pose)**, **SAHI sliced inference**, **SQLite persistence**, **annotated evidence snapshots**, and **automated multi-department Gmail SMTP alerts** with a safe `DRY_RUN FALLBACK` mode.

---

## Key Features

- **Offline Open-Vocab + Pose Detection:** Runs `threat_yoloe26s.pt` with automatic hardware acceleration (**Apple Silicon MPS**, CUDA, or CPU fallback).
- **Multi-Modal Threat Assists:**
  - Optional **SAHI Sliced Inference** for small/distant objects
  - **Pose Fall Detection** (`fallen_person`)
  - **Unhealthy / Distress Detection** (`unhealthy_person`)
  - **Flame Flicker Assist** (`fire`, `smoke`)
- **Temporal Verification & Anti-Spam:** Configurable confidence threshold (e.g., `0.28`), **persistence frames (`N`, default `5`)**, and **alert cooldown (default `30s`)** before logging or dispatching alerts.
- **Metadata & Location Stamping:** Automatically extracts embedded **EXIF timestamp & GPS coordinates** from uploaded photos (or falls back to live local time in IST and current location) and burns metadata onto evidence snapshots.
- **Evidence Vault & False-Alarm Cleanup:** Saves annotated JPEGs to `evidence_snapshots/` with one-click **`Remove False Snap`** controls inside the dashboard.
- **Automated Department Gmail Routing:** Sends high-priority HTML security alert emails with the annotated CCTV evidence JPEG **attached and embedded inline**—or safely simulates them in **`DRY_RUN FALLBACK`** mode when SMTP credentials are not configured.
- **Enterprise-Style 5-Tab Streamlit Dashboard:**
  1. **Incident Log & Analytics** — KPI summary cards, filters, and live charts computed from `incidents.db`
  2. **Evidence Snapshots** — Annotated snapshot gallery with detection details, agency tag, and false-snap removal
  3. **Live Webcam Monitor** — Real-time camera monitoring with live HUD overlays
  4. **Upload & Analyze Test Video / Photo** — Supports `MP4`, `MOV`, `AVI`, `MKV`, `JPG`, `PNG`, and `WEBP` (up to 200 MB)
  5. **Department Gmail Routing** — Alert directory, `.env` credential setup, and one-click test email dispatch

---

## Automated Department Gmail Alert Directory

| Department | Monitored Threat Classes |
| :--- | :--- |
| **Police & Armed Security** | `gun`, `rifle`, `pistol`, `knife`, `scissors` |
| **Fire & Rescue Brigade** | `fire`, `smoke` |
| **Medical & Ambulance Unit** | `fallen_person`, `unhealthy_person` |
| **Bomb Squad & Control Room** | `unattended_bag` |
| **Central Security Command** | Fallback / Unmapped |

---

## Project Structure

```text
threat_detection_system/
├── config.py                  # Paths, device selection (MPS/CUDA/CPU), thresholds & routing
├── detector_engine.py         # YOLO/SAHI + Pose + Flame detection, HUD overlay & snapshot saving
├── alert_dispatcher.py        # SQLite logging, Gmail SMTP HTML alerts & DRY_RUN fallback
├── dashboard.py               # 5-tab Streamlit Command Center UI
├── models/
│   └── threat_yoloe26s.pt     # Offline open-vocabulary + pose model weights
├── evidence_snapshots/        # Saved annotated evidence JPEGs (auto-created)
├── incidents.db               # SQLite incident ledger (auto-created)
├── .env                       # Local SMTP credentials (gitignored — do NOT commit)
└── requirements.txt           # Python dependencies
```

---

## Quick Start (macOS / Linux / Windows)

### 1. Clone the Repository & Create a Virtual Environment

```bash
git clone <your-repo-url>
cd <your-repo-folder>

python3 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows PowerShell / CMD
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r threat_detection_system/requirements.txt
```

*(Ensure `threat_yoloe26s.pt` is placed inside `threat_detection_system/models/`.)*

### 3. Launch the Command Center

```bash
cd threat_detection_system
streamlit run dashboard.py
```

Open **`http://localhost:8501`** in your browser.

---

## Live Gmail SMTP Configuration (Optional)

By default, the system runs in **`DRY_RUN FALLBACK`** mode so no external emails are sent during demos or local testing.

To enable live email alerts:

1. Open your Google Account → **Security** → enable **2-Step Verification**.
2. Create a **16-character Google App Password** under **App passwords**.
3. In the dashboard, open the **`Department Gmail Routing`** tab.
4. Enter:
   - **Sender Gmail (`SMTP_SENDER_EMAIL`)**
   - **16-Char Google App Password**
   - **Notification Recipient Gmail**
5. Click **`Save Gmail Config to .env (For Webcam & Dashboard)`**.
6. Click **`Send Test Security Alert Email Now`** to confirm delivery.

> **Security Note:** Never commit `.env` or your Google App Password to GitHub. Verify `.env` is listed in `.gitignore` before pushing.

---

## Tech Stack

- **Language:** Python 3.11+
- **AI / Computer Vision:** PyTorch (`MPS` / `CUDA` / `CPU`), Ultralytics YOLO (`threat_yoloe26s.pt`), SAHI, OpenCV, NumPy
- **Web Dashboard:** Streamlit (5-tab dark command-center UI)
- **Database & Storage:** SQLite (`incidents.db`), local JPEG evidence vault (`evidence_snapshots/`)
- **Alerting:** Python SMTP (`smtp.gmail.com` with TLS/SSL, inline HTML + JPEG evidence)

---

## Limitations & Responsible Use

- **Heuristic Assists:** Flame flicker, fall detection, and distress cues are assistive signals and may produce false positives under unusual lighting or camera angles—always verify alerts manually using the Evidence Snapshots tab.
- **Privacy & Consent:** Test and deploy only on synthetic or consented footage.
- **Local Evidence Storage:** Saved snapshots are stored locally without encryption at rest; enable disk encryption (FileVault / BitLocker) for sensitive deployments.

---

## License

For academic, research, and demonstration purposes. Replace with your preferred license (e.g., MIT) before public distribution.