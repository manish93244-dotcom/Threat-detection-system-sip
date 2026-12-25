 🛡️ Threat AlertGridAutomated Public-Space Threat Detection & Multi-Department Response Command CenterReal-time computer-vision surveillance, temporal threat verification, tamper-evident JPEG snapshot logging, and automated emergency department routing.Features • Architecture • Quick Start • Routing • Configuration📌 OverviewThreat AlertGrid is an end-to-end public-space safety monitoring and incident-response command center engineered to minimize manual CCTV fatigue and false-alarm noise. Built around threat_yoloe26s.pt (Offline Open-Vocab + Pose) with optional SAHI sliced inference, the platform pairs deep-learning detection with multi-frame temporal verification, EXIF/GPS metadata extraction, SQLite persistence, and high-priority Gmail SMTP + Telegram alert dispatch.When credentials are absent or during live demonstrations, the system automatically falls back to a safe DRY_RUN mode so testing never crashes or dispatches accidental external alerts.⚙️ System Architecture┌────────────────────────────────────────────────────────────────────────────┐
│                        Video / Image Ingestion Layer                       │
│     Live Webcam (OpenCV)  │  RTSP IP Streams  │  Upload (MP4/MOV/JPG/PNG)  │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                       Detection & Assist Engine                            │
│  • threat_yoloe26s.pt (Offline Open-Vocab + Pose)  • MPS / CUDA / CPU      │
│  • Optional SAHI Sliced Inference (small/distant object recall)            │
│  • Pose Fall Assist (fallen_person) & Distress Assist (unhealthy_person)   │
│  • Flame Flicker Heuristic (fire, smoke)                                   │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│                Temporal Verification & Anti-Spam Filter                    │
│  • Confidence Floor (default: 0.28)                                        │
│  • Sliding Persistence Window (N = 5 consecutive frames)                   │
│  • Per-Threat Alert Cooldown (default: 30s)                                │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     ▼
┌──────────────────────────────┬─────────────────────────────────────────────┐
│   Persistence & Evidence     │         Multi-Department Dispatch           │
│ • SQLite Ledger (incidents.db│ • Gmail SMTP (HTML + inline annotated JPEG) │
│ • Annotated JPEGs w/ HUD,    │ • Telegram Bot Notification Support         │
│   EXIF/GPS & IST Timestamps  │ • Automatic DRY_RUN Fallback Mode           │
└──────────────────────────────┴─────────────────────────────────────────────┘
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│             5-Tab Streamlit Command Center (localhost:8501)                │
│  Incident Log & Analytics │ Evidence Snapshots │ Live Webcam Monitor       │
│  Upload & Analyze Media   │ Department Gmail Routing                       │
└────────────────────────────────────────────────────────────────────────────┘
✨ Core CapabilitiesHardware-Accelerated Inference: Automatically selects Apple Silicon (MPS), NVIDIA (CUDA), or CPU fallback via PyTorch without manual code edits.Multi-Modal Threat Detection: Combines offline open-vocabulary YOLO detection (threat_yoloe26s.pt) with optional SAHI sliced inference for small or distant weapons, pose-based fall/distress detection, and a flame-flicker heuristic.EXIF / GPS Metadata & IST Stamping: Extracts embedded DateTimeOriginal and GPSInfo metadata from uploaded photos—or embeds live local IST (+05:30) timestamps and coordinates—directly onto annotated evidence snapshots and SQLite records.Evidence Vault & False-Alarm Cleanup: Saves full-resolution annotated JPEGs under evidence_snapshots/ and provides one-click Remove False Snap controls inside the dashboard.Anti-Spam Alerting: Requires configurable persistence frames (N) and enforces a cooldown window before writing incidents or triggering alerts.5-Tab Tactical Command Center:Incident Log & Analytics — Real-time KPI cards, multi-filter controls, and distribution charts computed from incidents.db.Evidence Snapshots — Searchable gallery displaying confidence scores, assigned agencies, timestamps, and false-snap removal.Live Webcam Monitor — Real-time OpenCV feed with live HUD overlays (zone, device, FPS, and active detections).Upload & Analyze Test Video / Photo — Offline inspection for MP4, MOV, AVI, MKV, JPG, PNG, and WEBP (up to 200 MB).Department Gmail Routing — Visual alert directory, local .env SMTP setup, and one-click test email dispatch.🚨 Automated Department RoutingEmergency DepartmentMonitored Threat ClassesAlert PayloadPolice & Armed Securitygun, rifle, pistol, knife, scissorsHTML Alert + Inline Annotated JPEGFire & Rescue Brigadefire, smokeHTML Alert + Inline Annotated JPEGMedical & Ambulance Unitfallen_person, unhealthy_personHTML Alert + Inline Annotated JPEGBomb Squad & Control Roomunattended_bagHTML Alert + Inline Annotated JPEGCentral Security CommandFallback / UnmappedHTML Alert + Inline Annotated JPEGNote: Crowd dynamics (crowd_stampede / crowd_crush) can be layered as a multi-frame optical-flow + bounding-box density heuristic rather than a single-frame YOLO class.📂 Repository StructureThreat-detection-system-sip/
├── threat_detection_system/
│   ├── config.py                # Paths, device selection (MPS/CUDA/CPU), thresholds & routing
│   ├── detector_engine.py       # YOLO/SAHI + Pose + Flame pipeline, HUD & EXIF stamping
│   ├── alert_dispatcher.py      # SQLite logging, Gmail SMTP HTML alerts & DRY_RUN fallback
│   ├── dashboard.py             # 5-tab Streamlit Command Center UI
│   ├── models/
│   │   └── threat_yoloe26s.pt   # Offline open-vocabulary + pose model weights
│   ├── evidence_snapshots/      # Auto-generated annotated evidence JPEGs
│   ├── incidents.db             # Auto-generated SQLite incident ledger
│   ├── .env                     # Local SMTP credentials (gitignored — NEVER commit)
│   └── requirements.txt         # Python dependencies
├── README.md
└── .gitignore
🚀 Installation & Quick Start1. Clone the Repositorygit clone https://github.com/manish93244-dotcom/Threat-detection-system-sip.git
cd Threat-detection-system-sip
2. Create & Activate a Virtual Environmentpython3 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (PowerShell / CMD)
venv\Scripts\activate
3. Install Dependenciespip install --upgrade pip
pip install -r threat_detection_system/requirements.txt
Ensure threat_yoloe26s.pt is located inside threat_detection_system/models/.4. Launch the Command Centercd threat_detection_system
streamlit run dashboard.py
Open http://localhost:8501 in your browser.🔐 Environment & SMTP ConfigurationBy default, alerts execute in DRY_RUN mode. To enable live Gmail SMTP delivery:Enable 2-Step Verification on your Google Account.Generate a 16-character Google App Password under Security → App passwords.Open the Department Gmail Routing tab in the dashboard.Enter:Sender Gmail (SMTP_SENDER_EMAIL)16-Char Google App PasswordNotification Recipient GmailClick Save Gmail Config to .env (For Webcam & Dashboard) and verify with Send Test Security Alert Email Now.Security Warning: Never commit .env files, API keys, or App Passwords to version control. Confirm .env is listed in .gitignore before running git push.🛠️ Tech StackLayerTechnologiesCore LanguagePython 3.11+Deep LearningPyTorch (MPS / CUDA / CPU), Ultralytics YOLO (threat_yoloe26s.pt), SAHIComputer VisionOpenCV (cv2), NumPyWeb InterfaceStreamlit (5-tab dark tactical UI + custom CSS)StorageSQLite3 (incidents.db), Local JPEG Evidence VaultAlertingPython smtplib (Gmail TLS/SSL HTML + inline JPEG), Telegram Bot API⚠️ Limitations & Responsible UseHeuristic Assists: Flame-flicker, fall posture, and distress cues are assistive signals and may trigger false positives under unusual lighting or camera angles—human review via Evidence Snapshots is always recommended before dispatching real emergency units.Privacy & Consent: Operate strictly on synthetic, public-domain, or consented footage.Evidence Security: Saved JPEGs are stored locally without encryption at rest; enable full-disk encryption (FileVault / BitLocker) for sensitive deployments.Built with Python, PyTorch, OpenCV, and Streamlit • Maintained by manish93244-dotcom
