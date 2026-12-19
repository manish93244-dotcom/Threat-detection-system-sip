"""
dashboard.py
Real-time Streamlit Command-Center Dashboard for the Automated Public-Space
Threat Detection & Response System.
Reads incidents.db, displays KPIs, filterable incident logs with Gmail dispatch
status, evidence snapshots, department Gmail directory, auto-refresh controls,
and interactive test video threat detection.
"""

from __future__ import annotations

import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import config
from alert_dispatcher import AlertDispatcher, IncidentRecord
from detector_engine import ThreatDetectorEngine

# =============================================================================
# Page Configuration & Initialization
# =============================================================================
st.set_page_config(
    page_title="Public-Space Threat Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

config.ensure_directories()
AlertDispatcher(db_path=config.DB_PATH, evidence_dir=config.EVIDENCE_DIR).init_db()


# =============================================================================
# Data Access Helpers
# =============================================================================
def load_incidents_df(db_path: Path = config.DB_PATH) -> pd.DataFrame:
    """Read all incidents from SQLite into a typed pandas DataFrame."""
    columns = [
        "id",
        "timestamp",
        "camera_zone",
        "threat_type",
        "confidence",
        "department",
        "snapshot_path",
        "dispatch_status",
        "inference_mode",
        "device",
        "email_recipient",
        "email_status",
    ]
    if not db_path.is_file():
        return pd.DataFrame(columns=columns)

    try:
        with sqlite3.connect(str(db_path), timeout=10.0) as conn:
            df = pd.read_sql_query(
                """
                SELECT id, timestamp, camera_zone, threat_type, confidence,
                       department, snapshot_path, dispatch_status, inference_mode,
                       device, email_recipient, email_status
                FROM incidents
                ORDER BY id DESC;
                """,
                conn,
            )
        if df.empty:
            return pd.DataFrame(columns=columns)
        return df
    except sqlite3.Error as exc:
        st.error(f"Database read error: {exc}")
        return pd.DataFrame(columns=columns)


@st.cache_resource(show_spinner="Initializing YOLO threat, pose & flame detection engines...")
def get_cached_engine(
    camera_zone: str,
    conf: float,
    persistence: int,
    cooldown: float,
    use_sahi: bool,
    dry_run: bool,
    enable_pose_fall: bool,
    enable_flame_assist: bool,
    show_non_threat_boxes: bool,
) -> ThreatDetectorEngine:
    """Cache the loaded model weights across Streamlit reruns for fast video tests."""
    return ThreatDetectorEngine(
        camera_zone=camera_zone,
        confidence_threshold=conf,
        persistence_frames=persistence,
        cooldown_seconds=cooldown,
        use_sahi=use_sahi,
        dry_run_alerts=dry_run,
        enable_pose_fall=enable_pose_fall,
        enable_flame_assist=enable_flame_assist,
        show_non_threat_boxes=show_non_threat_boxes,
    )


def compute_kpis(df: pd.DataFrame) -> tuple[int, int, str, int]:
    """Return (total_threats, active_zones, most_frequent_threat, departments_alerted)."""
    if df.empty:
        return 0, 0, "None", 0
    total_threats = int(len(df))
    active_zones = int(df["camera_zone"].nunique())
    most_freq = str(df["threat_type"].mode().iloc[0]).replace("_", " ").title()
    departments_alerted = int(df["department"].nunique())
    return total_threats, active_zones, most_freq, departments_alerted


# =============================================================================
# Sidebar Controls & Filtering
# =============================================================================
st.sidebar.title("Command Controls")

active_device = config.get_compute_device().upper()
model_path, is_custom = config.resolve_model_path()
if is_custom:
    model_badge = f"{Path(model_path).name} (Custom Trained)"
elif config.USE_OPEN_VOCAB and config.OPEN_VOCAB_BAKED_PATH.is_file():
    model_badge = f"{config.OPEN_VOCAB_BAKED_PATH.name} (Offline Open-Vocab + Pose)"
elif config.USE_OPEN_VOCAB and config.THREAT_YOLOE_PATH.is_file():
    model_badge = f"{config.THREAT_YOLOE_PATH.name} (Offline Open-Vocab + Pose)"
elif config.USE_OPEN_VOCAB:
    model_badge = f"{config.OPEN_VOCAB_MODEL_NAME} (Open-Vocab 9-Class)"
else:
    model_badge = f"{Path(model_path).name} (Medium Fallback)"
gmail_configured = bool(config.SMTP_SENDER_EMAIL and config.SMTP_APP_PASSWORD)
st.sidebar.caption(
    f"Compute Device: **{active_device}** | Model: **{model_badge}**\n\n"
    f"Gmail SMTP: **{'CONFIGURED' if gmail_configured else 'DRY_RUN FALLBACK'}**"
)

st.sidebar.divider()
auto_refresh = st.sidebar.toggle("Auto-Refresh Dashboard", value=False)
refresh_seconds = st.sidebar.select_slider(
    "Refresh Interval (seconds)",
    options=[3, 5, 10, 30],
    value=5,
    disabled=not auto_refresh,
)

if st.sidebar.button("Refresh Now", use_container_width=True):
    st.rerun()

df_all = load_incidents_df()

st.sidebar.divider()
st.sidebar.subheader("Incident Filters")

all_departments = sorted(df_all["department"].dropna().unique().tolist()) if not df_all.empty else []
all_threats = sorted(df_all["threat_type"].dropna().unique().tolist()) if not df_all.empty else []
all_zones = sorted(df_all["camera_zone"].dropna().unique().tolist()) if not df_all.empty else []

selected_departments = st.sidebar.multiselect(
    "Department", options=all_departments, default=all_departments
)
selected_threats = st.sidebar.multiselect(
    "Threat Type", options=all_threats, default=all_threats
)
selected_zones = st.sidebar.multiselect(
    "Camera Zone", options=all_zones, default=all_zones
)
min_conf_filter = st.sidebar.slider("Minimum Confidence", 0.0, 1.0, 0.0, 0.05)

df_filtered = df_all.copy()
if not df_filtered.empty:
    if selected_departments:
        df_filtered = df_filtered[df_filtered["department"].isin(selected_departments)]
    if selected_threats:
        df_filtered = df_filtered[df_filtered["threat_type"].isin(selected_threats)]
    if selected_zones:
        df_filtered = df_filtered[df_filtered["camera_zone"].isin(selected_zones)]
    df_filtered = df_filtered[df_filtered["confidence"] >= min_conf_filter]

# =============================================================================
# Main Header & KPI Metrics
# =============================================================================
st.title("Public-Space Threat Detection & Response Command Center")
st.caption(
    f"SQLite Ledger: `{config.DB_PATH.name}` · Evidence Vault: `{config.EVIDENCE_DIR.name}/` · "
    f"Alert Mode: `{'DRY_RUN' if config.DRY_RUN_ALERTS else 'LIVE GMAIL + TELEGRAM'}`"
)

total_threats, active_zones, most_freq_threat, depts_alerted = compute_kpis(df_filtered)

kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)
kpi_col1.metric("Total Threats", f"{total_threats:,}")
kpi_col2.metric("Active Zones", f"{active_zones:,}")
kpi_col3.metric("Most Frequent Threat", most_freq_threat)
kpi_col4.metric("Departments Alerted", f"{depts_alerted:,}")

st.divider()

# =============================================================================
# Main Workspace Tabs
# =============================================================================
tab_incidents, tab_evidence, tab_video, tab_gmail = st.tabs(
    [
        "Incident Log & Analytics",
        "Evidence Snapshots",
        "Upload & Analyze Test Video",
        "Department Gmail Routing",
    ]
)

# --- Tab 1: Incident Log & Analytics ---
with tab_incidents:
    if df_filtered.empty:
        st.info(
            "No incidents match the active filters yet. Start `detector_engine.py` on your webcam "
            "or run a test video in the 'Upload & Analyze Test Video' tab to log threats."
        )
    else:
        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.subheader("Alerts by Department")
            dept_counts = df_filtered["department"].value_counts()
            st.bar_chart(dept_counts)
        with chart_right:
            st.subheader("Alerts by Threat Type")
            threat_counts = df_filtered["threat_type"].value_counts()
            st.bar_chart(threat_counts)

        st.subheader("Filterable Incident Ledger")
        display_df = df_filtered.copy()
        display_df["confidence"] = (display_df["confidence"] * 100).map("{:.1f}%".format)
        st.dataframe(
            display_df[
                [
                    "id",
                    "timestamp",
                    "camera_zone",
                    "threat_type",
                    "confidence",
                    "department",
                    "email_recipient",
                    "email_status",
                    "inference_mode",
                    "device",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

        csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Export Filtered Incidents (CSV)",
            data=csv_bytes,
            file_name="threat_incidents_export.csv",
            mime="text/csv",
        )

# --- Tab 2: Evidence Snapshots ---
with tab_evidence:
    st.subheader("Annotated Evidence Snapshots")
    if df_filtered.empty:
        st.info("No evidence snapshots available for the current filters.")
    else:
        max_gallery = st.slider("Snapshots to Display", 3, 30, 9, step=3)
        subset = df_filtered.head(max_gallery)
        cols = st.columns(3)

        for idx, (_, row) in enumerate(subset.iterrows()):
            col = cols[idx % 3]
            snap_path = Path(str(row["snapshot_path"]))
            with col:
                if snap_path.is_file():
                    st.image(str(snap_path), use_container_width=True)
                else:
                    st.warning(f"Snapshot file missing: {snap_path.name or 'N/A'}")
                st.markdown(
                    f"**#{row['id']} · {str(row['threat_type']).upper()} ({row['confidence'] * 100:.1f}%)**  \n"
                    f"Agency: `{row['department']}`  \n"
                    f"Email: `{row['email_recipient'] or 'N/A'}` (`{row['email_status']}`)  \n"
                    f"Zone: {row['camera_zone']} · {row['timestamp']}"
                )

# --- Tab 3: Upload & Run Test Video ---
with tab_video:
    st.subheader("Run Detection on a Test Video")
    st.write(
        "Upload an MP4, MOV, or AVI clip to run the full YOLO/SAHI pipeline, "
        "apply temporal persistence and cooldown filters, dispatch Gmail security alerts, "
        "log detections to SQLite, and preview the annotated output video."
    )

    cfg_col1, cfg_col2, cfg_col3 = st.columns(3)
    with cfg_col1:
        test_zone = st.text_input("Camera Zone Label", value=config.CAMERA_ZONE)
        test_conf = st.slider("Confidence Threshold", 0.10, 0.95, float(config.CONFIDENCE_THRESHOLD), 0.05)
    with cfg_col2:
        test_persistence = st.number_input(
            "Persistence Frames (N)", min_value=1, max_value=30, value=int(config.PERSISTENCE_FRAMES)
        )
        test_cooldown = st.number_input(
            "Alert Cooldown (sec)", min_value=1, max_value=300, value=int(config.ALERT_COOLDOWN_SECONDS)
        )
    with cfg_col3:
        test_use_sahi = st.toggle("Enable SAHI Sliced Inference", value=bool(config.USE_SAHI))
        test_pose_fall = st.toggle(
            "Enable Pose Fall Detection", value=bool(config.ENABLE_POSE_FALL_DETECTION)
        )
        test_flame_assist = st.toggle(
            "Enable Flame Flicker Assist", value=bool(config.ENABLE_FIRE_FLICKER_DETECTION)
        )
        test_show_non_threat = st.toggle(
            "Show Non-Threat Boxes", value=bool(config.SHOW_NON_THREAT_BOXES)
        )
        test_dry_run = st.toggle("Dry-Run Alerts (No Live Gmail/Telegram)", value=bool(config.DRY_RUN_ALERTS))
        test_stride = st.selectbox("Process Every Nth Frame", options=[1, 2, 3, 5], index=0)

    uploaded_file = st.file_uploader(
        "Choose a test video file",
        type=["mp4", "mov", "avi", "mkv"],
        help="The video is processed locally on your Mac using MPS/CPU acceleration.",
    )

    # Sync dispatcher settings cleanly for this run (supports UI-entered Gmail credentials)
    sender_email = str(st.session_state.get("smtp_sender_email", config.SMTP_SENDER_EMAIL)).strip()
    app_password = str(st.session_state.get("smtp_app_password", config.SMTP_APP_PASSWORD)).strip()
    recipient_email = str(st.session_state.get("alert_recipient_email", config.DEFAULT_ALERT_RECIPIENT)).strip()
    dept_emails = {dept: (recipient_email or addr) for dept, addr in config.DEPARTMENT_EMAILS.items()}

    if uploaded_file is not None and st.button("Run Threat Detection on Video", type="primary"):
        progress_bar = st.progress(0, text="Preparing video file...")
        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                suffix = Path(uploaded_file.name).suffix or ".mp4"
                input_video_path = tmp_path / f"input{suffix}"
                output_video_path = tmp_path / "annotated_output.mp4"

                input_video_path.write_bytes(uploaded_file.getbuffer())

                engine = get_cached_engine(
                    camera_zone=test_zone,
                    conf=float(test_conf),
                    persistence=int(test_persistence),
                    cooldown=float(test_cooldown),
                    use_sahi=bool(test_use_sahi),
                    dry_run=bool(test_dry_run),
                    enable_pose_fall=bool(test_pose_fall),
                    enable_flame_assist=bool(test_flame_assist),
                    show_non_threat_boxes=bool(test_show_non_threat),
                )
                engine.dispatcher = AlertDispatcher(
                    dry_run=bool(test_dry_run),
                    smtp_sender_email=sender_email,
                    smtp_app_password=app_password,
                    department_emails=dept_emails,
                )

                def _on_progress(current: int, total: int) -> None:
                    pct = int(min(100, (current / max(1, total)) * 100))
                    progress_bar.progress(pct, text=f"Analyzing frame {current:,} / {total:,}...")

                summary = engine.process_video_file(
                    input_path=input_video_path,
                    output_path=output_video_path,
                    progress_callback=_on_progress,
                    frame_stride=int(test_stride),
                )
                progress_bar.progress(100, text="Analysis complete.")

                alerts = summary["alerts_triggered"]
                st.success(
                    f"Processed {summary['processed_frames']} frames at {summary['avg_fps']} FPS "
                    f"({summary['inference_mode']} on {summary['device']}). "
                    f"Alerts triggered: {len(alerts)}."
                )

                if output_video_path.is_file():
                    output_bytes = output_video_path.read_bytes()
                    st.video(output_bytes)
                    st.download_button(
                        label="Download Annotated Video (MP4)",
                        data=output_bytes,
                        file_name=f"annotated_{Path(uploaded_file.name).stem}.mp4",
                        mime="video/mp4",
                    )

                if alerts:
                    st.subheader("Alerts Dispatched During This Run")
                    alert_rows = [
                        {
                            "ID": a.incident_id,
                            "Threat": a.threat_type,
                            "Confidence": f"{a.confidence * 100:.1f}%",
                            "Department": a.department,
                            "Gmail Recipient": a.email_recipient,
                            "Email Status": a.email_status,
                            "Snapshot": a.snapshot_path,
                        }
                        for a in alerts
                    ]
                    st.dataframe(pd.DataFrame(alert_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No monitored threats met the persistence threshold in this video.")

        except Exception as exc:
            st.error(f"Video analysis failed: {exc}")

# --- Tab 4: Department Gmail Routing Directory ---
with tab_gmail:
    st.subheader("Automated Department Gmail Alert Directory")
    st.write(
        "Each verified threat automatically triggers a high-priority HTML security alert email "
        "with the annotated CCTV evidence JPEG attached and embedded inline."
    )

    active_recipient = str(
        st.session_state.get("alert_recipient_email", config.DEFAULT_ALERT_RECIPIENT)
    ).strip() or config.DEFAULT_ALERT_RECIPIENT
    active_sender = str(
        st.session_state.get("smtp_sender_email", config.SMTP_SENDER_EMAIL)
    ).strip()
    active_password = str(
        st.session_state.get("smtp_app_password", config.SMTP_APP_PASSWORD)
    ).strip()

    routing_rows = []
    for dept, email_addr in config.DEPARTMENT_EMAILS.items():
        classes = [k for k, v in config.DEPARTMENT_ROUTING.items() if v == dept]
        routing_rows.append(
            {
                "Department": dept,
                "Assigned Gmail Address": active_recipient if active_recipient else email_addr,
                "Monitored Threat Classes": ", ".join(classes) if classes else "Fallback / Unmapped",
            }
        )
    st.dataframe(pd.DataFrame(routing_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Live Gmail SMTP Configuration")
    st.caption(
        "Enter a Gmail sender account and its 16-character Google App Password (from Google Account -> Security -> App Passwords). "
        "Saved locally to `threat_detection_system/.env` (gitignored) so both live webcam and dashboard video uploads send real emails."
    )
    g_col1, g_col2, g_col3 = st.columns(3)
    with g_col1:
        cfg_sender = st.text_input(
            "Sender Gmail (SMTP_SENDER_EMAIL)",
            value=active_sender,
            placeholder="your.sender@gmail.com",
        )
    with g_col2:
        cfg_app_pw = st.text_input(
            "16-Char Google App Password",
            value=active_password,
            type="password",
            placeholder="xxxx xxxx xxxx xxxx",
        )
    with g_col3:
        cfg_recipient = st.text_input(
            "Notification Recipient Gmail",
            value=active_recipient,
        )

    st.session_state["smtp_sender_email"] = cfg_sender.strip()
    st.session_state["smtp_app_password"] = cfg_app_pw.replace(" ", "").strip()
    st.session_state["alert_recipient_email"] = cfg_recipient.strip()

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Save Gmail Config to .env (For Webcam & Dashboard)", use_container_width=True):
            env_path = config.BASE_DIR / ".env"
            env_lines = [
                f'SMTP_SENDER_EMAIL="{st.session_state["smtp_sender_email"]}"',
                f'SMTP_APP_PASSWORD="{st.session_state["smtp_app_password"]}"',
                f'ALERT_RECIPIENT_EMAIL="{st.session_state["alert_recipient_email"]}"',
                f'DRY_RUN_ALERTS="{"false" if (st.session_state["smtp_sender_email"] and st.session_state["smtp_app_password"]) else "true"}"',
            ]
            env_path.write_text("\n".join(env_lines) + "\n", encoding="utf-8")
            st.success(f"Saved Gmail SMTP settings to `{env_path.name}`. Restart `detector_engine.py` / `dashboard.py` to apply globally.")

    with btn_col2:
        if st.button("Send Test Security Alert Email Now", type="primary", use_container_width=True):
            test_dispatcher = AlertDispatcher(
                dry_run=False,
                smtp_sender_email=st.session_state["smtp_sender_email"],
                smtp_app_password=st.session_state["smtp_app_password"],
                department_emails={
                    dept: st.session_state["alert_recipient_email"]
                    for dept in config.DEPARTMENT_EMAILS
                },
            )
            sample_frame = np.zeros((360, 640, 3), dtype=np.uint8)
            test_record = IncidentRecord(
                incident_id=0,
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                camera_zone=config.CAMERA_ZONE,
                threat_type="system_test",
                confidence=1.0,
                department="Central Security Command",
                snapshot_path="",
                dispatch_status="TEST",
                inference_mode="TEST",
                device=active_device,
                email_recipient=st.session_state["alert_recipient_email"],
                email_status="DISPATCHING",
            )
            ok, msg = test_dispatcher.send_gmail_alert(test_record, Path(""))
            if ok:
                st.success(msg)
            else:
                st.error(msg)

# =============================================================================
# Non-Blocking Auto-Refresh Trigger
# =============================================================================
if auto_refresh and uploaded_file is None:
    time.sleep(refresh_seconds)
    st.rerun()
