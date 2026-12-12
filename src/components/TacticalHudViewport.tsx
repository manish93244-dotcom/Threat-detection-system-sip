import React, { useEffect, useRef, useState } from 'react';
import { Pause, Play, Upload, Layers, ShieldAlert, X } from 'lucide-react';
import {
  createInitialTrackerState,
  DEPARTMENT_ACCENTS,
  evaluateFrameDetections,
  formatThreatLabel,
  getCooldownRemainingSec,
  resolveDepartment,
  type FrameDetection,
  type SystemConfig,
  type TrackerState,
} from '../lib/threatEngine';

interface ActiveThreatScenario {
  label: string;
  confidence: number;
  x: number;
  y: number;
  w: number;
  h: number;
  vx: number;
  vy: number;
}

interface TacticalHudViewportProps {
  config: SystemConfig;
  onToggleSahi: () => void;
  onIncidentTriggered: (payload: {
    threatType: string;
    confidence: number;
    department: ReturnType<typeof resolveDepartment>;
    snapshotDataUrl: string;
  }) => void;
}

const THREAT_PRESETS: Array<{
  label: string;
  buttonText: string;
  agencyShort: string;
  w: number;
  h: number;
  conf: number;
}> = [
  {
    label: 'knife',
    buttonText: 'Simulate Knife',
    agencyShort: 'Police & Armed Security',
    w: 0.14,
    h: 0.16,
    conf: 0.88,
  },
  {
    label: 'fire',
    buttonText: 'Simulate Fire',
    agencyShort: 'Fire & Rescue Brigade',
    w: 0.2,
    h: 0.24,
    conf: 0.91,
  },
  {
    label: 'fallen_person',
    buttonText: 'Simulate Fallen Person',
    agencyShort: 'Medical & Ambulance Unit',
    w: 0.24,
    h: 0.15,
    conf: 0.83,
  },
  {
    label: 'unattended_bag',
    buttonText: 'Simulate Unattended Bag',
    agencyShort: 'Bomb Squad & Control Room',
    w: 0.15,
    h: 0.17,
    conf: 0.86,
  },
];

export const TacticalHudViewport: React.FC<TacticalHudViewportProps> = ({
  config,
  onToggleSahi,
  onIncidentTriggered,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [isRunning, setIsRunning] = useState(true);
  const [uploadedVideoName, setUploadedVideoName] = useState<string | null>(null);
  const [activeThreats, setActiveThreats] = useState<ActiveThreatScenario[]>([]);
  const [hudSummary, setHudSummary] = useState<{
    fps: number;
    activeBanner: string | null;
    streaks: Record<string, number>;
    cooldowns: Record<string, number>;
  }>({
    fps: 32.4,
    activeBanner: null,
    streaks: {},
    cooldowns: {},
  });

  const configRef = useRef(config);
  configRef.current = config;

  const isRunningRef = useRef(isRunning);
  isRunningRef.current = isRunning;

  const threatsRef = useRef<ActiveThreatScenario[]>(activeThreats);
  threatsRef.current = activeThreats;

  const onIncidentRef = useRef(onIncidentTriggered);
  onIncidentRef.current = onIncidentTriggered;

  const trackerRef = useRef<TrackerState>(createInitialTrackerState());
  const bannerRef = useRef<{ text: string; color: string; expiresAt: number } | null>(null);

  const handleInjectThreat = (preset: (typeof THREAT_PRESETS)[number]) => {
    setActiveThreats((prev) => {
      if (prev.some((item) => item.label === preset.label)) return prev;
      const offsetIndex = prev.length;
      return [
        ...prev,
        {
          label: preset.label,
          confidence: preset.conf,
          x: Math.min(0.68, 0.16 + offsetIndex * 0.17),
          y: Math.min(0.56, 0.34 + (offsetIndex % 2) * 0.12),
          w: preset.w,
          h: preset.h,
          vx: preset.label === 'unattended_bag' || preset.label === 'fallen_person' ? 0 : 0.0012,
          vy: preset.label === 'unattended_bag' || preset.label === 'fallen_person' ? 0 : 0.0005,
        },
      ];
    });
  };

  const handleClearThreats = () => {
    setActiveThreats([]);
    trackerRef.current = {
      ...trackerRef.current,
      streaks: {},
    };
    bannerRef.current = null;
    setHudSummary((prev) => ({
      ...prev,
      activeBanner: null,
      streaks: {},
    }));
  };

  const handleVideoUpload = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const videoEl = videoRef.current;
    if (!videoEl) return;

    if (videoEl.src.startsWith('blob:')) {
      URL.revokeObjectURL(videoEl.src);
    }
    const objectUrl = URL.createObjectURL(file);
    videoEl.src = objectUrl;
    videoEl.loop = true;
    videoEl.muted = true;
    videoEl.play().catch(() => {});
    setUploadedVideoName(file.name);
  };

  const handleRemoveVideo = () => {
    const videoEl = videoRef.current;
    if (videoEl) {
      videoEl.pause();
      if (videoEl.src.startsWith('blob:')) {
        URL.revokeObjectURL(videoEl.src);
      }
      videoEl.removeAttribute('src');
      videoEl.load();
    }
    setUploadedVideoName(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  // Deterministic 180ms inference & temporal persistence ticker (unaffected by rAF throttling)
  useEffect(() => {
    const intervalId = window.setInterval(() => {
      if (!isRunningRef.current) return;
      const cfg = configRef.current;
      const wallNow = Date.now();
      const detections: FrameDetection[] = threatsRef.current.map((item, idx) => ({
        id: `sim-${idx}-${item.label}`,
        label: item.label,
        confidence: item.confidence,
        bbox: { x: item.x, y: item.y, w: item.w, h: item.h },
        isThreat: true,
        department: resolveDepartment(item.label),
      }));

      const outcome = evaluateFrameDetections(trackerRef.current, detections, cfg, wallNow);
      trackerRef.current = outcome.nextState;

      if (outcome.triggered.length > 0) {
        const latest = outcome.triggered[outcome.triggered.length - 1];
        bannerRef.current = {
          text: `ALERT DISPATCHED: ${latest.threatType.toUpperCase()} (${Math.round(latest.confidence * 100)}%) -> ${latest.department}`,
          color: DEPARTMENT_ACCENTS[latest.department].stroke,
          expiresAt: wallNow + 6000,
        };

        let snapshotDataUrl = '';
        try {
          snapshotDataUrl = canvasRef.current?.toDataURL('image/jpeg', 0.82) ?? '';
        } catch {
          snapshotDataUrl = '';
        }

        for (const trig of outcome.triggered) {
          onIncidentRef.current({
            threatType: trig.threatType,
            confidence: trig.confidence,
            department: trig.department,
            snapshotDataUrl,
          });
        }
      }

      const cooldownMap: Record<string, number> = {};
      for (const preset of THREAT_PRESETS) {
        const rem = getCooldownRemainingSec(
          trackerRef.current,
          preset.label,
          cfg.alertCooldownSeconds,
          wallNow,
        );
        if (rem > 0) cooldownMap[preset.label] = Math.ceil(rem);
      }

      const bannerActive = Boolean(bannerRef.current && wallNow < bannerRef.current.expiresAt);
      setHudSummary((prev) => ({
        fps: cfg.useSahi ? 16.8 : 32.4,
        activeBanner: bannerActive ? bannerRef.current!.text : null,
        streaks: { ...trackerRef.current.streaks },
        cooldowns: cooldownMap,
      }));
    }, 180);

    return () => window.clearInterval(intervalId);
  }, []);

  // Smooth Canvas HUD Renderer
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let rafId = 0;
    const walkers = [
      { x: 0.14, y: 0.56, vx: 0.0009, h: 0.18 },
      { x: 0.72, y: 0.52, vx: -0.0007, h: 0.16 },
      { x: 0.44, y: 0.48, vx: 0.0005, h: 0.14 },
    ];

    const render = () => {
      const width = canvas.width;
      const height = canvas.height;
      const cfg = configRef.current;
      const wallNow = Date.now();

      const videoEl = videoRef.current;
      const hasVideoFrame =
        videoEl && videoEl.readyState >= 2 && videoEl.videoWidth > 0 && videoEl.src;

      if (hasVideoFrame) {
        ctx.drawImage(videoEl, 0, 0, width, height);
      } else {
        const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
        bgGrad.addColorStop(0, '#0f172a');
        bgGrad.addColorStop(0.42, '#1e293b');
        bgGrad.addColorStop(1, '#0b1120');
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, width, height);

        // Perspective concourse grid
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
        ctx.lineWidth = 1;
        const horizonY = height * 0.42;
        ctx.beginPath();
        ctx.moveTo(0, horizonY);
        ctx.lineTo(width, horizonY);
        ctx.stroke();

        for (let i = -5; i <= 5; i++) {
          ctx.beginPath();
          ctx.moveTo(width * 0.5 + i * 38, horizonY);
          ctx.lineTo(width * 0.5 + i * 190, height);
          ctx.stroke();
        }
        for (let r = 1; r <= 5; r++) {
          const y = horizonY + ((height - horizonY) * (r * r)) / 25;
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(width, y);
          ctx.stroke();
        }

        // Architectural pillars
        ctx.fillStyle = 'rgba(15, 23, 42, 0.72)';
        ctx.fillRect(width * 0.08, height * 0.14, 34, height * 0.36);
        ctx.fillRect(width * 0.88, height * 0.14, 34, height * 0.36);
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
        ctx.strokeRect(width * 0.08, height * 0.14, 34, height * 0.36);
        ctx.strokeRect(width * 0.88, height * 0.14, 34, height * 0.36);

        for (const walker of walkers) {
          if (isRunningRef.current) {
            walker.x += walker.vx;
            if (walker.x > 0.9) walker.x = 0.08;
            if (walker.x < 0.06) walker.x = 0.88;
          }
          const px = walker.x * width;
          const py = walker.y * height;
          const ph = walker.h * height;
          const pw = ph * 0.36;

          ctx.fillStyle = 'rgba(148, 163, 184, 0.34)';
          ctx.fillRect(px, py, pw, ph);
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
          ctx.lineWidth = 1;
          ctx.strokeRect(px - 3, py - 3, pw + 6, ph + 6);

          ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
          ctx.fillRect(px - 3, py - 20, 74, 16);
          ctx.fillStyle = '#cbd5e1';
          ctx.font = '11px "JetBrains Mono", monospace';
          ctx.fillText('person 92%', px + 1, py - 8);
        }
      }

      if (cfg.useSahi) {
        ctx.save();
        ctx.strokeStyle = 'rgba(56, 189, 248, 0.42)';
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1;
        const cols = 3;
        const rows = 2;
        const cellW = width / cols;
        const cellH = (height - 84) / rows;
        for (let c = 1; c < cols; c++) {
          ctx.beginPath();
          ctx.moveTo(c * cellW, 42);
          ctx.lineTo(c * cellW, height - 38);
          ctx.stroke();
        }
        for (let r = 1; r < rows; r++) {
          ctx.beginPath();
          ctx.moveTo(0, 42 + r * cellH);
          ctx.lineTo(width, 42 + r * cellH);
          ctx.stroke();
        }
        ctx.fillStyle = 'rgba(56, 189, 248, 0.92)';
        ctx.font = '12px "JetBrains Mono", monospace';
        ctx.fillText(
          `SAHI SLICES: 3x2 (${cfg.sahiSliceSize}px · ${Math.round(cfg.sahiOverlapRatio * 100)}% overlap)`,
          14,
          62,
        );
        ctx.restore();
      }

      for (const item of threatsRef.current) {
        if (isRunningRef.current) {
          item.x += item.vx;
          item.y += item.vy;
          if (item.x < 0.08 || item.x + item.w > 0.92) item.vx *= -1;
          if (item.y < 0.22 || item.y + item.h > 0.82) item.vy *= -1;
        }
        const bx = Math.round(item.x * width);
        const by = Math.round(item.y * height);
        const bw = Math.round(item.w * width);
        const bh = Math.round(item.h * height);
        const dept = resolveDepartment(item.label);
        const accent = DEPARTMENT_ACCENTS[dept].stroke;
        const streak = trackerRef.current.streaks[item.label] ?? 0;

        ctx.fillStyle = `${accent}24`;
        ctx.fillRect(bx, by, bw, bh);

        ctx.strokeStyle = accent;
        ctx.lineWidth = 2;
        ctx.strokeRect(bx, by, bw, bh);

        const corner = Math.max(12, Math.min(22, bw / 4, bh / 4));
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(bx, by + corner);
        ctx.lineTo(bx, by);
        ctx.lineTo(bx + corner, by);

        ctx.moveTo(bx + bw - corner, by);
        ctx.lineTo(bx + bw, by);
        ctx.lineTo(bx + bw, by + corner);

        ctx.moveTo(bx, by + bh - corner);
        ctx.lineTo(bx, by + bh);
        ctx.lineTo(bx + corner, by + bh);

        ctx.moveTo(bx + bw - corner, by + bh);
        ctx.lineTo(bx + bw, by + bh);
        ctx.lineTo(bx + bw, by + bh - corner);
        ctx.stroke();

        const labelStr = `${item.label.toUpperCase()} ${Math.round(item.confidence * 100)}% [${Math.min(streak, cfg.persistenceFrames)}/${cfg.persistenceFrames}]`;
        ctx.font = '600 13px "JetBrains Mono", monospace';
        const textWidth = ctx.measureText(labelStr).width;
        const labelY = Math.max(48, by - 26);
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(bx, labelY, textWidth + 14, 22);
        ctx.strokeStyle = accent;
        ctx.lineWidth = 1;
        ctx.strokeRect(bx, labelY, textWidth + 14, 22);
        ctx.fillStyle = '#f8fafc';
        ctx.fillText(labelStr, bx + 7, labelY + 15);
      }

      // Top Tactical Telemetry Strip
      ctx.fillStyle = 'rgba(11, 17, 32, 0.88)';
      ctx.fillRect(0, 0, width, 42);
      ctx.strokeStyle = 'rgba(71, 85, 105, 0.55)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, 42);
      ctx.lineTo(width, 42);
      ctx.stroke();

      ctx.font = '600 13px "JetBrains Mono", monospace';
      ctx.fillStyle = '#f8fafc';
      ctx.fillText(`ZONE: ${cfg.cameraZone}`, 14, 26);

      const modeLabel = cfg.useSahi ? 'SAHI' : 'YOLO';
      const fpsVal = cfg.useSahi ? '16.8' : '32.4';
      const rightText = `DEV: MPS  |  MODE: ${modeLabel}  |  FPS: ${fpsVal}`;
      const rightWidth = ctx.measureText(rightText).width;
      ctx.fillStyle = '#86efac';
      ctx.fillText(rightText, width - rightWidth - 14, 26);

      // Bottom Alert Status Banner
      const bannerActive = bannerRef.current && wallNow < bannerRef.current.expiresAt;
      ctx.fillStyle = bannerActive ? bannerRef.current!.color : 'rgba(15, 23, 42, 0.88)';
      ctx.fillRect(0, height - 38, width, 38);
      ctx.font = '600 12px "JetBrains Mono", monospace';
      ctx.fillStyle = '#ffffff';
      const footerText = bannerActive
        ? bannerRef.current!.text
        : `STATUS: MONITORING NOMINAL  |  PERSISTENCE: ${cfg.persistenceFrames}f  |  COOLDOWN: ${cfg.alertCooldownSeconds}s  |  ${cfg.dryRunAlerts ? 'DRY_RUN' : 'LIVE_TELEGRAM'}`;
      ctx.fillText(footerText, 14, height - 14);

      rafId = requestAnimationFrame(render);
    };

    rafId = requestAnimationFrame(render);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
      {/* Left 8 cols: Compact, fully visible Tactical HUD Viewport */}
      <section
        aria-label="Live Detector HUD Simulator"
        className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col"
      >
        <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-slate-200">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Detector Engine Live HUD Preview
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              Model: {config.fallbackModelName} · Device: MPS · Conf: {Math.round(config.confidenceThreshold * 100)}% · FPS: {hudSummary.fps.toFixed(1)}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={onToggleSahi}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                config.useSahi
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              <Layers className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{config.useSahi ? 'SAHI: On' : 'SAHI: Off'}</span>
            </button>

            <button
              type="button"
              onClick={() => setIsRunning((r) => !r)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              {isRunning ? (
                <>
                  <Pause className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Resume</span>
                </>
              )}
            </button>

            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/webm,video/quicktime"
              onChange={handleVideoUpload}
              className="hidden"
              aria-hidden="true"
              tabIndex={-1}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Load Video</span>
            </button>
          </div>
        </div>

        <div className="relative bg-slate-950 aspect-video w-full flex-1">
          <video ref={videoRef} className="hidden" playsInline muted />
          <canvas
            ref={canvasRef}
            width={960}
            height={540}
            data-testid="tactical-hud-canvas"
            className="w-full h-full block object-contain"
          />
          {uploadedVideoName && (
            <div className="absolute top-12 right-3 flex items-center gap-2 bg-slate-900/90 text-slate-100 text-xs font-mono px-2.5 py-1 rounded border border-slate-700">
              <span className="truncate max-w-[180px]">Video: {uploadedVideoName}</span>
              <button
                type="button"
                onClick={handleRemoveVideo}
                aria-label="Remove uploaded test video"
                className="text-slate-400 hover:text-white cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>
      </section>

      {/* Right 4 cols: Threat Injection & Persistence / Cooldown Control Panel */}
      <aside
        aria-label="Threat Simulation and Dispatch Controls"
        className="lg:col-span-4 bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between gap-4"
      >
        <div className="space-y-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Threat Simulation & Routing Test
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              Inject a threat class to verify {config.persistenceFrames}-frame persistence, {config.alertCooldownSeconds}s cooldown, and agency routing.
            </p>
          </div>

          <div className="space-y-2">
            {THREAT_PRESETS.map((preset) => {
              const isActive = activeThreats.some((item) => item.label === preset.label);
              const streak = Math.min(hudSummary.streaks[preset.label] ?? 0, config.persistenceFrames);
              const cooldownRem = hudSummary.cooldowns[preset.label] ?? 0;
              return (
                <button
                  key={preset.label}
                  type="button"
                  onClick={() => handleInjectThreat(preset)}
                  className={`w-full text-left px-3 py-2.5 rounded-md border transition-colors cursor-pointer ${
                    isActive
                      ? 'bg-red-700 text-white border-red-700'
                      : 'bg-white text-slate-800 border-slate-200 hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                      <ShieldAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                      <span>{preset.buttonText}</span>
                    </span>
                    <span
                      className={`font-mono text-[11px] tabular-nums ${
                        isActive ? 'text-red-100' : 'text-slate-500'
                      }`}
                    >
                      {cooldownRem > 0
                        ? `Cooldown ${cooldownRem}s`
                        : isActive
                          ? `Streak ${streak}/${config.persistenceFrames}`
                          : `${Math.round(preset.conf * 100)}% conf`}
                    </span>
                  </div>
                  <p
                    className={`text-[11px] mt-0.5 ${
                      isActive ? 'text-red-100' : 'text-slate-500'
                    }`}
                  >
                    Routes to {preset.agencyShort}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        <div className="pt-3 border-t border-slate-200 space-y-2.5">
          <div className="text-xs text-slate-600 space-y-1">
            <div className="flex items-center justify-between">
              <span>Dispatch Mode</span>
              <span className="font-mono font-medium text-slate-900">
                {config.dryRunAlerts ? 'DRY_RUN_ALERTS' : 'LIVE TELEGRAM'}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span>Active Threats in Frame</span>
              <span className="font-mono font-medium text-slate-900 tabular-nums">
                {activeThreats.length}
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={handleClearThreats}
            disabled={activeThreats.length === 0}
            className="w-full px-3 py-2 text-xs font-medium text-slate-700 bg-slate-100 border border-slate-200 rounded-md hover:bg-slate-200 disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer"
          >
            {activeThreats.length > 0
              ? `Clear Scene (${activeThreats.map((t) => formatThreatLabel(t.label)).join(', ')})`
              : 'Scene Nominal — No Active Threats'}
          </button>
        </div>
      </aside>
    </div>
  );
};
