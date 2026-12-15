python -c "import torch; print(torch.__version__)"
import { useCallback, useEffect, useMemo, useState } from 'react';
import { Download } from 'lucide-react';
import {
  computeKpis,
  DEFAULT_CONFIG,
  resolveDepartmentEmail,
  SEED_INCIDENTS,
  type DepartmentName,
  type IncidentRecord,
  type SystemConfig,
} from './lib/threatEngine';
import {
  buildMacSetupScript,
  downloadTextFile,
  getPythonProjectFiles,
} from './lib/pythonFiles';
import { TacticalHudViewport } from './components/TacticalHudViewport';
import { IncidentLedger } from './components/IncidentLedger';
import { PythonSourceExplorer } from './components/PythonSourceExplorer';
import { ConfigRoutingView } from './components/ConfigRoutingView';
import { DemoVideoPlayer } from './components/DemoVideoPlayer';

type ActiveTab = 'command' | 'demo' | 'source' | 'config';

function formatUtcTimestamp(date: Date): string {
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${date.getUTCFullYear()}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())} ${pad(date.getUTCHours())}:${pad(date.getUTCMinutes())}:${pad(date.getUTCSeconds())} UTC`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('command');
  const [config, setConfig] = useState<SystemConfig>(DEFAULT_CONFIG);
  const [incidents, setIncidents] = useState<IncidentRecord[]>(SEED_INCIDENTS);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [lastRefreshedLabel, setLastRefreshedLabel] = useState(() =>
    new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
  );

  const pythonFiles = useMemo(() => getPythonProjectFiles(config), [config]);
  const kpis = useMemo(() => computeKpis(incidents), [incidents]);

  const handleManualRefresh = useCallback(() => {
    setLastRefreshedLabel(
      new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
    );
  }, []);

  useEffect(() => {
    if (!autoRefresh) return;
    const id = window.setInterval(() => {
      setLastRefreshedLabel(
        new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      );
    }, 5000);
    return () => window.clearInterval(id);
  }, [autoRefresh]);

  const handleIncidentTriggered = useCallback(
    (payload: {
      threatType: string;
      confidence: number;
      department: DepartmentName;
      snapshotDataUrl: string;
    }) => {
      const now = new Date();
      const stamp = now
        .toISOString()
        .replace(/[-:]/g, '')
        .replace('T', '_')
        .slice(0, 15);
      const safeZone = config.cameraZone.replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_|_$/g, '') || 'zone';

      setIncidents((prev) => {
        const nextId = prev.length > 0 ? Math.max(...prev.map((i) => i.id)) + 1 : 101;
        const emailRecipient = resolveDepartmentEmail(payload.department, config.departmentEmails);
        const emailStatus = !config.emailAlertsEnabled
          ? 'DISABLED'
          : config.dryRunAlerts
            ? 'DRY_RUN'
            : 'SENT';
        const newRecord: IncidentRecord = {
          id: nextId,
          timestamp: formatUtcTimestamp(now),
          cameraZone: config.cameraZone,
          threatType: payload.threatType,
          confidence: payload.confidence,
          department: payload.department,
          snapshotFilename: `${stamp}_${safeZone}_${payload.threatType}.jpg`,
          snapshotDataUrl: payload.snapshotDataUrl,
          dispatchStatus: config.dryRunAlerts ? 'DRY_RUN' : 'SENT',
          emailRecipient,
          emailStatus,
          inferenceMode: config.useSahi ? 'SAHI' : 'YOLO',
          device: 'MPS',
        };
        return [newRecord, ...prev];
      });
      setLastRefreshedLabel(
        now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
      );
    },
    [
      config.cameraZone,
      config.departmentEmails,
      config.dryRunAlerts,
      config.emailAlertsEnabled,
      config.useSahi,
    ],
  );

  const handleDownloadBundle = () => {
    const script = buildMacSetupScript(pythonFiles);
    downloadTextFile('setup_threat_detection_system.sh', script, 'text/x-shellscript;charset=utf-8');
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Strict 3-Zone Top Navigation Bar (Desktop) + Clean Mobile Reflow */}
      <header className="sticky top-0 z-30 bg-white border-b border-slate-200">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-4 md:gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('command');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            SentinelWatch
          </a>

          <nav aria-label="Primary sections" className="hidden md:flex items-center gap-6">
            {(
              [
                { id: 'command', label: 'Command Center' },
                { id: 'demo', label: 'Demo Video' },
                { id: 'source', label: 'Python Source' },
                { id: 'config', label: 'Routing & Config' },
              ] as const
            ).map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'border-slate-900 text-slate-900'
                      : 'border-transparent text-slate-500 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={handleDownloadBundle}
              className="inline-flex items-center gap-1.5 px-3 sm:px-3.5 py-2 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Download Setup Script</span>
              <span className="sm:hidden">Download Script</span>
            </button>
          </div>
        </div>
      </header>

      {/* Mobile Section Navigation (non-sticky to stay well under 15% sticky height cap) */}
      <nav
        aria-label="Mobile sections"
        className="md:hidden bg-white border-b border-slate-200 px-4 flex items-center gap-4 overflow-x-auto"
      >
        {(
          [
            { id: 'command', label: 'Command Center' },
            { id: 'demo', label: 'Demo Video' },
            { id: 'source', label: 'Python Source' },
            { id: 'config', label: 'Routing & Config' },
          ] as const
        ).map((item) => {
          const active = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveTab(item.id)}
              aria-current={active ? 'page' : undefined}
              className={`py-2.5 text-xs font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                active
                  ? 'border-slate-900 text-slate-900'
                  : 'border-transparent text-slate-500 hover:text-slate-900'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>

      {/* Main Content Container */}
      <main id="top" className="max-w-[1380px] w-full mx-auto px-4 sm:px-6 py-6 flex-1 space-y-6">
        {/* Page Heading */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-xl sm:text-2xl font-bold tracking-tight text-slate-900">
              Automated Public-Space Threat Detection & Response
            </h1>
            <p className="text-xs sm:text-sm text-slate-600 mt-1">
              Apple Silicon MPS · Ultralytics YOLO & SAHI · SQLite Incident Ledger · Multi-Department Dispatch
            </p>
          </div>
        </div>

        {/* 4-Column Tabular KPI Strip (Mirrors dashboard.py) */}
        <section aria-label="Key Performance Indicators" className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
            <p className="text-xs font-medium text-slate-500">Total Threats</p>
            <p
              data-testid="kpi-total-threats"
              className="text-2xl font-bold text-slate-900 mt-1 font-mono tabular-nums"
            >
              {kpis.totalThreats}
            </p>
            <p className="text-xs text-slate-500 mt-1">Logged in incidents.db</p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
            <p className="text-xs font-medium text-slate-500">Active Zones</p>
            <p
              data-testid="kpi-active-zones"
              className="text-2xl font-bold text-slate-900 mt-1 font-mono tabular-nums"
            >
              {kpis.activeZones}
            </p>
            <p className="text-xs text-slate-500 mt-1">Monitored camera sectors</p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
            <p className="text-xs font-medium text-slate-500">Most Frequent Threat</p>
            <p
              data-testid="kpi-most-frequent"
              className="text-xl sm:text-2xl font-bold text-slate-900 mt-1 truncate"
            >
              {kpis.mostFrequentThreat}
            </p>
            <p className="text-xs text-slate-500 mt-1">Across all logged events</p>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg px-4 py-3.5">
            <p className="text-xs font-medium text-slate-500">Departments Alerted</p>
            <p
              data-testid="kpi-departments-alerted"
              className="text-2xl font-bold text-slate-900 mt-1 font-mono tabular-nums"
            >
              {kpis.departmentsAlerted}
            </p>
            <p className="text-xs text-slate-500 mt-1">Routed emergency agencies</p>
          </div>
        </section>

        {/* Active View Content */}
        {activeTab === 'command' && (
          <div className="space-y-6">
            <TacticalHudViewport
              config={config}
              onToggleSahi={() => setConfig((prev) => ({ ...prev, useSahi: !prev.useSahi }))}
              onIncidentTriggered={handleIncidentTriggered}
            />
            <IncidentLedger
              incidents={incidents}
              senderEmail={config.senderEmail}
              autoRefresh={autoRefresh}
              onToggleAutoRefresh={() => setAutoRefresh((prev) => !prev)}
              lastRefreshedLabel={lastRefreshedLabel}
              onManualRefresh={handleManualRefresh}
            />
          </div>
        )}

        {activeTab === 'demo' && <DemoVideoPlayer />}

        {activeTab === 'source' && <PythonSourceExplorer files={pythonFiles} />}

        {activeTab === 'config' && (
          <ConfigRoutingView config={config} onChange={setConfig} />
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1380px] mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
          <span>SentinelWatch Local Python Suite · config.py · alert_dispatcher.py · detector_engine.py · dashboard.py</span>
          <span>macOS Apple Silicon (MPS / CUDA / CPU)</span>
        </div>
      </footer>
    </div>
  );
}
