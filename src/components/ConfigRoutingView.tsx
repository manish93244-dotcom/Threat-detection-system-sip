import React from 'react';
import { RotateCcw } from 'lucide-react';
import {
  DEFAULT_CONFIG,
  DEPARTMENT_ACCENTS,
  DEPARTMENT_ROUTING,
  formatThreatLabel,
  type DepartmentName,
  type SystemConfig,
} from '../lib/threatEngine';

interface ConfigRoutingViewProps {
  config: SystemConfig;
  onChange: (next: SystemConfig) => void;
}

export const ConfigRoutingView: React.FC<ConfigRoutingViewProps> = ({ config, onChange }) => {
  const groupedDepartments = Object.entries(DEPARTMENT_ROUTING).reduce<
    Record<DepartmentName, string[]>
  >(
    (acc, [threat, dept]) => {
      acc[dept].push(threat);
      return acc;
    },
    {
      'Police & Armed Security': [],
      'Fire & Rescue Brigade': [],
      'Medical & Ambulance Unit': [],
      'Bomb Squad & Control Room': [],
      'Central Security Command': [],
    },
  );

  const activeAgencies = (Object.entries(groupedDepartments) as Array<[DepartmentName, string[]]>)
    .filter(([, classes]) => classes.length > 0);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Live config.py editor */}
      <section className="lg:col-span-7 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Runtime Parameters (config.py)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Changes apply immediately to both the live HUD simulator and the exported config.py file.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onChange({ ...DEFAULT_CONFIG })}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Reset Defaults</span>
          </button>
        </div>

        <div className="p-5 space-y-5">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label
                htmlFor="cfg-camera-source"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Camera Source (Index, RTSP URL, or Path)
              </label>
              <input
                id="cfg-camera-source"
                type="text"
                value={config.cameraSource}
                onChange={(e) => onChange({ ...config, cameraSource: e.target.value })}
                className="w-full px-3 py-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
              />
            </div>

            <div>
              <label
                htmlFor="cfg-camera-zone"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Camera Zone Name
              </label>
              <input
                id="cfg-camera-zone"
                type="text"
                value={config.cameraZone}
                onChange={(e) => onChange({ ...config, cameraZone: e.target.value })}
                className="w-full px-3 py-2 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-2 border-t border-slate-100">
            <div>
              <label
                htmlFor="cfg-confidence"
                className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5 tabular-nums"
              >
                <span>Confidence Threshold</span>
                <span className="font-mono text-slate-900">{config.confidenceThreshold.toFixed(2)}</span>
              </label>
              <input
                id="cfg-confidence"
                type="range"
                min={0.15}
                max={0.95}
                step={0.05}
                value={config.confidenceThreshold}
                onChange={(e) =>
                  onChange({ ...config, confidenceThreshold: Number(e.target.value) })
                }
                className="w-full accent-slate-900"
              />
            </div>

            <div>
              <label
                htmlFor="cfg-persistence"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Persistence Frames (N)
              </label>
              <input
                id="cfg-persistence"
                type="number"
                min={1}
                max={30}
                value={config.persistenceFrames}
                onChange={(e) =>
                  onChange({
                    ...config,
                    persistenceFrames: Math.max(1, Math.min(30, Number(e.target.value) || 1)),
                  })
                }
                className="w-full px-3 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
              />
            </div>

            <div>
              <label
                htmlFor="cfg-cooldown"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Alert Cooldown (seconds)
              </label>
              <input
                id="cfg-cooldown"
                type="number"
                min={1}
                max={300}
                value={config.alertCooldownSeconds}
                onChange={(e) =>
                  onChange({
                    ...config,
                    alertCooldownSeconds: Math.max(1, Math.min(300, Number(e.target.value) || 1)),
                  })
                }
                className="w-full px-3 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-slate-100">
            <label className="flex items-start gap-3 p-3 rounded-md border border-slate-200 cursor-pointer hover:bg-slate-50">
              <input
                type="checkbox"
                checked={config.useSahi}
                onChange={(e) => onChange({ ...config, useSahi: e.target.checked })}
                className="mt-0.5 accent-slate-900"
              />
              <span>
                <span className="block text-xs font-semibold text-slate-900">
                  Enable SAHI Sliced Inference
                </span>
                <span className="block text-xs text-slate-500 mt-0.5">
                  Uses get_sliced_prediction ({config.sahiSliceSize}x{config.sahiSliceSize} tiles) for small objects in crowded scenes.
                </span>
              </span>
            </label>

            <label className="flex items-start gap-3 p-3 rounded-md border border-slate-200 cursor-pointer hover:bg-slate-50">
              <input
                type="checkbox"
                checked={config.dryRunAlerts}
                onChange={(e) => onChange({ ...config, dryRunAlerts: e.target.checked })}
                className="mt-0.5 accent-slate-900"
              />
              <span>
                <span className="block text-xs font-semibold text-slate-900">
                  DRY_RUN_ALERTS Fallback Mode
                </span>
                <span className="block text-xs text-slate-500 mt-0.5">
                  Logs to SQLite, archives snapshots, and prints formatted terminal alerts without Telegram tokens.
                </span>
              </span>
            </label>
          </div>
        </div>
      </section>

      {/* Right: Multi-Department Routing Dictionary */}
      <section className="lg:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">
            Multi-Department Routing Matrix
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Exact class-to-agency mappings enforced by alert_dispatcher.py.
          </p>
        </div>

        <div className="divide-y divide-slate-100">
          {activeAgencies.map(([dept, classes]) => {
            const accent = DEPARTMENT_ACCENTS[dept];
            return (
              <div key={dept} className="px-5 py-4">
                <div className="flex items-center justify-between gap-2">
                  <h3 className={`text-xs font-semibold ${accent.textClass}`}>{dept}</h3>
                  <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                    {classes.length} {classes.length === 1 ? 'class' : 'classes'}
                  </span>
                </div>
                <p className="text-xs text-slate-600 mt-1.5 font-mono leading-relaxed">
                  {classes.map((cls) => cls).join(' · ')}
                </p>
                <p className="text-[11px] text-slate-500 mt-1">
                  Display labels: {classes.map(formatThreatLabel).join(', ')}
                </p>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
