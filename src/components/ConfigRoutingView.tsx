import React from 'react';
import { Mail, RotateCcw } from 'lucide-react';
import {
  DEFAULT_CONFIG,
  DEFAULT_DEPARTMENT_EMAILS,
  DEPARTMENT_ACCENTS,
  DEPARTMENT_ROUTING,
  formatThreatLabel,
  isValidEmail,
  type DepartmentName,
  type SystemConfig,
} from '../lib/threatEngine';

interface ConfigRoutingViewProps {
  config: SystemConfig;
  onChange: (next: SystemConfig) => void;
}

const DEPARTMENT_ORDER: DepartmentName[] = [
  'Police & Armed Security',
  'Fire & Rescue Brigade',
  'Medical & Ambulance Unit',
  'Bomb Squad & Control Room',
  'Central Security Command',
];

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

  const handleDepartmentEmailChange = (dept: DepartmentName, value: string) => {
    onChange({
      ...config,
      departmentEmails: {
        ...config.departmentEmails,
        [dept]: value,
      },
    });
  };

  const senderValid = config.senderEmail.trim() === '' || isValidEmail(config.senderEmail);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      {/* Left: Runtime & Gmail SMTP Settings */}
      <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Runtime & Gmail SMTP Settings (config.py)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Changes update both the live HUD simulator and the exported config.py module.
            </p>
          </div>
          <button
            type="button"
            onClick={() =>
              onChange({
                ...DEFAULT_CONFIG,
                departmentEmails: { ...DEFAULT_DEPARTMENT_EMAILS },
              })
            }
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

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 pt-3 border-t border-slate-100">
            <div>
              <label
                htmlFor="cfg-confidence"
                className="flex items-center justify-between text-xs font-medium text-slate-700 mb-1.5 tabular-nums"
              >
                <span>Confidence</span>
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
                Alert Cooldown (sec)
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

          {/* Sender Gmail Configuration */}
          <div className="pt-3 border-t border-slate-100 space-y-3">
            <div>
              <label
                htmlFor="cfg-sender-email"
                className="block text-xs font-medium text-slate-700 mb-1.5"
              >
                Sender Gmail Address (SMTP_SENDER_EMAIL)
              </label>
              <input
                id="cfg-sender-email"
                type="email"
                value={config.senderEmail}
                onChange={(e) => onChange({ ...config, senderEmail: e.target.value })}
                placeholder="your.alerts.account@gmail.com"
                aria-invalid={!senderValid}
                className={`w-full px-3 py-2 text-xs font-mono bg-white border rounded-md text-slate-900 focus:outline-none focus:ring-2 ${
                  senderValid
                    ? 'border-slate-300 focus:ring-slate-900/15'
                    : 'border-red-500 focus:ring-red-500/20'
                }`}
              />
              {!senderValid ? (
                <p className="text-[11px] text-red-600 mt-1">
                  Enter a valid Gmail address (for example, security.alerts@gmail.com).
                </p>
              ) : (
                <p className="text-[11px] text-slate-500 mt-1">
                  Uses Gmail SMTP SSL (smtp.gmail.com:465). Export your 16-character Google App Password in your Mac terminal as <code className="font-mono text-slate-700">SMTP_APP_PASSWORD</code> (never stored in code).
                </p>
              )}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <label className="flex items-start gap-2.5 p-3 rounded-md border border-slate-200 cursor-pointer hover:bg-slate-50">
                <input
                  type="checkbox"
                  checked={config.emailAlertsEnabled}
                  onChange={(e) => onChange({ ...config, emailAlertsEnabled: e.target.checked })}
                  className="mt-0.5 accent-slate-900"
                />
                <span>
                  <span className="block text-xs font-semibold text-slate-900">
                    Gmail Alerts
                  </span>
                  <span className="block text-[11px] text-slate-500 mt-0.5">
                    Send HTML + JPEG alert email per agency.
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-2.5 p-3 rounded-md border border-slate-200 cursor-pointer hover:bg-slate-50">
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
                  <span className="block text-[11px] text-slate-500 mt-0.5">
                    {config.sahiSliceSize}x{config.sahiSliceSize} overlapping tiles.
                  </span>
                </span>
              </label>

              <label className="flex items-start gap-2.5 p-3 rounded-md border border-slate-200 cursor-pointer hover:bg-slate-50">
                <input
                  type="checkbox"
                  checked={config.dryRunAlerts}
                  onChange={(e) => onChange({ ...config, dryRunAlerts: e.target.checked })}
                  className="mt-0.5 accent-slate-900"
                />
                <span>
                  <span className="block text-xs font-semibold text-slate-900">
                    DRY_RUN_ALERTS
                  </span>
                  <span className="block text-[11px] text-slate-500 mt-0.5">
                    Log & preview without sending live mail.
                  </span>
                </span>
              </label>
            </div>
          </div>
        </div>
      </section>

      {/* Right: Multi-Department Gmail Routing Directory */}
      <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Department Gmail Routing Directory
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Enter the Gmail address for each department. Every verified threat emails its mapped agency automatically.
            </p>
          </div>
          <Mail className="w-4 h-4 text-slate-500 shrink-0" aria-hidden="true" />
        </div>

        <div className="divide-y divide-slate-100">
          {DEPARTMENT_ORDER.map((dept) => {
            const classes = groupedDepartments[dept];
            const accent = DEPARTMENT_ACCENTS[dept];
            const emailVal = config.departmentEmails[dept] ?? '';
            const valid = isValidEmail(emailVal);
            const inputId = `dept-email-${accent.code.toLowerCase()}`;

            return (
              <div key={dept} className="px-5 py-3.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor={inputId}
                    className={`text-xs font-semibold ${accent.textClass}`}
                  >
                    {dept}
                  </label>
                  <span className="font-mono text-[11px] text-slate-500">
                    {classes.length > 0
                      ? classes.map((c) => formatThreatLabel(c)).join(' · ')
                      : 'Fallback / Unmapped'}
                  </span>
                </div>

                <input
                  id={inputId}
                  type="email"
                  value={emailVal}
                  onChange={(e) => handleDepartmentEmailChange(dept, e.target.value)}
                  aria-invalid={!valid}
                  placeholder={`Enter Gmail for ${dept}`}
                  className={`w-full px-3 py-1.5 text-xs font-mono bg-white border rounded-md text-slate-900 focus:outline-none focus:ring-2 ${
                    valid
                      ? 'border-slate-300 focus:ring-slate-900/15'
                      : 'border-red-500 focus:ring-red-500/20'
                  }`}
                />
                {!valid && (
                  <p className="text-[11px] text-red-600">
                    Provide a valid recipient Gmail address for {dept}.
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
