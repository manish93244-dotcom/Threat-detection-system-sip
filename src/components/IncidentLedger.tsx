import React, { useMemo, useState } from 'react';
import { Download, Eye, Mail, RefreshCw, Search, X } from 'lucide-react';
import {
  DEPARTMENT_ACCENTS,
  filterIncidents,
  formatSecurityAlertEmailPreview,
  formatTerminalDispatchLog,
  formatThreatLabel,
  type IncidentFilters,
  type IncidentRecord,
} from '../lib/threatEngine';
import { downloadTextFile } from '../lib/pythonFiles';

interface IncidentLedgerProps {
  incidents: IncidentRecord[];
  senderEmail: string;
  autoRefresh: boolean;
  onToggleAutoRefresh: () => void;
  lastRefreshedLabel: string;
  onManualRefresh: () => void;
}

export const IncidentLedger: React.FC<IncidentLedgerProps> = ({
  incidents,
  senderEmail,
  autoRefresh,
  onToggleAutoRefresh,
  lastRefreshedLabel,
  onManualRefresh,
}) => {
  const [filters, setFilters] = useState<IncidentFilters>({
    department: 'ALL',
    threatType: 'ALL',
    cameraZone: 'ALL',
    minConfidence: 0,
    searchQuery: '',
  });
  const [selectedIncident, setSelectedIncident] = useState<IncidentRecord | null>(null);

  const uniqueDepartments = useMemo(
    () => Array.from(new Set(incidents.map((i) => i.department))).sort(),
    [incidents],
  );
  const uniqueThreats = useMemo(
    () => Array.from(new Set(incidents.map((i) => i.threatType))).sort(),
    [incidents],
  );
  const uniqueZones = useMemo(
    () => Array.from(new Set(incidents.map((i) => i.cameraZone))).sort(),
    [incidents],
  );

  const filtered = useMemo(() => filterIncidents(incidents, filters), [incidents, filters]);

  const hasActiveFilters =
    filters.department !== 'ALL' ||
    filters.threatType !== 'ALL' ||
    filters.cameraZone !== 'ALL' ||
    filters.minConfidence > 0 ||
    filters.searchQuery.trim() !== '';

  const handleResetFilters = () => {
    setFilters({
      department: 'ALL',
      threatType: 'ALL',
      cameraZone: 'ALL',
      minConfidence: 0,
      searchQuery: '',
    });
  };

  const handleExportCsv = () => {
    const header = [
      'id',
      'timestamp',
      'camera_zone',
      'threat_type',
      'confidence',
      'department',
      'email_recipient',
      'email_status',
      'snapshot_path',
      'dispatch_status',
      'inference_mode',
      'device',
    ];
    const rows = filtered.map((inc) =>
      [
        inc.id,
        `"${inc.timestamp}"`,
        `"${inc.cameraZone}"`,
        inc.threatType,
        inc.confidence.toFixed(4),
        `"${inc.department}"`,
        `"${inc.emailRecipient}"`,
        inc.emailStatus,
        `"evidence_snapshots/${inc.snapshotFilename}"`,
        inc.dispatchStatus,
        inc.inferenceMode,
        inc.device,
      ].join(','),
    );
    downloadTextFile(
      'incidents_export.csv',
      [header.join(','), ...rows].join('\n'),
      'text/csv;charset=utf-8',
    );
  };

  const emailPreview = selectedIncident
    ? formatSecurityAlertEmailPreview(selectedIncident, senderEmail)
    : null;

  return (
    <section
      aria-label="SQLite Incident Ledger"
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Incident Ledger (incidents.db)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
            Showing {filtered.length} of {incidents.length} logged incidents · Synced {lastRefreshedLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onToggleAutoRefresh}
            aria-pressed={autoRefresh}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
              autoRefresh
                ? 'bg-slate-900 text-white border-slate-900'
                : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
            }`}
          >
            Auto-Refresh: {autoRefresh ? 'On' : 'Off'}
          </button>

          <button
            type="button"
            onClick={onManualRefresh}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Refresh</span>
          </button>

          <button
            type="button"
            onClick={handleExportCsv}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      {/* Filter Bar */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3 px-4 py-3 bg-slate-50 border-b border-slate-200">
        <div className="relative">
          <label htmlFor="incident-search" className="sr-only">
            Search incidents
          </label>
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            id="incident-search"
            type="text"
            value={filters.searchQuery}
            onChange={(e) => setFilters((f) => ({ ...f, searchQuery: e.target.value }))}
            placeholder="Search threat, zone, email..."
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-900/15 focus:border-slate-500"
          />
        </div>

        <div>
          <label htmlFor="filter-department" className="sr-only">
            Filter by Department
          </label>
          <select
            id="filter-department"
            value={filters.department}
            onChange={(e) => setFilters((f) => ({ ...f, department: e.target.value }))}
            className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
          >
            <option value="ALL">All Departments</option>
            {uniqueDepartments.map((dept) => (
              <option key={dept} value={dept}>
                {dept}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="filter-threat" className="sr-only">
            Filter by Threat Class
          </label>
          <select
            id="filter-threat"
            value={filters.threatType}
            onChange={(e) => setFilters((f) => ({ ...f, threatType: e.target.value }))}
            className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
          >
            <option value="ALL">All Threat Types</option>
            {uniqueThreats.map((threat) => (
              <option key={threat} value={threat}>
                {formatThreatLabel(threat)}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label htmlFor="filter-zone" className="sr-only">
            Filter by Camera Zone
          </label>
          <select
            id="filter-zone"
            value={filters.cameraZone}
            onChange={(e) => setFilters((f) => ({ ...f, cameraZone: e.target.value }))}
            className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md text-slate-800 focus:outline-none focus:ring-2 focus:ring-slate-900/15"
          >
            <option value="ALL">All Camera Zones</option>
            {uniqueZones.map((zone) => (
              <option key={zone} value={zone}>
                {zone}
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-center justify-between gap-2">
          <label htmlFor="filter-confidence" className="text-xs text-slate-600 whitespace-nowrap tabular-nums">
            Min Conf: {Math.round(filters.minConfidence * 100)}%
          </label>
          <input
            id="filter-confidence"
            type="range"
            min={0}
            max={95}
            step={5}
            value={Math.round(filters.minConfidence * 100)}
            onChange={(e) =>
              setFilters((f) => ({ ...f, minConfidence: Number(e.target.value) / 100 }))
            }
            className="w-full accent-slate-900"
          />
          {hasActiveFilters && (
            <button
              type="button"
              onClick={handleResetFilters}
              className="text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap cursor-pointer"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Data Table */}
      {filtered.length === 0 ? (
        <div className="px-6 py-12 text-center">
          <p className="text-sm font-medium text-slate-800">No matching incidents found</p>
          <p className="text-xs text-slate-500 mt-1">
            Trigger a threat simulation above or clear active filters to view logged alerts.
          </p>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={handleResetFilters}
              className="mt-3 px-3.5 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors cursor-pointer"
            >
              Clear All Filters
            </button>
          )}
        </div>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-white text-[11px] font-semibold text-slate-500">
                <th className="py-2.5 px-4">ID</th>
                <th className="py-2.5 px-4">Timestamp</th>
                <th className="py-2.5 px-4">Threat</th>
                <th className="py-2.5 px-4 text-right">Conf</th>
                <th className="py-2.5 px-4">Routed Department</th>
                <th className="py-2.5 px-4">Department Gmail</th>
                <th className="py-2.5 px-4">Email Status</th>
                <th className="py-2.5 px-4">Zone</th>
                <th className="py-2.5 px-4 text-right">Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-xs">
              {filtered.map((inc) => {
                const deptStyle = DEPARTMENT_ACCENTS[inc.department];
                return (
                  <tr key={inc.id} className="hover:bg-slate-50 transition-colors">
                    <td className="py-2.5 px-4 font-mono text-slate-600 tabular-nums whitespace-nowrap">
                      #{inc.id}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-600 tabular-nums whitespace-nowrap">
                      {inc.timestamp}
                    </td>
                    <td className="py-2.5 px-4 font-medium text-slate-900 whitespace-nowrap">
                      {formatThreatLabel(inc.threatType)}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-900 text-right tabular-nums whitespace-nowrap">
                      {(inc.confidence * 100).toFixed(1)}%
                    </td>
                    <td className={`py-2.5 px-4 font-medium whitespace-nowrap ${deptStyle.textClass}`}>
                      {inc.department}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-700 whitespace-nowrap">
                      {inc.emailRecipient}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-700 whitespace-nowrap">
                      {inc.emailStatus}
                    </td>
                    <td className="py-2.5 px-4 text-slate-700 whitespace-nowrap">
                      {inc.cameraZone}
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => setSelectedIncident(inc)}
                        aria-label={`Inspect evidence for incident #${inc.id}`}
                        className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-100 transition-colors cursor-pointer"
                      >
                        <Eye className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* Evidence Snapshot & Automated Security Alert Email Inspector Modal */}
      {selectedIncident && emailPreview && (
        <div
          role="dialog"
          aria-modal="true"
          aria-labelledby="evidence-modal-title"
          className="fixed inset-0 z-50 bg-slate-950/60 flex items-center justify-center p-4"
          onClick={() => setSelectedIncident(null)}
        >
          <div
            className="bg-white border border-slate-200 rounded-lg max-w-2xl w-full overflow-hidden shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-slate-200">
              <div>
                <h3 id="evidence-modal-title" className="text-sm font-semibold text-slate-900">
                  Incident #{selectedIncident.id} · {formatThreatLabel(selectedIncident.threatType)}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  {selectedIncident.department} · {selectedIncident.cameraZone} · {(selectedIncident.confidence * 100).toFixed(1)}%
                </p>
              </div>
              <button
                type="button"
                onClick={() => setSelectedIncident(null)}
                aria-label="Close evidence inspector"
                className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md hover:bg-slate-100 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="p-5 space-y-4 max-h-[80vh] overflow-y-auto">
              {/* Evidence Preview */}
              <div className="bg-slate-950 rounded-md overflow-hidden border border-slate-200">
                {selectedIncident.snapshotDataUrl ? (
                  <img
                    src={selectedIncident.snapshotDataUrl}
                    alt={`Annotated evidence snapshot for ${selectedIncident.threatType} in ${selectedIncident.cameraZone}`}
                    referrerPolicy="no-referrer"
                    className="w-full h-auto block"
                  />
                ) : (
                  <div className="aspect-video w-full flex flex-col items-center justify-center p-6 text-center bg-slate-900">
                    <div className="w-full max-w-sm border border-dashed border-slate-600 rounded p-4 text-left font-mono text-xs text-slate-200 space-y-1.5">
                      <p className="text-slate-400">SAVED SNAPSHOT ARTIFACT</p>
                      <p className="text-white font-semibold">
                        {selectedIncident.threatType.toUpperCase()} ({(selectedIncident.confidence * 100).toFixed(1)}%)
                      </p>
                      <p className="text-slate-300">Zone: {selectedIncident.cameraZone}</p>
                      <p className="text-slate-300">Agency: {selectedIncident.department}</p>
                      <p className="text-slate-400 truncate">
                        evidence_snapshots/{selectedIncident.snapshotFilename}
                      </p>
                    </div>
                  </div>
                )}
              </div>

              {/* Automated Gmail Security Alert Preview */}
              <div className="border border-slate-200 rounded-md overflow-hidden">
                <div className="flex items-center justify-between px-3.5 py-2.5 bg-slate-50 border-b border-slate-200">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                    <Mail className="w-3.5 h-3.5 text-red-700" aria-hidden="true" />
                    <span>Automated Gmail Security Alert ({selectedIncident.emailStatus})</span>
                  </span>
                  <span className="font-mono text-[11px] text-slate-500">
                    {emailPreview.priority}
                  </span>
                </div>
                <div className="p-3.5 text-xs space-y-1.5 bg-white">
                  <div className="grid grid-cols-12 gap-2">
                    <span className="col-span-2 text-slate-500 font-medium">From</span>
                    <span className="col-span-10 font-mono text-slate-900">{emailPreview.from}</span>
                  </div>
                  <div className="grid grid-cols-12 gap-2">
                    <span className="col-span-2 text-slate-500 font-medium">To</span>
                    <span className="col-span-10 font-mono font-semibold text-slate-900">{emailPreview.to}</span>
                  </div>
                  <div className="grid grid-cols-12 gap-2">
                    <span className="col-span-2 text-slate-500 font-medium">Subject</span>
                    <span className="col-span-10 font-medium text-red-700">{emailPreview.subject}</span>
                  </div>
                  <div className="grid grid-cols-12 gap-2">
                    <span className="col-span-2 text-slate-500 font-medium">Attach</span>
                    <span className="col-span-10 font-mono text-slate-600">{emailPreview.attachment}</span>
                  </div>
                </div>
                <pre className="bg-slate-900 text-slate-100 font-mono text-[11px] leading-relaxed p-3.5 overflow-x-auto border-t border-slate-200">
                  {emailPreview.body}
                </pre>
              </div>

              {/* Formatted Terminal Dispatch Output */}
              <div>
                <h4 className="text-xs font-semibold text-slate-700 mb-1.5">
                  Terminal Dispatch Record
                </h4>
                <pre className="bg-slate-900 text-slate-100 font-mono text-[11px] leading-relaxed p-3.5 rounded-md overflow-x-auto">
                  {formatTerminalDispatchLog(selectedIncident)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
