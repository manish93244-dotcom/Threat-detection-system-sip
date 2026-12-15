import React, { useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderTree, Terminal } from 'lucide-react';
import {
  downloadTextFile,
  FOLDER_TREE,
  TERMINAL_COMMANDS,
  type PythonProjectFile,
} from '../lib/pythonFiles';

interface PythonSourceExplorerProps {
  files: PythonProjectFile[];
}

export const PythonSourceExplorer: React.FC<PythonSourceExplorerProps> = ({ files }) => {
  const [activeId, setActiveId] = useState<PythonProjectFile['id']>('config.py');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const activeFile = files.find((f) => f.id === activeId) ?? files[0];
  const lines = activeFile.content.split('\n');

  const handleCopy = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Fallback for restricted iframe clipboard permissions
      const textarea = document.createElement('textarea');
      textarea.value = text;
      textarea.style.position = 'fixed';
      textarea.style.opacity = '0';
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand('copy');
      document.body.removeChild(textarea);
    }
    setCopiedKey(key);
    window.setTimeout(() => {
      setCopiedKey((current) => (current === key ? null : current));
    }, 1800);
  };

  return (
    <div className="space-y-6">
      {/* Top Row: Folder Tree + Launch Commands */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5 flex flex-col">
          <div className="flex items-center gap-2 mb-3">
            <FolderTree className="w-4 h-4 text-slate-700" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-900">Project Folder Structure</h2>
          </div>
          <pre className="bg-slate-900 text-slate-100 font-mono text-xs leading-relaxed p-4 rounded-md overflow-x-auto flex-1">
            {FOLDER_TREE}
          </pre>
        </section>

        <section className="lg:col-span-6 bg-white border border-slate-200 rounded-lg p-5 flex flex-col justify-between gap-4">
          <div className="flex items-center gap-2">
            <Terminal className="w-4 h-4 text-slate-700" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-900">
              macOS Apple Silicon Launch Commands
            </h2>
          </div>

          <div className="space-y-3">
            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-medium text-slate-600">
                  1. Start Real-Time Threat Detector (Terminal 1)
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('cmd-detector', TERMINAL_COMMANDS.detectorDefault)}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  {copiedKey === 'cmd-detector' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-emerald-300 font-mono text-xs px-3.5 py-2.5 rounded-md overflow-x-auto">
                {TERMINAL_COMMANDS.detectorDefault}
              </pre>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-medium text-slate-600">
                  2. Launch Streamlit Command Center (Terminal 2)
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('cmd-dashboard', TERMINAL_COMMANDS.dashboard)}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  {copiedKey === 'cmd-dashboard' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-sky-300 font-mono text-xs px-3.5 py-2.5 rounded-md overflow-x-auto">
                {TERMINAL_COMMANDS.dashboard}
              </pre>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-medium text-slate-600">
                  3. Enable Live Automated Gmail Alerts (macOS Terminal)
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('cmd-gmail', TERMINAL_COMMANDS.liveGmail)}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  {copiedKey === 'cmd-gmail' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-amber-200 font-mono text-xs px-3.5 py-2.5 rounded-md overflow-x-auto">
                {TERMINAL_COMMANDS.liveGmail}
              </pre>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-medium text-slate-600">
                  4. Upgrade Accuracy (YOLO-World v2 & Custom 2-Stage Training)
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('cmd-train', TERMINAL_COMMANDS.advancedModel)}
                  className="text-xs font-medium text-slate-600 hover:text-slate-900 cursor-pointer"
                >
                  {copiedKey === 'cmd-train' ? 'Copied' : 'Copy'}
                </button>
              </div>
              <pre className="bg-slate-900 text-violet-200 font-mono text-xs px-3.5 py-2.5 rounded-md overflow-x-auto">
                {TERMINAL_COMMANDS.advancedModel}
              </pre>
            </div>
          </div>
        </section>
      </div>

      {/* Main Code Explorer */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="grid grid-cols-1 lg:grid-cols-12">
          {/* File Sidebar */}
          <aside className="lg:col-span-3 border-b lg:border-b-0 lg:border-r border-slate-200 bg-slate-50 p-3">
            <p className="text-xs font-semibold text-slate-500 px-2 py-1.5">
              Python Modules ({files.length})
            </p>
            <div className="space-y-1 mt-1" role="tablist" aria-label="Python source files">
              {files.map((file) => {
                const isSelected = file.id === activeFile.id;
                return (
                  <button
                    key={file.id}
                    type="button"
                    role="tab"
                    aria-selected={isSelected}
                    onClick={() => setActiveId(file.id)}
                    className={`w-full text-left px-3 py-2.5 rounded-md transition-colors cursor-pointer ${
                      isSelected
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-700 hover:bg-slate-200/70'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <FileCode2 className="w-4 h-4 shrink-0" aria-hidden="true" />
                      <span className="font-mono text-xs font-medium truncate">
                        {file.filename}
                      </span>
                    </div>
                    <p
                      className={`text-[11px] mt-1 leading-snug ${
                        isSelected ? 'text-slate-300' : 'text-slate-500'
                      }`}
                    >
                      {file.role}
                    </p>
                  </button>
                );
              })}
            </div>
          </aside>

          {/* Code Display */}
          <div className="lg:col-span-9 flex flex-col min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200 bg-white">
              <div className="min-w-0">
                <h3 className="font-mono text-sm font-semibold text-slate-900">
                  {activeFile.filename}
                </h3>
                <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
                  {activeFile.summary} · {lines.length} lines
                </p>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={() => handleCopy(activeFile.id, activeFile.content)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap cursor-pointer"
                >
                  {copiedKey === activeFile.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                      <span>Copied</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Copy Code</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => downloadTextFile(activeFile.filename, activeFile.content)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap cursor-pointer"
                >
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Download {activeFile.filename}</span>
                </button>
              </div>
            </div>

            <div className="bg-slate-950 text-slate-100 overflow-auto max-h-[600px]">
              <pre className="p-4 font-mono text-xs leading-5">
                {lines.map((line, index) => (
                  <div key={index} className="flex">
                    <span className="w-10 pr-4 text-right select-none text-slate-600 tabular-nums shrink-0">
                      {index + 1}
                    </span>
                    <code className="whitespace-pre text-slate-100">{line || ' '}</code>
                  </div>
                ))}
              </pre>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
