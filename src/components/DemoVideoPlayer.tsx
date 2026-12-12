import React, { useRef, useState } from 'react';
import { Download, Play } from 'lucide-react';

interface VideoChapter {
  timeSec: number;
  label: string;
  title: string;
  detail: string;
}

const DEMO_CHAPTERS: VideoChapter[] = [
  {
    timeSec: 0,
    label: '00:00',
    title: 'Command Center & Live HUD',
    detail: 'Initial 4 KPIs, animated concourse feed, MPS device telemetry, and YOLO inference at 32.4 FPS.',
  },
  {
    timeSec: 8,
    label: '00:08',
    title: 'Fire Alert & SAHI 3x2 Grid',
    detail: '5-frame persistence confirms Fire (91%), increments Total Threats, starts 30s cooldown, and enables SAHI slicing.',
  },
  {
    timeSec: 16,
    label: '00:16',
    title: 'Knife Dispatch & SQLite Ledger',
    detail: 'Knife (88%) triggers crimson Police & Armed Security banner and logs new incidents into incidents.db.',
  },
  {
    timeSec: 23,
    label: '00:23',
    title: 'Department Filter & Evidence Modal',
    detail: 'Filters the incident table by Fire & Rescue Brigade and inspects the annotated snapshot plus dry-run dispatch log.',
  },
];

export const DemoVideoPlayer: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [activeChapter, setActiveChapter] = useState<number>(0);

  const handleSeek = (chapterIndex: number, seconds: number) => {
    setActiveChapter(chapterIndex);
    const el = videoRef.current;
    if (!el) return;
    el.currentTime = seconds;
    el.play().catch(() => {});
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <section
        aria-label="Recorded Demo Walkthrough"
        className="lg:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden"
      >
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-200">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              System Output Walkthrough Video
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 tabular-nums">
              WebM (1440x900) · Live HUD, SAHI Slicing, Persistence, Cooldown & Evidence Inspector
            </p>
          </div>

          <a
            href="/demo/sentinelwatch_demo.webm"
            download="sentinelwatch_demo.webm"
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Download Video (.webm)</span>
          </a>
        </div>

        <div className="bg-slate-950 aspect-video w-full">
          <video
            ref={videoRef}
            src="/demo/sentinelwatch_demo.webm"
            controls
            playsInline
            preload="metadata"
            data-testid="demo-walkthrough-video"
            className="w-full h-full block"
          >
            Your browser does not support embedded WebM playback. Use the Download button above to play it locally.
          </video>
        </div>
      </section>

      <aside
        aria-label="Demo Video Chapters"
        className="lg:col-span-4 bg-white border border-slate-200 rounded-lg overflow-hidden"
      >
        <div className="px-4 py-3 border-b border-slate-200">
          <h2 className="text-sm font-semibold text-slate-900">Jump to Output Highlight</h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Click any step to jump directly to that moment in the recording.
          </p>
        </div>

        <div className="divide-y divide-slate-100">
          {DEMO_CHAPTERS.map((chapter, idx) => {
            const isSelected = activeChapter === idx;
            return (
              <button
                key={chapter.label}
                type="button"
                onClick={() => handleSeek(idx, chapter.timeSec)}
                className={`w-full text-left px-4 py-3.5 transition-colors cursor-pointer ${
                  isSelected ? 'bg-slate-900 text-white' : 'bg-white text-slate-800 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
                    <Play className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    <span>{chapter.title}</span>
                  </span>
                  <span
                    className={`font-mono text-[11px] tabular-nums ${
                      isSelected ? 'text-slate-300' : 'text-slate-500'
                    }`}
                  >
                    {chapter.label}
                  </span>
                </div>
                <p
                  className={`text-xs mt-1 leading-relaxed ${
                    isSelected ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  {chapter.detail}
                </p>
              </button>
            );
          })}
        </div>
      </aside>
    </div>
  );
};
