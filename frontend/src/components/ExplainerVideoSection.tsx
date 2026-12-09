import React, { useRef, useState } from 'react';
import { Captions, Clock, Film, Play, Volume2 } from 'lucide-react';

const CHAPTERS = [
  {
    time: 0,
    label: '00:00',
    title: 'Problem & Raspberry Pi 4 Gateway Edge Concept',
    summary:
      'Why local gateway detection matters: zero cloud round-trip, zero payload inspection, protecting IoT & LAN devices on a low-cost Raspberry Pi 4.',
  },
  {
    time: 20,
    label: '00:20',
    title: '5-Second Behavioural Windowing & 18 Features',
    summary:
      'How raw packets become 18 behavioural statistics (rates, packet sizes, IAT timing, TCP flags) while stripping Src/Dst IP, ports, and timestamps.',
  },
  {
    time: 39,
    label: '00:39',
    title: 'Stage 1: Random Forest & Leakage-Free Time Split',
    summary:
      'Chronological splitting (Train → Benign Val → Test) with class_weight="balanced" achieves 89.5% Macro-F1 across Benign, DoS, DDoS, and BruteForce.',
  },
  {
    time: 62,
    label: '01:02',
    title: 'Stage 2: Isolation Forest & Zero-Day LOAO Detection',
    summary:
      'Fitted ONLY on Benign Train with log1p + RobustScaler, calibrated to 1% target FPR on Benign Validation — catching unseen DoS attacks as "Unknown anomaly".',
  },
  {
    time: 83,
    label: '01:23',
    title: 'Live Cascade Demo & Edge Benchmark Results',
    summary:
      'Walking through live gateway alerts, LOAO generalization gains, and sub-15ms inference latency inside the Pi 4 compute & memory envelope.',
  },
];

export const ExplainerVideoSection: React.FC = () => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [activeChapter, setActiveChapter] = useState(0);

  const isLocal =
    typeof window !== 'undefined' &&
    (window.location.hostname === '127.0.0.1' || window.location.hostname === 'localhost');
  const videoSrc = isLocal
    ? '/explainer.mp4'
    : 'https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/frontend/public/explainer.mp4';
  const posterSrc = isLocal
    ? '/explainer_poster.png'
    : 'https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/frontend/public/explainer_poster.png';

  const seekTo = (sec: number, idx: number) => {
    setActiveChapter(idx);
    if (videoRef.current) {
      videoRef.current.currentTime = sec;
      videoRef.current.play().catch(() => {});
    }
  };

  return (
    <section
      id="video-explainer"
      className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232838] bg-[#191d28] px-5 py-3">
        <div className="flex items-center gap-2.5">
          <Film className="h-4 w-4 text-blue-400" />
          <div>
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-100">
              AI-Narrated Cinema Architecture &amp; Live Demo Explainer
            </h2>
            <p className="text-[11px] text-slate-400">
              Neural AI voiceover · Burned-in + WebVTT captions · End-to-end walkthrough of how the Cascade IDS works
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-[11px] font-mono text-slate-400">
          <span className="inline-flex items-center gap-1 rounded border border-[#2a3042] bg-[#13161f] px-2 py-0.5 text-slate-300">
            <Volume2 className="h-3 w-3 text-blue-400" /> AI Voice
          </span>
          <span className="inline-flex items-center gap-1 rounded border border-[#2a3042] bg-[#13161f] px-2 py-0.5 text-slate-300">
            <Captions className="h-3 w-3 text-emerald-400" /> Captions Enabled
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12">
        {/* Video Player */}
        <div className="lg:col-span-8 bg-[#080a0f] border-b lg:border-b-0 lg:border-r border-[#232838] p-4 flex flex-col justify-center">
          <div className="relative aspect-video w-full overflow-hidden rounded-md border border-[#262c3d] bg-black">
            <video
              ref={videoRef}
              controls
              playsInline
              preload="metadata"
              poster={posterSrc}
              className="h-full w-full object-contain"
              onTimeUpdate={(e) => {
                const t = e.currentTarget.currentTime;
                let idx = 0;
                for (let i = 0; i < CHAPTERS.length; i++) {
                  if (t >= CHAPTERS[i].time) idx = i;
                }
                setActiveChapter(idx);
              }}
            >
              <source src={videoSrc} type="video/mp4" />
              <track kind="captions" src="/captions.vtt" srcLang="en" label="English" default />
            </video>
          </div>
        </div>

        {/* Chapters & Detailed Narration Breakdown */}
        <div className="lg:col-span-4 p-4 flex flex-col justify-between bg-[#13161f]">
          <div>
            <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-3">
              <Clock className="h-3.5 w-3.5 text-blue-400" />
              Interactive Video Chapters
            </div>
            <div className="space-y-2">
              {CHAPTERS.map((ch, idx) => {
                const active = activeChapter === idx;
                return (
                  <button
                    key={ch.label}
                    onClick={() => seekTo(ch.time, idx)}
                    className={`w-full rounded-md border p-2.5 text-left transition ${
                      active
                        ? 'border-blue-500/60 bg-blue-500/10'
                        : 'border-[#232838] bg-[#181c27] hover:border-[#343c52]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-100">{ch.title}</span>
                      <span className="inline-flex items-center gap-1 rounded bg-[#0c0e14] px-1.5 py-0.5 font-mono text-[10px] text-blue-400 border border-[#232838]">
                        <Play className="h-2.5 w-2.5" /> {ch.label}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-slate-400">{ch.summary}</p>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
};
