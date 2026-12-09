import React, { useEffect, useState } from 'react';
import {
  Activity,
  BarChart2,
  BookOpen,
  Bot,
  Cpu,
  Film,
  FlaskConical,
  Radio,
  Server,
  Sparkles,
} from 'lucide-react';
import { api } from './api';
import { AiAnalystView } from './components/AiAnalystView';
import { BenchmarkAndFeaturesView } from './components/BenchmarkAndFeaturesView';
import { ExplainerVideoSection } from './components/ExplainerVideoSection';
import { HowItWorksView } from './components/HowItWorksView';
import { InteractiveTesterView } from './components/InteractiveTesterView';
import { LiveGatewayView } from './components/LiveGatewayView';
import { LoaoView } from './components/LoaoView';
import { TimeSplitView } from './components/TimeSplitView';
import type {
  DriftResponse,
  EdgeBenchmarkResults,
  FeatureDocsPayload,
  LoaoResults,
  ReplayEvent,
  TimeSplitResults,
} from './types';

type TabId =
  | 'live'
  | 'ai-analyst'
  | 'how-it-works'
  | 'time-split'
  | 'loao'
  | 'benchmark'
  | 'sandbox'
  | 'video';

const TABS: { id: TabId; label: string; icon: React.FC<{ className?: string }> }[] = [
  { id: 'live', label: 'Live Gateway', icon: Radio },
  { id: 'ai-analyst', label: 'AI Analyst', icon: Bot },
  { id: 'how-it-works', label: 'How It Works', icon: BookOpen },
  { id: 'time-split', label: 'Time-Split', icon: BarChart2 },
  { id: 'loao', label: 'Unseen Attack (LOAO)', icon: Sparkles },
  { id: 'benchmark', label: 'Pi 4 Benchmark', icon: Cpu },
  { id: 'sandbox', label: 'Sandbox', icon: FlaskConical },
  { id: 'video', label: 'AI Video', icon: Film },
];

export function App() {
  const [activeTab, setActiveTab] = useState<TabId>('live');
  const [targetFpr, setTargetFpr] = useState<number>(0.01);
  const [timeSplit, setTimeSplit] = useState<TimeSplitResults | null>(null);
  const [loao, setLoao] = useState<LoaoResults | null>(null);
  const [benchmark, setBenchmark] = useState<EdgeBenchmarkResults | null>(null);
  const [featureDocs, setFeatureDocs] = useState<FeatureDocsPayload | null>(null);
  const [drift, setDrift] = useState<DriftResponse | null>(null);
  const [gatewayConnected, setGatewayConnected] = useState<boolean>(false);
  const [latestWindow, setLatestWindow] = useState<ReplayEvent | null>(null);
  const [inferenceEngine, setInferenceEngine] = useState<string>('C++17 (-O3)');
  const [apiStatus, setApiStatus] = useState<'loading' | 'online' | 'error'>('loading');
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [ts, lo, bm, fd, hl, dr] = await Promise.all([
          api.timeSplit(),
          api.loao(),
          api.benchmark(),
          api.features(),
          api.health(),
          api.drift().catch(() => null),
        ]);
        if (cancelled) return;
        setTimeSplit(ts);
        setLoao(lo);
        setBenchmark(bm);
        setFeatureDocs(fd);
        setDrift(dr);
        setGatewayConnected(Boolean(hl?.gateway_connected));
        if (hl?.inference_engine) setInferenceEngine(hl.inference_engine);
        setApiStatus('online');
      } catch (e: any) {
        if (cancelled) return;
        setApiStatus('error');
        setErrorMsg(e?.message ?? 'Failed to load backend telemetry');
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="min-h-screen bg-[#0c0e14] text-[#eef2f6] flex flex-col">
      <header className="sticky top-0 z-30 border-b border-[#232838] bg-[#10131b]/95 backdrop-blur-sm">
        <div className="mx-auto max-w-[1440px] px-4 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3 py-2.5">
            <div className="flex items-center gap-3 min-w-0">
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-[#2b3245] bg-[#171b26]">
                <Server className="h-4 w-4 text-blue-400" />
              </div>
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="font-mono text-sm font-semibold text-white truncate">
                    rpi4-ids-gw
                  </span>
                  <span className="text-slate-600">/</span>
                  <span className="text-xs font-medium text-slate-300 truncate">
                    Edge Network Intrusion Detection
                  </span>
                </div>
                <div className="font-mono text-[11px] text-slate-400 truncate">
                  eth0 → br0 · 5s Windows · RF(120) + IF(150) · CSE-CIC-IDS2018
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2 text-xs">
              <div className="hidden md:flex items-center gap-1.5 rounded-md border border-[#232838] bg-[#141824] px-2.5 py-1 font-mono text-[11px] text-slate-300">
                <Activity className="h-3.5 w-3.5 text-blue-400" />
                {timeSplit
                  ? `${timeSplit.dataset_stats.rows_used.toLocaleString()} flows · Macro-F1 ${(
                      timeSplit.macro_f1 * 100
                    ).toFixed(1)}%`
                  : 'Loading...'}
              </div>

              <div className="hidden xl:flex items-center gap-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300">
                <Cpu className="h-3.5 w-3.5" />
                {inferenceEngine.includes('C++')
                  ? 'C++17 -O3 Engine'
                  : inferenceEngine.includes('Rust')
                  ? 'Rust LTO Engine'
                  : inferenceEngine}
              </div>

              <button
                onClick={() => setActiveTab('ai-analyst')}
                className="inline-flex items-center gap-1.5 rounded-md border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-[11px] font-semibold text-violet-200 hover:bg-violet-500/25 transition"
              >
                <Bot className="h-3.5 w-3.5" />
                Ask AI
              </button>

              <button
                onClick={() => setActiveTab('video')}
                className="inline-flex items-center gap-1.5 rounded-md border border-blue-500/40 bg-blue-500/15 px-2.5 py-1 text-[11px] font-semibold text-blue-300 hover:bg-blue-500/25 transition"
              >
                <Film className="h-3.5 w-3.5" />
                AI Explainer
              </button>

              <span
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[11px] ${
                  gatewayConnected
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    : 'border-amber-500/30 bg-amber-500/10 text-amber-200'
                }`}
                title="Physical Raspberry Pi 4 gateway WebSocket/ingest heartbeat state"
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    gatewayConnected ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                  }`}
                />
                {gatewayConnected ? 'Pi 4: Connected' : 'Pi 4: Offline (Replay)'}
              </span>

              <span
                className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[11px] ${
                  apiStatus === 'online'
                    ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                    : apiStatus === 'error'
                    ? 'border-red-500/30 bg-red-500/10 text-red-300'
                    : 'border-[#232838] bg-[#141824] text-slate-400'
                }`}
              >
                <span
                  className={`h-1.5 w-1.5 rounded-full ${
                    apiStatus === 'online'
                      ? 'bg-emerald-400'
                      : apiStatus === 'error'
                      ? 'bg-red-400'
                      : 'bg-slate-400'
                  }`}
                />
                {apiStatus === 'online' ? 'online' : apiStatus === 'error' ? 'offline' : 'init'}
              </span>
            </div>
          </div>

          <nav className="flex flex-wrap gap-1 border-t border-[#1e2331] pt-1">
            {TABS.map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap border-b-2 px-2.5 py-2 text-xs font-medium transition ${
                    active
                      ? 'border-blue-500 text-white font-semibold'
                      : 'border-transparent text-slate-400 hover:text-slate-200 hover:border-slate-700'
                  }`}
                >
                  <Icon className={`h-3.5 w-3.5 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
                  {tab.label}
                </button>
              );
            })}
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-5 sm:px-6 space-y-6">
        {apiStatus === 'error' && (
          <div className="rounded-md border border-red-500/40 bg-red-500/10 p-3.5 text-xs text-red-300">
            Backend connection error: {errorMsg}.
          </div>
        )}

        {activeTab === 'live' && (
          <>
            <LiveGatewayView
              timeSplit={timeSplit}
              benchmark={benchmark}
              targetFpr={targetFpr}
              onChangeTargetFpr={setTargetFpr}
              onOpenDocs={() => setActiveTab('how-it-works')}
              onActiveEventChange={setLatestWindow}
              onOpenAiAnalyst={() => setActiveTab('ai-analyst')}
            />
            <ExplainerVideoSection />
          </>
        )}
        {activeTab === 'ai-analyst' && <AiAnalystView activeWindow={latestWindow} />}
        {activeTab === 'how-it-works' && (
          <>
            <HowItWorksView timeSplit={timeSplit} loao={loao} featureDocs={featureDocs} />
            <ExplainerVideoSection />
          </>
        )}
        {activeTab === 'time-split' && <TimeSplitView data={timeSplit} drift={drift} />}
        {activeTab === 'loao' && <LoaoView data={loao} />}
        {activeTab === 'benchmark' && (
          <BenchmarkAndFeaturesView benchmark={benchmark} featureDocs={featureDocs} timeSplit={timeSplit} />
        )}
        {activeTab === 'sandbox' && <InteractiveTesterView targetFpr={targetFpr} />}
        {activeTab === 'video' && (
          <div className="space-y-6">
            <ExplainerVideoSection />
            <HowItWorksView timeSplit={timeSplit} loao={loao} featureDocs={featureDocs} />
          </div>
        )}
      </main>

      <footer className="border-t border-[#232838] bg-[#10131b] py-3.5 px-4 text-center font-mono text-[11px] text-slate-400">
        <div>
          <strong className="text-slate-200">rpi4-ids-gw</strong> · Privacy-preserving Raspberry Pi 4 Two-Stage Cascade Edge IDS (Random Forest + Isolation Forest on CSE-CIC-IDS2018 Subset)
        </div>
        <div className="mt-1 text-slate-500">
          Author: <span className="text-slate-300">priyanrajj-hub</span> ·{' '}
          <a
            href="https://github.com/priyanrajj-hub/ML-PROJECT-"
            target="_blank"
            rel="noreferrer"
            className="text-blue-400 hover:underline"
          >
            github.com/priyanrajj-hub/ML-PROJECT-
          </a>{' '}
          · Strictly separates simulated replay from live Pi 4 telemetry
        </div>
      </footer>
    </div>
  );
}

export default App;
