import React, { useEffect, useState } from 'react';
import { AlertTriangle, Play, RotateCcw, ShieldCheck } from 'lucide-react';
import { api } from '../api';
import type { InferenceResult } from '../types';

interface Props {
  targetFpr: number;
}

const SLIDER_SPECS = [
  { name: 'Flow Pkts/s', min: 0, max: 50000, step: 50 },
  { name: 'Flow Byts/s', min: 0, max: 5000000, step: 1000 },
  { name: 'Flow Duration', min: 0, max: 120000000, step: 10000 },
  { name: 'Pkt Len Mean', min: 0, max: 1500, step: 1 },
  { name: 'Flow IAT Mean', min: 0, max: 30000000, step: 5000 },
  { name: 'SYN Flag Cnt', min: 0, max: 10, step: 1 },
  { name: 'ACK Flag Cnt', min: 0, max: 10, step: 1 },
  { name: 'RST Flag Cnt', min: 0, max: 10, step: 1 },
  { name: 'Tot Fwd Pkts', min: 0, max: 100, step: 1 },
  { name: 'Tot Bwd Pkts', min: 0, max: 100, step: 1 },
];

export const InteractiveTesterView: React.FC<Props> = ({ targetFpr }) => {
  const [presets, setPresets] = useState<
    Record<string, { ground_truth: string; features: Record<string, number> }>
  >({});
  const [selectedPreset, setSelectedPreset] = useState<string>('Benign');
  const [modelMode, setModelMode] = useState<string>('full');
  const [features, setFeatures] = useState<Record<string, number>>({});
  const [result, setResult] = useState<InferenceResult | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    api.samples().then((res) => {
      setPresets(res.presets);
      const firstKey = res.presets['Benign'] ? 'Benign' : Object.keys(res.presets)[0];
      if (firstKey) {
        setSelectedPreset(firstKey);
        setFeatures({ ...res.presets[firstKey].features });
        runPredict(res.presets[firstKey].features, 'full');
      }
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const runPredict = async (featObj: Record<string, number>, mode: string) => {
    setLoading(true);
    try {
      const r = await api.predict(featObj, mode, targetFpr);
      setResult(r);
    } finally {
      setLoading(false);
    }
  };

  const applyPreset = (cls: string, modeOverride?: string) => {
    setSelectedPreset(cls);
    const nextFeatures = { ...(presets[cls]?.features ?? {}) };
    setFeatures(nextFeatures);
    const mode = modeOverride ?? modelMode;
    if (modeOverride) setModelMode(modeOverride);
    runPredict(nextFeatures, mode);
  };

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#232838] bg-[#191d28] px-4 py-3">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-400">
              Interactive Behavioural Window Sandbox
            </div>
            <h2 className="mt-0.5 text-base font-semibold text-white">
              Test Real CSE-CIC-IDS2018 Flows &amp; Mutate Behavioural Features Live
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <select
              value={modelMode}
              onChange={(e) => {
                setModelMode(e.target.value);
                if (Object.keys(features).length > 0) runPredict(features, e.target.value);
              }}
              className="rounded border border-[#2a3042] bg-[#13161f] px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-blue-500"
            >
              <option value="full">Full Cascade Model (All Classes Known)</option>
              <option value="loao_DoS">LOAO Model (DoS Held Out = Unseen)</option>
              <option value="loao_DDoS">LOAO Model (DDoS Held Out = Unseen)</option>
              <option value="loao_BruteForce">LOAO Model (BruteForce Held Out = Unseen)</option>
            </select>

            <button
              onClick={() => runPredict(features, modelMode)}
              disabled={loading || Object.keys(features).length === 0}
              className="inline-flex items-center gap-1.5 rounded bg-blue-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-blue-500 transition disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              Run Cascade Inference
            </button>
          </div>
        </div>

        <div className="px-4 py-3 flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-slate-400 mr-1">Load Real Test Sample:</span>
          {Object.keys(presets).map((cls) => (
            <button
              key={cls}
              onClick={() => applyPreset(cls)}
              className={`rounded border px-2.5 py-1 text-xs font-medium transition ${
                selectedPreset === cls
                  ? 'border-blue-500/60 bg-blue-500/15 text-blue-200'
                  : 'border-[#272d3f] bg-[#181c27] text-slate-300 hover:border-[#374059]'
              }`}
            >
              {cls}
            </button>
          ))}
          {presets['DoS'] && (
            <button
              onClick={() => applyPreset('DoS', 'loao_DoS')}
              className="rounded border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-xs font-medium text-violet-200 hover:bg-violet-500/25 transition"
            >
              Demo: Real DoS on LOAO (Unseen) Model
            </button>
          )}
          <button
            onClick={() => applyPreset(selectedPreset, 'full')}
            className="ml-auto inline-flex items-center gap-1 text-xs text-slate-400 hover:text-white"
          >
            <RotateCcw className="h-3 w-3" /> Reset
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Behavioural Feature Controls (18-Dim Vector)
            </h3>
          </div>
          <div className="p-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {SLIDER_SPECS.map((sp) => {
              const val = features[sp.name] ?? 0;
              return (
                <div key={sp.name} className="rounded border border-[#232838] bg-[#181c27] p-2.5">
                  <div className="flex items-center justify-between text-xs mb-1">
                    <span className="font-mono text-slate-200">{sp.name}</span>
                    <span className="font-mono font-semibold text-blue-300">
                      {Number(val).toLocaleString(undefined, { maximumFractionDigits: 1 })}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={sp.min}
                    max={Math.max(sp.max, val)}
                    step={sp.step}
                    value={val}
                    onChange={(e) =>
                      setFeatures((prev) => ({ ...prev, [sp.name]: Number(e.target.value) }))
                    }
                    className="w-full accent-blue-500"
                  />
                </div>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-5 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Live Cascade Output
            </h3>
          </div>
          <div className="p-4">
            {result ? (
              <div className="space-y-3">
                <div
                  className={`rounded-md border p-3.5 ${
                    result.verdict_class === 'Unknown anomaly'
                      ? 'border-violet-500/40 bg-violet-500/15'
                      : result.is_attack
                      ? 'border-red-500/40 bg-red-500/15'
                      : 'border-emerald-500/40 bg-emerald-500/10'
                  }`}
                >
                  <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-300">
                    <span>{result.stage}</span>
                    <span className="font-mono">{result.latency_ms} ms</span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2 text-xl font-bold text-white">
                    {result.is_attack ? (
                      <AlertTriangle
                        className={`h-5 w-5 ${
                          result.verdict_class === 'Unknown anomaly' ? 'text-violet-300' : 'text-red-400'
                        }`}
                      />
                    ) : (
                      <ShieldCheck className="h-5 w-5 text-emerald-400" />
                    )}
                    {result.alert}
                  </div>
                </div>

                <div className="rounded border border-[#232838] bg-[#181c27] p-3 space-y-2">
                  <div className="text-xs font-semibold text-slate-200">
                    Stage 1 · Random Forest Class Probabilities
                  </div>
                  {Object.entries(result.rf_probabilities)
                    .sort((a, b) => b[1] - a[1])
                    .map(([cls, p]) => (
                      <div key={cls} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-slate-400">{cls}</span>
                          <span className="font-mono text-slate-200">{(p * 100).toFixed(2)}%</span>
                        </div>
                        <div className="h-1.5 w-full rounded-sm bg-[#232838] overflow-hidden">
                          <div
                            className="h-full bg-blue-500 rounded-sm"
                            style={{ width: `${Math.max(2, p * 100)}%` }}
                          />
                        </div>
                      </div>
                    ))}
                </div>

                <div className="rounded border border-[#232838] bg-[#181c27] p-3 text-xs space-y-1.5">
                  <div className="flex justify-between">
                    <span className="text-slate-400">Stage 2 IF Anomaly Score</span>
                    <span className="font-mono font-semibold text-white">
                      {result.if_anomaly_score.toFixed(6)}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Calibrated Benign Val Threshold (τ)</span>
                    <span className="font-mono text-red-400">{result.if_threshold.toFixed(6)}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-400">Margin (Score − τ)</span>
                    <span
                      className={`font-mono font-semibold ${
                        result.threshold_margin > 0 ? 'text-violet-300' : 'text-emerald-400'
                      }`}
                    >
                      {result.threshold_margin > 0 ? '+' : ''}
                      {result.threshold_margin.toFixed(6)}
                    </span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-400">Select a preset and run inference.</div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
