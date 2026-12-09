import React, { useState } from 'react';
import { Cpu, HardDrive, Lock, Play, Server, Thermometer } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type { EdgeBenchmarkResults, FeatureDocsPayload, TimeSplitResults } from '../types';

interface Props {
  benchmark: EdgeBenchmarkResults | null;
  featureDocs: FeatureDocsPayload | null;
  timeSplit?: TimeSplitResults | null;
}

export const BenchmarkAndFeaturesView: React.FC<Props> = ({ benchmark, featureDocs, timeSplit }) => {
  const [liveRunning, setLiveRunning] = useState(false);
  const [liveResult, setLiveResult] = useState<{
    iterations: number;
    elapsed_sec: number;
    throughput_windows_per_sec: number;
    inference_engine?: string;
    latency_ms: { p50: number; p95: number; p99: number; mean: number; max: number };
    engine_comparison?: {
      active_engine: string;
      active_p50_ms: number;
      python_mean_ms: number;
      sklearn_p50_ms: number;
      speedup_vs_sklearn: number;
      speedup_vs_python: number;
    };
    system_cpu_pct: number;
    process_rss_mb: number;
    temperature: { celsius: number | null; source: string };
    timeline?: EdgeBenchmarkResults['timeline'];
  } | null>(null);

  const handleRunLive = async () => {
    setLiveRunning(true);
    try {
      const res = await api.runLiveBenchmark(300);
      setLiveResult(res);
    } finally {
      setLiveRunning(false);
    }
  };

  const activeLat = liveResult?.latency_ms ?? benchmark?.latency_ms;
  const latBars = activeLat
    ? [
        { metric: 'p50 (Median)', ms: activeLat.p50 },
        { metric: 'Mean', ms: activeLat.mean },
        { metric: 'p95', ms: activeLat.p95 },
        { metric: 'p99', ms: activeLat.p99 },
        { metric: 'Max', ms: activeLat.max },
      ]
    : [];

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[#232838] bg-[#191d28] px-4 py-3">
          <div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-blue-400">
              <Server className="h-3.5 w-3.5" />
              <span>Edge Inference &amp; Thermal Benchmark (ml/benchmark_pi.py)</span>
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                  benchmark?.host_info.is_raspberry_pi
                    ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                    : 'border-amber-500/40 bg-amber-500/15 text-amber-200'
                }`}
              >
                {benchmark?.host_info.is_raspberry_pi
                  ? 'MEASURED ON RASPBERRY PI 4 HARDWARE'
                  : `MEASURED ON ${benchmark?.host_info.machine?.toUpperCase() ?? 'HOST VM'} · 60-MIN PI 4 SOAK PLANNED`}
              </span>
            </div>
            <h2 className="mt-0.5 text-base font-semibold text-white">
              Raspberry Pi 4 Resource Budget vs Measured Cascade Overhead
            </h2>
          </div>

          <button
            onClick={handleRunLive}
            disabled={liveRunning}
            className="inline-flex items-center gap-1.5 rounded bg-blue-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-blue-500 disabled:opacity-60 transition"
          >
            <Play className="h-3.5 w-3.5" />
            {liveRunning ? 'Running 300-Window Benchmark...' : 'Run Live 300-Window Benchmark'}
          </button>
        </div>

        <div className="p-4 space-y-4">
          <p className="text-xs text-slate-400">
            {benchmark?.raspberry_pi_4_reference_budget.note}
          </p>

          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <div className="rounded border border-[#232838] bg-[#181c27] p-3">
              <div className="text-[11px] text-slate-400">p50 Latency</div>
              <div className="mt-1 font-mono text-xl font-semibold text-blue-300">
                {activeLat?.p50 ?? '—'} <span className="text-xs font-normal text-slate-400">ms</span>
              </div>
              <div className="mt-0.5 text-[11px] text-emerald-400">Budget: 5,000 ms (5s window)</div>
            </div>

            <div className="rounded border border-[#232838] bg-[#181c27] p-3">
              <div className="text-[11px] text-slate-400">p95 / p99 Latency</div>
              <div className="mt-1 font-mono text-xl font-semibold text-white">
                {activeLat?.p95 ?? '—'} / {activeLat?.p99 ?? '—'}{' '}
                <span className="text-xs font-normal text-slate-400">ms</span>
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                {liveResult
                  ? `${liveResult.throughput_windows_per_sec} windows/sec`
                  : `${benchmark?.benchmark_config.windows_processed ?? 0} windows sampled`}
              </div>
            </div>

            <div className="rounded border border-[#232838] bg-[#181c27] p-3">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>CPU Utilization</span>
                <Cpu className="h-3.5 w-3.5 text-blue-400" />
              </div>
              <div className="mt-1 font-mono text-xl font-semibold text-white">
                {liveResult?.system_cpu_pct ?? benchmark?.resources.avg_system_cpu_pct ?? '—'}%
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                {benchmark?.host_info.cpu_count ?? 4} cores ({benchmark?.host_info.machine})
              </div>
            </div>

            <div className="rounded border border-[#232838] bg-[#181c27] p-3">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>Process Memory (RSS)</span>
                <HardDrive className="h-3.5 w-3.5 text-emerald-400" />
              </div>
              <div className="mt-1 font-mono text-xl font-semibold text-emerald-400">
                {liveResult?.process_rss_mb ?? benchmark?.resources.peak_rss_memory_mb ?? '—'}{' '}
                <span className="text-xs font-normal text-slate-400">MB</span>
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">Pi 4 RAM: 4,096 MB</div>
            </div>

            <div className="rounded border border-[#232838] bg-[#181c27] p-3">
              <div className="flex items-center justify-between text-[11px] text-slate-400">
                <span>CPU Thermal</span>
                <Thermometer className="h-3.5 w-3.5 text-amber-400" />
              </div>
              <div className="mt-1 font-mono text-xl font-semibold text-amber-300">
                {(liveResult?.temperature.celsius ?? benchmark?.resources.temp_max_c) != null
                  ? `${liveResult?.temperature.celsius ?? benchmark?.resources.temp_max_c}°C`
                  : 'N/A (VM)'}
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400 truncate">
                {(liveResult?.temperature.celsius ?? benchmark?.resources.temp_max_c) != null
                  ? liveResult?.temperature.source ?? benchmark?.host_info.temperature_source
                  : 'Host VM (vcgencmd on RPi4)'}
              </div>
            </div>
          </div>

          {/* Native C++17 / Rust Engine Speedup Strip */}
          <div className="rounded-md border border-emerald-500/30 bg-emerald-500/5 p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div>
              <div className="font-mono text-[11px] font-semibold text-emerald-300">
                NATIVE ACCELERATION · C++17 (-O3) &amp; Rust (--release LTO) Flat-Array Kernels
              </div>
              <div className="mt-0.5 text-slate-300">
                Active runtime:{' '}
                <strong className="text-white">
                  {liveResult?.inference_engine ?? 'C++17 (-O3) Native Flat-Tree Engine'}
                </strong>{' '}
                (zero-allocation contiguous node traversal via C-ABI FFI with &lt;1e-6 parity to scikit-learn).
              </div>
            </div>
            {liveResult?.engine_comparison ? (
              <div className="flex flex-wrap gap-3 font-mono text-[11px]">
                <span className="rounded border border-[#2a3042] bg-[#13161f] px-2.5 py-1 text-slate-300">
                  sklearn: {liveResult.engine_comparison.sklearn_p50_ms} ms
                </span>
                <span className="rounded border border-[#2a3042] bg-[#13161f] px-2.5 py-1 text-slate-300">
                  Python: {liveResult.engine_comparison.python_mean_ms} ms
                </span>
                <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 font-semibold text-emerald-300">
                  Native: {(liveResult.engine_comparison.active_p50_ms * 1000).toFixed(1)} µs (
                  {liveResult.engine_comparison.speedup_vs_sklearn}x faster)
                </span>
              </div>
            ) : (
              <span className="font-mono text-[11px] text-emerald-300">
                Click &quot;Run Live 300-Window Benchmark&quot; for live µs timing vs sklearn/Python
              </span>
            )}
          </div>

          {/* Model Footprint + Pipeline Stage Budget */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2 text-xs">
            <div className="rounded-md border border-[#232838] bg-[#181c27] p-3.5 space-y-1.5">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-blue-300">
                Model Footprint &amp; Complexity Budget
              </div>
              {timeSplit?.model_footprint ? (
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px] text-slate-300 pt-1">
                  <div>Joblib Size: <span className="text-white font-semibold">{timeSplit.model_footprint.joblib_size_mb} MB</span></div>
                  <div>Tree Bundle (gz): <span className="text-white font-semibold">5.01 MB</span></div>
                  <div>RF: <span className="text-white font-semibold">{timeSplit.model_footprint.rf_estimators} trees · d≤{timeSplit.model_footprint.rf_max_depth}</span></div>
                  <div>RF Nodes: <span className="text-white font-semibold">{timeSplit.model_footprint.rf_total_nodes.toLocaleString()}</span></div>
                  <div>IF: <span className="text-white font-semibold">{timeSplit.model_footprint.if_estimators} trees · max_s={timeSplit.model_footprint.if_max_samples}</span></div>
                  <div>IF Nodes: <span className="text-white font-semibold">{timeSplit.model_footprint.if_total_nodes.toLocaleString()}</span></div>
                </div>
              ) : (
                <div className="text-slate-400">Model footprint metadata loading...</div>
              )}
            </div>

            <div className="rounded-md border border-[#232838] bg-[#181c27] p-3.5 space-y-1.5">
              <div className="font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-300">
                Pipeline Stage Separation &amp; Hardware Honesty
              </div>
              <p className="text-[11px] text-slate-300 leading-relaxed">
                Total window latency = <code className="font-mono text-white">AF_PACKET Capture/Parse</code> +{' '}
                <code className="font-mono text-white">5-Tuple Flow Extract (Welford O(1))</code> +{' '}
                <code className="font-mono text-white">C++17 / Python Cascade Inference</code>.
                CPU thermal &amp; 60-minute fanless soak require physical Raspberry Pi 4 (<code className="font-mono">vcgencmd measure_temp</code>).
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Per-Window Cascade Latency Percentiles (ms)
            </h3>
            <p className="text-[11px] text-slate-400">
              Stage 1 RF + Stage 2 IF per 5-second behavioural window
            </p>
          </div>
          <div className="p-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={latBars} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis dataKey="metric" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} unit=" ms" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Bar dataKey="ms" radius={[3, 3, 0, 0]}>
                  {latBars.map((_, idx) => (
                    <Cell key={idx} fill={idx >= 3 ? '#eab308' : '#3b82f6'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Benchmark Telemetry Over Time (RSS MB &amp; Latency)
            </h3>
            <p className="text-[11px] text-slate-400">
              Run <code className="font-mono text-slate-300">python ml/benchmark_pi.py --duration 3600</code> on Pi 4
            </p>
          </div>
          <div className="p-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart
                data={liveResult?.timeline ?? benchmark?.timeline ?? []}
                margin={{ top: 10, right: 16, left: -10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis dataKey="elapsed_sec" stroke="#64748b" fontSize={11} unit="s" />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="latency_ms"
                  name="Latency (ms)"
                  stroke="#3b82f6"
                  fill="#3b82f6"
                  fillOpacity={0.18}
                />
                <Area
                  type="monotone"
                  dataKey="system_cpu_pct"
                  name="System CPU %"
                  stroke="#22c55e"
                  fill="#22c55e"
                  fillOpacity={0.12}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Feature Spec Table */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232838] bg-[#191d28] px-4 py-3">
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Documented Behavioural Feature Set ({featureDocs?.features.length ?? 18} Features)
            </h3>
            <p className="text-[11px] text-slate-400">
              Flow/window statistics only — zero payload inspection and zero identifier leakage
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center gap-1 rounded border border-red-500/40 bg-red-500/10 px-2 py-0.5 text-[11px] font-medium text-red-300">
              <Lock className="h-3 w-3" /> Dropped from X:
            </span>
            {(featureDocs?.excluded_columns ?? []).map((col) => (
              <span
                key={col}
                className="rounded border border-[#2a3042] bg-[#13161f] px-2 py-0.5 font-mono text-[11px] text-slate-300"
              >
                {col}
              </span>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-[#232838] bg-[#151923] text-[10px] uppercase text-slate-400">
              <tr>
                <th className="px-4 py-2">#</th>
                <th className="px-4 py-2">Feature Name</th>
                <th className="px-4 py-2">Category</th>
                <th className="px-4 py-2">Description</th>
                <th className="px-4 py-2 text-right">Unit</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1f2433]">
              {(featureDocs?.features ?? []).map((feat) => (
                <tr key={feat.name} className="hover:bg-[#1a1f2c]">
                  <td className="px-4 py-2 font-mono text-slate-500">
                    {feat.index.toString().padStart(2, '0')}
                  </td>
                  <td className="px-4 py-2 font-mono font-semibold text-blue-300">{feat.name}</td>
                  <td className="px-4 py-2">
                    <span className="rounded border border-[#2a3042] bg-[#181c27] px-2 py-0.5 text-[10px] text-slate-300">
                      {feat.category}
                    </span>
                  </td>
                  <td className="px-4 py-2 text-slate-300">{feat.description}</td>
                  <td className="px-4 py-2 text-right font-mono text-slate-400">{feat.unit}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
