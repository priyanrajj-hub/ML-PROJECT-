import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Bot,
  Cpu,
  Info,
  Pause,
  Play,
  Radio,
  ShieldAlert,
  ShieldCheck,
  SkipForward,
  Sparkles,
  WifiOff,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type {
  AiAlertResponse,
  EdgeBenchmarkResults,
  GatewayStatusResponse,
  ReplayEvent,
  TimeSplitResults,
} from '../types';

interface Props {
  timeSplit: TimeSplitResults | null;
  benchmark: EdgeBenchmarkResults | null;
  targetFpr: number;
  onChangeTargetFpr: (fpr: number) => void;
  onOpenDocs: () => void;
  onActiveEventChange?: (ev: ReplayEvent | null) => void;
  onOpenAiAnalyst?: () => void;
}

const SCENARIOS = [
  { id: 'mixed', label: 'Mixed Stream' },
  { id: 'Benign', label: 'Normal (Benign)' },
  { id: 'DoS', label: 'Known: DoS' },
  { id: 'DDoS', label: 'Known: DDoS' },
  { id: 'BruteForce', label: 'Known: BruteForce' },
  { id: 'novel_DoS', label: 'Unseen Family (LOAO DoS)' },
  { id: 'novel_DDoS', label: 'Unseen Family (LOAO DDoS)' },
];

const SEVERITY_STYLE: Record<string, string> = {
  CRITICAL: 'border-red-500/50 bg-red-500/20 text-red-200',
  HIGH: 'border-orange-500/40 bg-orange-500/15 text-orange-200',
  MEDIUM: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
  LOW: 'border-blue-500/30 bg-blue-500/10 text-blue-300',
  NONE: 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300',
};

const BADGE_STYLE: Record<string, string> = {
  Benign: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  'Unknown anomaly': 'bg-violet-500/15 text-violet-300 border-violet-500/40',
  BruteForce: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  DoS: 'bg-red-500/10 text-red-300 border-red-500/30',
  DDoS: 'bg-red-500/15 text-red-300 border-red-500/40',
};

export const LiveGatewayView: React.FC<Props> = ({
  timeSplit,
  benchmark,
  targetFpr,
  onChangeTargetFpr,
  onOpenDocs,
  onActiveEventChange,
  onOpenAiAnalyst,
}) => {
  const [operatingMode, setOperatingMode] = useState<'simulation' | 'live_pi'>('simulation');
  const [gatewayStatus, setGatewayStatus] = useState<GatewayStatusResponse | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [running, setRunning] = useState(true);
  const [speedMs, setSpeedMs] = useState(1100);
  const [scenario, setScenario] = useState('mixed');
  const [events, setEvents] = useState<ReplayEvent[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [followLatest, setFollowLatest] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [aiAlert, setAiAlert] = useState<AiAlertResponse | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    let closed = false;
    let pollTimer: number | null = null;
    let ws: WebSocket | null = null;

    const refreshStatus = async () => {
      try {
        const st = await api.gatewayStatus();
        if (!closed) setGatewayStatus(st);
      } catch {
        // Ignore transient poll errors when offline
      }
    };
    refreshStatus();

    try {
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${window.location.host}/ws/live`);
      ws.onopen = () => {
        if (!closed) setWsConnected(true);
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === 'snapshot') {
            setGatewayStatus(msg.payload as GatewayStatusResponse);
          } else if (msg.type === 'event' || msg.type === 'heartbeat') {
            refreshStatus();
          }
        } catch {
          // ignore parse error
        }
      };
      ws.onclose = () => {
        if (!closed) setWsConnected(false);
      };
      ws.onerror = () => {
        if (!closed) setWsConnected(false);
      };
    } catch {
      setWsConnected(false);
    }

    pollTimer = window.setInterval(refreshStatus, 3500);
    return () => {
      closed = true;
      if (pollTimer) window.clearInterval(pollTimer);
      if (ws && ws.readyState < 2) ws.close();
    };
  }, []);

  const handleAnalyzeAlert = async (ev: ReplayEvent) => {
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await api.aiAlert(ev);
      setAiAlert(res);
    } catch (e: any) {
      setAiError(e?.message ?? 'Gemini alert analysis failed');
    } finally {
      setAiLoading(false);
    }
  };

  const fetchNextWindow = async (activeScenario: string, activeFpr: number) => {
    try {
      const ev = await api.replayNext(activeScenario, activeFpr);
      setEvents((prev) => [ev, ...prev].slice(0, 60));
      setError(null);
    } catch (e: any) {
      setError(e?.message ?? 'Stream connection error');
    }
  };

  useEffect(() => {
    (async () => {
      for (let i = 0; i < 6; i++) {
        await fetchNextWindow(scenario, targetFpr);
      }
    })();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!running) {
      if (timerRef.current) window.clearInterval(timerRef.current);
      return;
    }
    timerRef.current = window.setInterval(() => {
      fetchNextWindow(scenario, targetFpr);
    }, speedMs);
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, [running, speedMs, scenario, targetFpr]);

  const activeEvent = useMemo(() => {
    if (!followLatest && selectedId) {
      return events.find((e) => e.window_id === selectedId) ?? events[0] ?? null;
    }
    return events[0] ?? null;
  }, [events, selectedId, followLatest]);

  useEffect(() => {
    onActiveEventChange?.(activeEvent);
  }, [activeEvent, onActiveEventChange]);

  const stats = useMemo(() => {
    const total = events.length || 1;
    const known = events.filter((e) => e.inference.alert.startsWith('Known:')).length;
    const unknown = events.filter((e) => e.inference.alert === 'Unknown anomaly').length;
    const avgLat = events.reduce((acc, e) => acc + e.inference.latency_ms, 0) / total;
    return { total: events.length, known, unknown, avgLat };
  }, [events]);

  const chartData = useMemo(
    () =>
      [...events]
        .slice(0, 28)
        .reverse()
        .map((ev) => ({
          id: ev.window_id.replace('WIN-', '#'),
          score: Number(ev.inference.if_anomaly_score.toFixed(4)),
        })),
    [events]
  );

  const currentThreshold =
    activeEvent?.inference.if_threshold ?? timeSplit?.if_calibration.threshold ?? 0.619;
  const stage1Active = activeEvent?.inference.stage.startsWith('Stage 1');
  const stage2Flagged = activeEvent?.inference.alert === 'Unknown anomaly';
  const primaryGw = gatewayStatus?.gateways?.[0] ?? null;

  return (
    <div className="space-y-4">
      {/* Strict Operating Mode Switcher: Simulation Replay vs Live Raspberry Pi */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setOperatingMode('simulation')}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-semibold transition ${
              operatingMode === 'simulation'
                ? 'border-blue-500/60 bg-blue-500/20 text-blue-200'
                : 'border-[#272d3f] bg-[#181c27] text-slate-400 hover:text-white'
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            SIMULATION MODE · Held-Out Replay
          </button>

          <button
            onClick={() => setOperatingMode('live_pi')}
            className={`inline-flex items-center gap-1.5 rounded-md border px-3 py-1.5 text-xs font-semibold transition ${
              operatingMode === 'live_pi'
                ? 'border-emerald-500/60 bg-emerald-500/20 text-emerald-200'
                : 'border-[#272d3f] bg-[#181c27] text-slate-400 hover:text-white'
            }`}
          >
            <Radio className="h-3.5 w-3.5" />
            LIVE RASPBERRY PI MODE ({gatewayStatus?.total_live_events ?? 0} live events)
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
          <span
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 ${
              operatingMode === 'simulation'
                ? 'border-amber-500/40 bg-amber-500/10 text-amber-200'
                : gatewayStatus?.gateway_connected
                ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                : 'border-red-500/40 bg-red-500/10 text-red-300'
            }`}
          >
            {operatingMode === 'simulation'
              ? 'HELD-OUT CIC-IDS2018 REPLAY · NOT LIVE TRAFFIC'
              : gatewayStatus?.gateway_connected
              ? `LIVE GATEWAY ONLINE · ${primaryGw?.gateway_id ?? 'rpi4'}`
              : 'NO RASPBERRY PI CONNECTED · SHOWING N/A'}
          </span>
        </div>
      </div>

      {operatingMode === 'live_pi' ? (
        <div className="space-y-4">
          {/* Genuine Live Gateway Telemetry Strip — never fabricates offline values */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
            <div className="rounded-lg border border-[#232838] border-l-2 border-l-emerald-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Gateway Connection</div>
              <div className="mt-1 font-mono text-lg font-semibold text-white flex items-center gap-1.5">
                {gatewayStatus?.gateway_connected ? (
                  <span className="text-emerald-400">CONNECTED</span>
                ) : (
                  <span className="text-slate-400 flex items-center gap-1">
                    <WifiOff className="h-4 w-4 text-red-400" /> OFFLINE
                  </span>
                )}
              </div>
              <div className="text-[10px] text-slate-500 font-mono">
                {wsConnected ? 'WebSocket /ws/live' : 'HTTP poll fallback'}
              </div>
            </div>

            <div className="rounded-lg border border-[#232838] border-l-2 border-l-blue-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Live Flows Scored</div>
              <div className="mt-1 font-mono text-2xl font-semibold text-white">
                {gatewayStatus?.total_live_events ?? 0}
              </div>
              <div className="text-[10px] text-slate-500">
                Attacks: {gatewayStatus?.total_live_attacks ?? 0}
              </div>
            </div>

            <div className="rounded-lg border border-[#232838] border-l-2 border-l-cyan-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Gateway CPU / RAM</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                {primaryGw?.cpu_pct != null ? `${primaryGw.cpu_pct}%` : 'N/A'} ·{' '}
                {primaryGw?.rss_memory_mb != null ? `${primaryGw.rss_memory_mb}MB` : 'N/A'}
              </div>
              <div className="text-[10px] text-slate-500 truncate">
                {primaryGw ? `Uptime ${primaryGw.uptime_sec}s` : 'Awaiting heartbeat'}
              </div>
            </div>

            <div className="rounded-lg border border-[#232838] border-l-2 border-l-amber-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Pi CPU Thermal</div>
              <div className="mt-1 font-mono text-xl font-semibold text-amber-300">
                {primaryGw?.temp_c != null ? `${primaryGw.temp_c}°C` : 'N/A'}
              </div>
              <div className="text-[10px] text-slate-500 truncate">
                {primaryGw?.temp_source ?? 'No thermal sensor'}
              </div>
            </div>

            <div className="rounded-lg border border-[#232838] border-l-2 border-l-red-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Socket Drops / Malformed</div>
              <div className="mt-1 font-mono text-lg font-semibold text-slate-100">
                {primaryGw?.capture_stats
                  ? `${primaryGw.capture_stats.socket_drops ?? 0} / ${primaryGw.capture_stats.malformed_packets ?? 0}`
                  : 'N/A'}
              </div>
              <div className="text-[10px] text-slate-500">
                {primaryGw?.capture_stats
                  ? `IPv6:${primaryGw.capture_stats.ipv6_packets ?? 0} VLAN:${primaryGw.capture_stats.vlan_packets ?? 0}`
                  : 'Capture inactive'}
              </div>
            </div>

            <div className="rounded-lg border border-[#232838] border-l-2 border-l-violet-500 bg-[#13161f] p-3.5">
              <div className="text-[11px] text-slate-400">Live Drift (PSI)</div>
              <div className="mt-1 font-mono text-xl font-semibold text-violet-300">
                {gatewayStatus?.live_psi_drift ? gatewayStatus.live_psi_drift.max_psi : 'N/A'}
              </div>
              <div className="text-[10px] text-slate-500 truncate">
                {gatewayStatus?.live_psi_drift
                  ? `${gatewayStatus.live_psi_drift.ood_features.length} OOD features`
                  : 'Needs ≥5 live flows'}
              </div>
            </div>
          </div>

          {/* Live Security Events Table */}
          <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-emerald-400" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                  Live Authenticated Raspberry Pi Security Events
                </h3>
              </div>
              <span className="font-mono text-[11px] text-slate-400">
                Engine: {primaryGw?.inference_engine ?? 'N/A'} · Schema v{primaryGw?.feature_schema_version ?? '1.0.0'}
              </span>
            </div>

            {gatewayStatus && gatewayStatus.recent_events.length > 0 ? (
              <div className="max-h-96 overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-[#151923] border-b border-[#232838] text-slate-400 uppercase text-[10px]">
                    <tr>
                      <th className="px-3 py-2">Timestamp / ID</th>
                      <th className="px-3 py-2">Source → Dest</th>
                      <th className="px-3 py-2">Proto</th>
                      <th className="px-3 py-2">Classification</th>
                      <th className="px-3 py-2">Stage</th>
                      <th className="px-3 py-2 text-right">IF Score</th>
                      <th className="px-3 py-2">Severity</th>
                      <th className="px-3 py-2 text-right">E2E ms</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1f2433]">
                    {gatewayStatus.recent_events.map((ev) => (
                      <tr key={ev.event_id} className="hover:bg-[#1a1f2c]">
                        <td className="px-3 py-2 font-mono text-slate-300">
                          <div>{ev.timestamp}</div>
                          <div className="text-[10px] text-slate-500">{ev.event_id}</div>
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-200">
                          {ev.src_ip}:{ev.src_port} → {ev.dst_ip}:{ev.dst_port}
                        </td>
                        <td className="px-3 py-2 font-mono text-slate-300">{ev.protocol}</td>
                        <td className="px-3 py-2">
                          <span
                            className={`inline-block rounded border px-2 py-0.5 text-[11px] font-medium ${
                              BADGE_STYLE[ev.inference?.verdict_class ?? 'Benign'] ?? BADGE_STYLE.Benign
                            }`}
                          >
                            {ev.inference?.alert ?? 'Benign'}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-slate-400">{ev.inference?.stage ?? '—'}</td>
                        <td className="px-3 py-2 text-right font-mono text-slate-200">
                          {ev.inference?.if_anomaly_score?.toFixed(4) ?? '—'}
                        </td>
                        <td className="px-3 py-2">
                          <span
                            className={`inline-block rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                              SEVERITY_STYLE[ev.severity] ?? SEVERITY_STYLE.LOW
                            }`}
                          >
                            {ev.severity}
                          </span>
                        </td>
                        <td className="px-3 py-2 text-right font-mono text-blue-300">
                          {ev.e2e_latency_ms.toFixed(3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-6 text-xs text-slate-300 space-y-2">
                <div className="font-semibold text-white">No live Raspberry Pi gateway events ingested yet.</div>
                <p className="text-slate-400">
                  Simulated dataset replay is strictly isolated in Simulation Mode. To stream authenticated live flows
                  from a Raspberry Pi 4 or local capture test with <code className="font-mono text-blue-300">X-Gateway-Token</code>:
                </p>
                <pre className="rounded border border-[#232838] bg-[#0e1118] p-3 font-mono text-[11px] text-emerald-300 overflow-x-auto">
                  GATEWAY_AUTH_TOKEN=... python3 ml/pi_gateway_live.py --iface eth0 --backend-url {window.location.origin}
                </pre>
              </div>
            )}
          </div>
        </div>
      ) : (
        <>
          {/* Control Toolbar + Live Pipeline Trace */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mr-1">
              Traffic Feed
            </span>
            {SCENARIOS.map((sc) => {
              const active = scenario === sc.id;
              return (
                <button
                  key={sc.id}
                  onClick={() => {
                    setScenario(sc.id);
                    setFollowLatest(true);
                    fetchNextWindow(sc.id, targetFpr);
                  }}
                  className={`rounded border px-2.5 py-1 text-xs font-medium transition ${
                    active
                      ? sc.id.startsWith('novel_')
                        ? 'border-violet-500/60 bg-violet-500/15 text-violet-200'
                        : 'border-blue-500/60 bg-blue-500/15 text-blue-200'
                      : 'border-[#272d3f] bg-[#13161f] text-slate-400 hover:text-slate-200 hover:border-[#374059]'
                  }`}
                >
                  {sc.label}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center rounded border border-[#272d3f] bg-[#13161f] px-2 py-0.5 text-xs">
              <span className="text-slate-400 mr-1.5 text-[11px]">FPR</span>
              {[0.005, 0.01, 0.02, 0.05].map((fpr) => (
                <button
                  key={fpr}
                  onClick={() => onChangeTargetFpr(fpr)}
                  className={`rounded px-1.5 py-0.5 font-mono text-[11px] transition ${
                    Math.abs(targetFpr - fpr) < 1e-4
                      ? 'bg-blue-500/20 text-blue-300 font-semibold'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {(fpr * 100).toFixed(1)}%
                </button>
              ))}
            </div>

            <div className="flex items-center rounded border border-[#272d3f] bg-[#13161f] p-0.5 text-xs">
              {[
                { label: '0.5x', ms: 1800 },
                { label: '1x', ms: 1100 },
                { label: '3x', ms: 380 },
              ].map((sp) => (
                <button
                  key={sp.label}
                  onClick={() => setSpeedMs(sp.ms)}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                    speedMs === sp.ms ? 'bg-[#232838] text-white font-semibold' : 'text-slate-400'
                  }`}
                >
                  {sp.label}
                </button>
              ))}
            </div>

            <button
              onClick={() => setRunning((r) => !r)}
              className="inline-flex items-center gap-1 rounded border border-[#2d3548] bg-[#13161f] px-2.5 py-1 text-xs font-medium text-slate-200 hover:bg-[#1e2433]"
            >
              {running ? <Pause className="h-3.5 w-3.5 text-amber-400" /> : <Play className="h-3.5 w-3.5 text-emerald-400" />}
              {running ? 'Pause' : 'Resume'}
            </button>

            <button
              onClick={() => fetchNextWindow(scenario, targetFpr)}
              className="inline-flex items-center gap-1 rounded bg-blue-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-blue-500 transition"
            >
              <SkipForward className="h-3.5 w-3.5" />
              Step
            </button>
          </div>
        </div>

        {/* Inline Pipeline Decision Path */}
        <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-1.5 font-mono">
            <span className="rounded border border-[#262c3d] bg-[#181c27] px-2 py-0.5 text-slate-200">
              1. Capture ({activeEvent?.display_src_ip ?? '—'})
            </span>
            <ArrowRight className="h-3 w-3 text-slate-600" />
            <span className="rounded border border-[#262c3d] bg-[#181c27] px-2 py-0.5 text-slate-300">
              2. 18 Behavioural Features
            </span>
            <ArrowRight className="h-3 w-3 text-slate-600" />
            <span
              className={`rounded border px-2 py-0.5 ${
                stage1Active
                  ? 'border-red-500/40 bg-red-500/15 text-red-300 font-semibold'
                  : 'border-[#262c3d] bg-[#181c27] text-slate-400'
              }`}
            >
              3. Stage 1 RF → {activeEvent?.inference.rf_prediction ?? '—'}
            </span>
            <ArrowRight className="h-3 w-3 text-slate-600" />
            <span
              className={`rounded border px-2 py-0.5 ${
                stage2Flagged
                  ? 'border-violet-500/50 bg-violet-500/15 text-violet-300 font-semibold'
                  : !stage1Active && activeEvent
                  ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                  : 'border-[#262c3d] bg-[#181c27] text-slate-500'
              }`}
            >
              4. Stage 2 IF → {activeEvent ? activeEvent.inference.if_anomaly_score.toFixed(3) : '—'} (τ=
              {currentThreshold.toFixed(3)})
            </span>
            <ArrowRight className="h-3 w-3 text-slate-600" />
            <span
              className={`rounded border px-2 py-0.5 font-semibold ${
                BADGE_STYLE[activeEvent?.inference.verdict_class ?? 'Benign'] ?? BADGE_STYLE.Benign
              }`}
            >
              5. {activeEvent?.inference.alert ?? 'Waiting'}
            </span>
          </div>

          <button
            onClick={onOpenDocs}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-400 hover:underline"
          >
            <Info className="h-3 w-3" /> Architecture Docs
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-md border border-red-500/40 bg-red-500/10 px-3.5 py-2 text-xs text-red-300">
          {error}
        </div>
      )}

      {/* Grafana-style KPI Strip with subtle left accent borders */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
        <div className="rounded-lg border border-[#232838] border-l-2 border-l-blue-500 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Windows Analyzed</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-white">{stats.total}</div>
          <div className="text-[10px] text-slate-500">5s non-overlapping</div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-red-500 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Known Attacks (RF)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-red-400">{stats.known}</div>
          <div className="text-[10px] text-slate-500">DoS · DDoS · BruteForce</div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-violet-500 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Unknown Anomalies (IF)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-violet-300">{stats.unknown}</div>
          <div className="text-[10px] text-slate-500">Stage 2 zero-day catch</div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-emerald-500 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">False Alarms / Hr</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-400">
            {timeSplit ? timeSplit.cascade_summary.false_alarms_per_hour_5s_window : '—'}
          </div>
          <div className="text-[10px] text-slate-500">
            FPR {timeSplit ? `${(timeSplit.cascade_summary.benign_fpr * 100).toFixed(2)}%` : '—'} (720 w/hr)
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-blue-400 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Inference Latency</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-blue-300">
            {stats.avgLat < 1
              ? `${(stats.avgLat * 1000).toFixed(0)} `
              : `${stats.avgLat.toFixed(1)} `}
            <span className="text-xs font-normal text-slate-400">
              {stats.avgLat < 1 ? 'µs' : 'ms'}
            </span>
          </div>
          <div className="text-[10px] text-slate-500 truncate">
            {activeEvent?.inference.inference_engine ?? 'Native / Python'} · / 5000 ms
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-amber-500 bg-[#13161f] p-3.5">
          <div className="text-[11px] font-medium text-slate-400">Gateway Memory</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-white">
            {benchmark?.resources.peak_rss_memory_mb ?? '—'}{' '}
            <span className="text-xs font-normal text-slate-400">MB</span>
          </div>
          <div className="text-[10px] text-slate-500">Pi 4 budget: 4,096 MB</div>
        </div>
      </div>

      {/* Main Telemetry Chart + Cascade Decision Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Stage 2 Isolation Forest Anomaly Score Time-Series
              </h3>
              <p className="text-[11px] text-slate-400">
                Threshold τ = {currentThreshold.toFixed(4)} calibrated on Benign Validation ({(targetFpr * 100).toFixed(1)}% FPR)
              </p>
            </div>
            <span className="rounded border border-[#2a3042] bg-[#13161f] px-2 py-0.5 font-mono text-[11px] text-slate-300">
              τ = {currentThreshold.toFixed(4)}
            </span>
          </div>

          <div className="p-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <defs>
                  <linearGradient id="ifArea" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.32} />
                    <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis dataKey="id" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} domain={[0.3, 'auto']} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <ReferenceLine
                  y={currentThreshold}
                  stroke="#ef4444"
                  strokeDasharray="4 4"
                  strokeWidth={1.75}
                  label={{
                    value: `Threshold ${currentThreshold.toFixed(3)}`,
                    position: 'insideTopRight',
                    fill: '#f87171',
                    fontSize: 11,
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="score"
                  stroke="#3b82f6"
                  strokeWidth={2}
                  fill="url(#ifArea)"
                  isAnimationActive={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Decision Inspector */}
        <div className="lg:col-span-5 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden flex flex-col justify-between">
          {activeEvent ? (
            <>
              <div>
                <div className="flex items-center justify-between gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
                  <div>
                    <div className="font-mono text-[11px] text-slate-400">
                      {activeEvent.window_id} · {activeEvent.timestamp} · {activeEvent.display_src_ip}
                    </div>
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-100 flex items-center gap-2">
                      Cascade Decision Inspector
                      {!followLatest && (
                        <button
                          onClick={() => {
                            setFollowLatest(true);
                            setSelectedId(null);
                          }}
                          className="rounded border border-blue-500/40 bg-blue-500/15 px-1.5 py-0.5 text-[10px] font-medium text-blue-300"
                        >
                          Follow Live
                        </button>
                      )}
                    </h3>
                  </div>

                  <span
                    className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[11px] font-semibold ${
                      BADGE_STYLE[activeEvent.inference.verdict_class] ?? BADGE_STYLE.Benign
                    }`}
                  >
                    {activeEvent.inference.is_attack ? (
                      <AlertTriangle className="h-3 w-3" />
                    ) : (
                      <ShieldCheck className="h-3 w-3" />
                    )}
                    {activeEvent.inference.alert}
                  </span>
                </div>

                <div className="p-4 space-y-3">
                  {activeEvent.novel_zero_day_mode && (
                    <div className="rounded border border-violet-500/40 bg-violet-500/10 px-2.5 py-1.5 text-[11px] text-violet-200">
                      <strong>LOAO Zero-Day Mode:</strong> Running{' '}
                      <code className="font-mono">{activeEvent.model_mode}</code> (RF never trained on{' '}
                      <strong>{activeEvent.ground_truth}</strong>).
                    </div>
                  )}

                  <div>
                    <div className="flex justify-between text-[11px] mb-1.5">
                      <span className="font-semibold text-slate-300">
                        Stage 1 · Random Forest Probabilities
                      </span>
                      <span className="font-mono text-slate-400">
                        Pred: <strong className="text-white">{activeEvent.inference.rf_prediction}</strong>
                      </span>
                    </div>
                    <div className="space-y-1.5">
                      {Object.entries(activeEvent.inference.rf_probabilities)
                        .sort((a, b) => b[1] - a[1])
                        .map(([cls, prob]) => (
                          <div key={cls}>
                            <div className="flex justify-between text-[11px]">
                              <span className="text-slate-400">{cls}</span>
                              <span className="font-mono text-slate-200">{(prob * 100).toFixed(1)}%</span>
                            </div>
                            <div className="mt-0.5 h-1.5 w-full rounded-sm bg-[#1f2433] overflow-hidden">
                              <div
                                className="h-full rounded-sm"
                                style={{
                                  width: `${Math.max(2, prob * 100)}%`,
                                  backgroundColor:
                                    cls === 'Benign'
                                      ? '#22c55e'
                                      : cls === 'BruteForce'
                                      ? '#eab308'
                                      : '#ef4444',
                                }}
                              />
                            </div>
                          </div>
                        ))}
                    </div>
                  </div>

                  <div className="rounded border border-[#232838] bg-[#181c27] p-2.5 text-[11px] space-y-1">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Stage 2 IF Anomaly Score</span>
                      <span
                        className={`font-mono font-semibold ${
                          activeEvent.inference.if_anomaly_score > activeEvent.inference.if_threshold
                            ? 'text-violet-300'
                            : 'text-emerald-400'
                        }`}
                      >
                        {activeEvent.inference.if_anomaly_score.toFixed(4)} / τ=
                        {activeEvent.inference.if_threshold.toFixed(4)}
                      </span>
                    </div>
                    <div className="flex justify-between font-mono text-slate-400">
                      <span>Ground Truth: {activeEvent.ground_truth}</span>
                      <span>Latency: {activeEvent.inference.latency_ms} ms</span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="px-4 pb-4 space-y-2.5">
                <div className="grid grid-cols-3 gap-2 text-[11px]">
                  {[
                    ['Pkts/s', activeEvent.features['Flow Pkts/s']?.toFixed(1)],
                    ['Bytes/s', activeEvent.features['Flow Byts/s']?.toFixed(1)],
                    ['SYN Flags', activeEvent.features['SYN Flag Cnt']?.toFixed(0)],
                  ].map(([k, v]) => (
                    <div key={String(k)} className="rounded border border-[#232838] bg-[#181c27] px-2.5 py-1.5">
                      <div className="text-[10px] text-slate-500 uppercase">{k}</div>
                      <div className="font-mono font-semibold text-slate-100">{v}</div>
                    </div>
                  ))}
                </div>

                <div className="flex gap-2">
                  <button
                    onClick={() => handleAnalyzeAlert(activeEvent)}
                    disabled={aiLoading}
                    className="flex-1 inline-flex items-center justify-center gap-1.5 rounded border border-blue-500/40 bg-blue-500/15 px-3 py-1.5 text-xs font-medium text-blue-200 hover:bg-blue-500/25 disabled:opacity-50 transition"
                  >
                    <Sparkles className="h-3.5 w-3.5" />
                    {aiLoading ? 'Analyzing with Gemini...' : 'AI Alert Triage'}
                  </button>
                  {onOpenAiAnalyst && (
                    <button
                      onClick={onOpenAiAnalyst}
                      className="inline-flex items-center gap-1.5 rounded border border-[#2d3548] bg-[#181c27] px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-blue-500/50 transition"
                    >
                      <Bot className="h-3.5 w-3.5 text-blue-400" />
                      Ask AI
                    </button>
                  )}
                </div>
              </div>
            </>
          ) : (
            <div className="p-4 text-xs text-slate-400">Waiting for incoming window...</div>
          )}
        </div>
      </div>

      {/* Gemini AI Alert Triage Panel (renders when triggered) */}
      {(aiAlert || aiError) && (
        <div className="rounded-lg border border-blue-500/40 bg-[#13161f] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-blue-400" />
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-100">
                Gemini AI Alert Triage {aiAlert?.window_id ? `· ${aiAlert.window_id}` : ''}
              </span>
            </div>
            {aiAlert && (
              <div className="flex items-center gap-2">
                <span className="font-mono text-[10px] text-slate-400">{aiAlert.model}</span>
                <span
                  className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${
                    aiAlert.severity === 'CRITICAL' || aiAlert.severity === 'HIGH'
                      ? 'border-red-500/40 bg-red-500/15 text-red-300'
                      : aiAlert.severity === 'MEDIUM'
                      ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                      : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  }`}
                >
                  {aiAlert.severity}
                </span>
              </div>
            )}
          </div>
          {aiError ? (
            <div className="p-3.5 text-xs text-red-300">{aiError}</div>
          ) : (
            aiAlert && (
              <div className="p-4 grid grid-cols-1 gap-4 lg:grid-cols-12 text-xs">
                <div className="lg:col-span-7 space-y-2">
                  <div className="text-sm font-semibold text-white">{aiAlert.headline}</div>
                  <p className="text-slate-300 leading-relaxed">{aiAlert.explanation}</p>
                  <div className="rounded border border-[#232838] bg-[#181c27] px-3 py-2 text-[11px] text-slate-400">
                    <strong className="text-slate-200">False-Positive Verification:</strong>{' '}
                    {aiAlert.false_positive_check}
                  </div>
                </div>
                <div className="lg:col-span-5 rounded border border-[#232838] bg-[#181c27] p-3">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-300 mb-2">
                    Raspberry Pi Gateway Mitigation Steps
                  </div>
                  <ul className="space-y-1.5 text-[11px] text-slate-200">
                    {(aiAlert.mitigation_steps ?? []).map((step, idx) => (
                      <li key={idx} className="font-mono leading-snug">
                        {idx + 1}. {step}
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
            )
          )}
        </div>
      )}

      {/* Dense Grafana-style Event Table */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="flex items-center justify-between border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Held-Out Replay Event Log (Simulation Mode)
          </h3>
          <span className="text-[11px] text-slate-400">
            Click any row to pin Stage 1 &amp; Stage 2 scores
          </span>
        </div>
        <div className="max-h-72 overflow-y-auto">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-[#151923] border-b border-[#232838] text-slate-400 uppercase text-[10px] tracking-wider">
              <tr>
                <th className="px-4 py-2">Window</th>
                <th className="px-4 py-2">Src IP (UI only)</th>
                <th className="px-4 py-2">Stage 1 RF</th>
                <th className="px-4 py-2">Stage 2 IF Score</th>
                <th className="px-4 py-2">Final Verdict</th>
                <th className="px-4 py-2">Ground Truth</th>
                <th className="px-4 py-2 text-right">Latency</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1f2433]">
              {events.map((ev) => {
                const isSel = activeEvent?.window_id === ev.window_id;
                return (
                  <tr
                    key={ev.window_id}
                    onClick={() => {
                      setFollowLatest(false);
                      setSelectedId(ev.window_id);
                    }}
                    className={`cursor-pointer transition hover:bg-[#1a1f2c] ${
                      isSel ? 'bg-[#1d2436]' : ''
                    }`}
                  >
                    <td className="px-4 py-2 font-mono text-slate-200">
                      {ev.window_id} <span className="text-slate-500">{ev.timestamp}</span>
                    </td>
                    <td className="px-4 py-2 font-mono text-slate-400">{ev.display_src_ip}</td>
                    <td className="px-4 py-2 font-mono text-slate-200">{ev.inference.rf_prediction}</td>
                    <td className="px-4 py-2 font-mono text-slate-200">
                      {ev.inference.if_anomaly_score.toFixed(4)}
                    </td>
                    <td className="px-4 py-2">
                      <span
                        className={`inline-block rounded border px-2 py-0.5 text-[11px] font-medium ${
                          BADGE_STYLE[ev.inference.verdict_class] ?? BADGE_STYLE.Benign
                        }`}
                      >
                        {ev.inference.alert}
                      </span>
                    </td>
                    <td className="px-4 py-2 text-slate-400">
                      {ev.ground_truth}
                      {ev.novel_zero_day_mode && (
                        <span className="ml-1.5 rounded border border-violet-500/40 bg-violet-500/15 px-1 py-0.2 font-mono text-[10px] text-violet-300">
                          LOAO
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2 text-right font-mono text-blue-300">
                      {ev.inference.latency_ms < 0.5
                        ? `${(ev.inference.latency_ms * 1000).toFixed(0)} µs`
                        : `${ev.inference.latency_ms.toFixed(2)} ms`}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
        </>
      )}
    </div>
  );
};
