import type {
  AiAlertResponse,
  AiAskResponse,
  DriftResponse,
  EdgeBenchmarkResults,
  FeatureDocsPayload,
  GatewayStatusResponse,
  InferenceResult,
  LoaoResults,
  ReplayEvent,
  TimeSplitResults,
} from './types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    fetchJson<{
      status: string;
      model_loaded: boolean;
      feature_count: number;
      if_threshold: number;
      inference_engine?: string;
      gateway_connected?: boolean;
      gateway_auth_configured?: boolean;
    }>('/api/health'),
  overview: () => fetchJson<Record<string, any>>('/api/overview'),
  timeSplit: () => fetchJson<TimeSplitResults>('/api/metrics/time-split'),
  loao: () => fetchJson<LoaoResults>('/api/metrics/loao'),
  benchmark: () => fetchJson<EdgeBenchmarkResults>('/api/metrics/benchmark'),
  drift: () => fetchJson<DriftResponse>('/api/metrics/drift'),
  gatewayStatus: () => fetchJson<GatewayStatusResponse>('/api/gateway/status'),
  features: () => fetchJson<FeatureDocsPayload>('/api/features'),
  samples: () =>
    fetchJson<{
      presets: Record<string, { ground_truth: string; features: Record<string, number> }>;
      total_samples: number;
      fpr_curve: Record<string, number>;
    }>('/api/samples'),
  replayNext: (scenario: string, target_fpr?: number) =>
    fetchJson<ReplayEvent>('/api/replay/next', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ scenario, target_fpr }),
    }),
  predict: (features: Record<string, number>, model_mode = 'full', target_fpr?: number) =>
    fetchJson<InferenceResult>('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ features, model_mode, target_fpr }),
    }),
  runLiveBenchmark: (iterations = 300) =>
    fetchJson<{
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
      timeline?: {
        elapsed_sec: number;
        latency_ms: number;
        process_cpu_pct: number;
        system_cpu_pct: number;
        rss_memory_mb: number;
        temp_c: number | null;
      }[];
    }>('/api/benchmark/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ iterations }),
    }),
  aiAsk: (
    question: string,
    window_context?: ReplayEvent | null,
    history?: { role: string; text: string }[]
  ) =>
    fetchJson<AiAskResponse>('/api/ai/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, window_context: window_context ?? null, history: history ?? [] }),
    }),
  aiAlert: (window_event: ReplayEvent) =>
    fetchJson<AiAlertResponse>('/api/ai/alert', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ window_event }),
    }),
};
