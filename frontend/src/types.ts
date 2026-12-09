export interface PerClassMetric {
  precision: number;
  recall: number;
  fnr?: number;
  f1: number;
  support: number;
}

export interface CurvePoint {
  x: number;
  y: number;
}

export interface TimeSplitResults {
  dataset_stats: {
    files_loaded: string[];
    rows_before_dedup: number;
    rows_after_dedup: number;
    rows_used: number;
    class_distribution: Record<string, number>;
    feature_count: number;
    feature_names: string[];
  };
  split_metadata: {
    train_rows: number;
    benign_val_rows: number;
    test_rows: number;
    train_distribution: Record<string, number>;
    test_distribution: Record<string, number>;
    train_time_min: string;
    train_time_max: string;
    test_time_min: string;
    test_time_max: string;
  };
  target_fpr: number;
  if_calibration: {
    target_fpr: number;
    percentile: number;
    threshold: number;
    val_score_min: number;
    val_score_median: number;
    val_score_p95: number;
    val_score_p99: number;
    val_score_max: number;
  };
  classes: string[];
  accuracy: number;
  balanced_accuracy?: number;
  balanced_accuracy_ci95?: [number, number];
  mcc?: number;
  macro_f1: number;
  macro_f1_ci95?: [number, number];
  weighted_f1: number;
  per_class: Record<string, PerClassMetric>;
  confusion_matrix: {
    labels: string[];
    matrix: number[][];
  };
  supervised_baselines?: {
    model: string;
    macro_f1: number;
    balanced_accuracy: number;
    mcc: number;
    accuracy: number;
  }[];
  threshold_sensitivity?: {
    target_fpr: number;
    threshold: number;
    benign_fpr: number;
    attack_recall: number;
    false_alarms_per_hour: number;
  }[];
  model_footprint?: {
    joblib_size_mb: number;
    rf_estimators: number;
    rf_max_depth: number;
    rf_total_nodes: number;
    if_estimators: number;
    if_max_samples: number;
    if_total_nodes: number;
  };
  cascade_summary: {
    attack_recall: number;
    benign_fpr: number;
    false_alarms_per_hour_5s_window: number;
    unknown_flagged_on_benign: number;
    unknown_flagged_on_known_attack: number;
  };
  roc_curves: Record<string, { auc: number; points: CurvePoint[] }>;
  pr_curves: Record<string, { ap: number; points: CurvePoint[] }>;
  feature_importances: { feature: string; importance: number }[];
}

export interface LoaoDetectorRow {
  detector: string;
  novel_attack_recall: number;
  benign_fpr: number;
  false_alarms_per_hour: number;
  caught_as_unknown_anomaly?: number;
  caught_as_known_proxy?: number;
}

export interface LoaoExperiment {
  held_out_attack: string;
  held_out_test_samples: number;
  benign_test_samples: number;
  if_threshold: number;
  detectors: LoaoDetectorRow[];
}

export interface LoaoResults {
  target_fpr: number;
  window_seconds: number;
  windows_per_hour: number;
  rule_baseline_thresholds: Record<string, number>;
  experiments: LoaoExperiment[];
}

export interface EdgeBenchmarkResults {
  host_info: {
    platform: string;
    machine: string;
    cpu_count: number;
    is_raspberry_pi: boolean;
    temperature_source: string;
  };
  benchmark_config: {
    duration_sec: number;
    recommended_pi_soak_sec: number;
    windows_processed: number;
    window_size_seconds: number;
  };
  latency_ms: {
    p50: number;
    p95: number;
    p99: number;
    mean: number;
    max: number;
  };
  resources: {
    avg_system_cpu_pct: number;
    peak_rss_memory_mb: number;
    avg_rss_memory_mb: number;
    temp_min_c: number | null;
    temp_max_c: number | null;
  };
  raspberry_pi_4_reference_budget: {
    target_window_budget_ms: number;
    ram_total_mb: number;
    thermal_throttle_c: number;
    note: string;
  };
  timeline: {
    elapsed_sec: number;
    latency_ms: number;
    process_cpu_pct: number;
    system_cpu_pct: number;
    rss_memory_mb: number;
    temp_c: number | null;
  }[];
}

export interface FeatureDoc {
  index: number;
  name: string;
  category: string;
  description: string;
  unit: string;
}

export interface FeatureDocsPayload {
  feature_names: string[];
  features: FeatureDoc[];
  excluded_columns: string[];
}

export interface InferenceResult {
  alert: string;
  verdict_class: string;
  stage: string;
  is_attack: boolean;
  rf_prediction: string;
  rf_probabilities: Record<string, number>;
  if_anomaly_score: number;
  if_threshold: number;
  threshold_margin: number;
  latency_ms: number;
  inference_engine?: string;
  model_mode?: string;
  target_fpr?: number;
}

export interface ReplayEvent {
  window_id: string;
  source_mode?: string;
  timestamp: string;
  display_src_ip: string;
  ground_truth: string;
  novel_zero_day_mode: boolean;
  model_mode: string;
  features: Record<string, number>;
  inference: InferenceResult;
}

export interface PsiFeatureRow {
  feature: string;
  psi: number;
  status: 'stable' | 'moderate_drift' | 'ood' | string;
  train_median?: number;
  target_median?: number;
  train_p95?: number;
  target_p95?: number;
}

export interface PsiReport {
  sample_count: number;
  max_psi: number;
  mean_psi: number;
  ood_features: string[];
  per_feature: PsiFeatureRow[];
}

export interface DriftResponse {
  schema_version?: string;
  reference_split?: string;
  chronological_test_psi?: PsiReport;
  live_psi_drift?: PsiReport | null;
  live_sample_count?: number;
}

export interface GatewayHeartbeatInfo {
  gateway_id: string;
  connected: boolean;
  heartbeat_age_sec: number;
  uptime_sec: number;
  capture_active: boolean;
  inference_engine: string;
  feature_schema_version?: string;
  cpu_pct: number | null;
  rss_memory_mb: number | null;
  temp_c: number | null;
  temp_source?: string;
  capture_stats?: Record<string, number>;
  buffered_events?: number;
  last_seen_utc?: string;
}

export interface GatewayIngestItem {
  event_id: string;
  gateway_id: string;
  source_mode: string;
  feature_schema_version: string;
  timestamp: string;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: string;
  packet_count: number;
  fwd_packets?: number;
  bwd_packets?: number;
  severity: string;
  capture_extract_ms: number;
  e2e_latency_ms: number;
  features: Record<string, number>;
  inference: InferenceResult;
}

export interface GatewayStatusResponse {
  gateway_connected: boolean;
  gateways: GatewayHeartbeatInfo[];
  total_live_events: number;
  total_live_attacks: number;
  recent_events: GatewayIngestItem[];
  live_psi_drift: PsiReport | null;
  source_mode?: string;
  gateway_auth_configured?: boolean;
}

export interface AiAskResponse {
  answer: string;
  model: string;
  grounded_in_window?: string | null;
}

export interface AiAlertResponse {
  severity: 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | string;
  headline: string;
  explanation: string;
  mitigation_steps: string[];
  false_positive_check: string;
  model: string;
  window_id?: string;
}
