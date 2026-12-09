import React, { useState } from 'react';
import { ArrowRight, Check, Database, GitBranch, Layers, Lock, Terminal } from 'lucide-react';
import type { FeatureDocsPayload, LoaoResults, TimeSplitResults } from '../types';

interface Props {
  timeSplit: TimeSplitResults | null;
  loao: LoaoResults | null;
  featureDocs: FeatureDocsPayload | null;
}

const STAGES = [
  {
    id: 1,
    code: 'STAGE 01',
    title: 'Gateway Packet Capture & 5s Windowing',
    subtitle: 'Local LAN bridge (eth0 -> br0) on Raspberry Pi 4',
    summary:
      'Instead of forwarding packet captures to a cloud SIEM or inspecting payloads, the Raspberry Pi 4 gateway groups observed traffic into 5-second behavioural windows per source IP.',
    details: [
      'Window duration: W = 5 seconds (720 windows/hour per monitored host).',
      'Zero payload bytes are read or stored — works identically on TLS 1.3 encrypted LAN traffic.',
      'Identifier metadata (Src IP, Dst IP, Src Port, Dst Port, Flow ID, Timestamp) is stripped before the vector enters any ML model so classifiers cannot memorize IPs or capture hours.',
    ],
  },
  {
    id: 2,
    code: 'STAGE 02',
    title: '18-Dimensional Behavioural Feature Extraction',
    subtitle: 'Volume, packet geometry, rates, IAT, and TCP state flags',
    summary:
      'Every window is summarized purely into 18 protocol-agnostic behavioural statistics spanning five signal families.',
    details: [
      'Volume & Counts (4): Tot Fwd Pkts, Tot Bwd Pkts, TotLen Fwd Pkts, TotLen Bwd Pkts.',
      'Packet Size Geometry (4): Fwd Pkt Len Mean, Bwd Pkt Len Mean, Pkt Len Mean, Pkt Len Std.',
      'Duration & Throughput Rates (3): Flow Duration (µs), Flow Byts/s, Flow Pkts/s.',
      'Inter-Arrival Timing (3): Flow IAT Mean, Flow IAT Std, Flow IAT Max — exposes automated floods vs human jitter.',
      'TCP Flag Counts (4): FIN Flag Cnt, SYN Flag Cnt, RST Flag Cnt, ACK Flag Cnt — captures SYN floods & SSH/FTP brute-force handshakes.',
    ],
  },
  {
    id: 3,
    code: 'STAGE 03',
    title: 'Stage 1: Supervised Random Forest (Known Signatures)',
    subtitle: '120 trees · max_depth=20 · class_weight="balanced" on Train',
    summary:
      'Fast multi-class classifier trained on chronological historical traffic to recognize known attack families.',
    details: [
      'Outputs class probabilities over {Benign, DoS, DDoS, BruteForce}.',
      'Class imbalance is handled strictly via class_weight="balanced" on Train only — zero synthetic oversampling before splitting.',
      'If predicted class != Benign, the cascade emits "Known: <class>" immediately without running Stage 2.',
    ],
  },
  {
    id: 4,
    code: 'STAGE 04',
    title: 'Stage 2: Unsupervised Isolation Forest (Unseen Attack Guard)',
    subtitle: 'Fitted ONLY on Benign Train · log1p + RobustScaler · 1% FPR threshold',
    summary:
      'Closed-set classifiers fail silently on unseen attack families (predicting "Benign"). Stage 2 audits every window Stage 1 cleared as Benign against a learned manifold of normal traffic.',
    details: [
      'Applying log1p + RobustScaler(5%, 95%) fitted ONLY on Benign Train prevents heavy-tailed benign elephant flows from masking structural anomalies.',
      'Isolation Forest (150 trees, max_samples=4096) computes anomaly score s(x) = -score_samples(x); higher means shorter isolation path.',
      'Threshold τ is set strictly as the (1 - target_fpr) percentile on a held-out Benign Validation split (never tuned on held-out attacks).',
    ],
  },
  {
    id: 5,
    code: 'STAGE 05',
    title: 'Cascade Decision & False-Alarm Budget',
    subtitle: 'Actionable SOC verdicts with bounded false alarms per hour',
    summary:
      'Combines supervised accuracy on known threats with bounded-FPR anomaly detection for unseen attacks.',
    details: [
      'Verdict 1 — Known Attack: RF != Benign -> emit "Known: DoS / DDoS / BruteForce".',
      'Verdict 2 — Novel Threat: RF == Benign AND s(x) > τ -> emit "Unknown anomaly".',
      'Verdict 3 — Cleared Normal: RF == Benign AND s(x) <= τ -> pass as "Benign".',
      'False Alarms/Hour = Benign FPR × 720 (5-second windows per hour).',
    ],
  },
];

export const HowItWorksView: React.FC<Props> = ({ timeSplit, loao, featureDocs }) => {
  const [selectedStage, setSelectedStage] = useState<number>(1);
  const stage = STAGES.find((s) => s.id === selectedStage) ?? STAGES[0];

  const threshold = timeSplit?.if_calibration.threshold ?? 0.619;
  const valMedian = timeSplit?.if_calibration.val_score_median ?? 0.45;
  const valP95 = timeSplit?.if_calibration.val_score_p95 ?? 0.58;

  return (
    <div className="space-y-5">
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="border-b border-[#232838] bg-[#191d28] px-5 py-3 flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-blue-400">
              Technical Architecture &amp; Methodology
            </div>
            <h2 className="mt-0.5 text-base font-semibold text-white">
              How the Two-Stage Cascade Detects Known &amp; Zero-Day Attacks on Raspberry Pi 4
            </h2>
          </div>
          <div className="rounded border border-[#2a3042] bg-[#13161f] px-3 py-1.5 text-[11px] font-mono text-slate-300">
            RF(120) + IF(150) · 18 Features · 5s Window (720/hr)
          </div>
        </div>

        <div className="p-5 space-y-4">
          <p className="max-w-4xl text-xs leading-relaxed text-slate-400">
            Supervised classifiers excel at known signatures (89.5% macro-F1 on CSE-CIC-IDS2018) but exhibit
            near-0% recall on novel attack families. Cascading Random Forest before a Benign-calibrated
            Isolation Forest delivers high-accuracy attribution and zero-day coverage inside the Raspberry Pi 4
            memory and latency budget.
          </p>

          <div className="grid grid-cols-1 gap-2 md:grid-cols-5">
            {STAGES.map((st, idx) => {
              const active = st.id === selectedStage;
              return (
                <button
                  key={st.id}
                  onClick={() => setSelectedStage(st.id)}
                  className={`flex flex-col items-start rounded-md border p-3 text-left transition ${
                    active
                      ? 'border-blue-500/60 bg-blue-500/10'
                      : 'border-[#232838] bg-[#181c27] hover:border-[#343c52]'
                  }`}
                >
                  <div className="flex w-full items-center justify-between">
                    <span
                      className={`font-mono text-[10px] font-semibold ${
                        active ? 'text-blue-400' : 'text-slate-400'
                      }`}
                    >
                      {st.code}
                    </span>
                    {idx < STAGES.length - 1 && (
                      <ArrowRight className="hidden h-3 w-3 text-slate-600 md:block" />
                    )}
                  </div>
                  <div className="mt-1 text-xs font-semibold text-slate-100 leading-snug">
                    {st.title.replace(/^Stage \d:\s*/, '')}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="rounded-md border border-[#232838] bg-[#181c27] p-4">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#232838] pb-2.5">
              <div>
                <span className="font-mono text-xs font-semibold text-blue-400">{stage.code}</span>
                <h3 className="text-sm font-semibold text-white">{stage.title}</h3>
              </div>
              <span className="font-mono text-[11px] text-slate-400">{stage.subtitle}</span>
            </div>
            <p className="mt-3 text-xs leading-relaxed text-slate-200">{stage.summary}</p>
            <ul className="mt-3 space-y-1.5">
              {stage.details.map((line, i) => (
                <li key={i} className="flex items-start gap-2 text-xs text-slate-400">
                  <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                  <span>{line}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>

      {/* Pseudocode + Anti-Leakage Split */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <Terminal className="h-4 w-4 text-blue-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Cascade Inference Pseudocode &amp; Threshold Calibration
            </h3>
          </div>
          <div className="p-4 space-y-4">
            <pre className="overflow-x-auto rounded-md border border-[#232838] bg-[#0b0d13] p-3.5 font-mono text-[11.5px] leading-relaxed text-slate-200">
{`def classify_window(x_18):
    # Stage 1: Supervised Random Forest (known signatures)
    rf_class = random_forest.predict(x_18)
    if rf_class != "Benign":
        return f"Known: {rf_class}"

    # Stage 2: Runs ONLY if RF cleared the window as Benign
    z = robust_scaler.transform(np.log1p(x_18))   # fit on Benign Train only
    score = -isolation_forest.score_samples(z)    # higher = more anomalous

    # τ calibrated at 99th pct of held-out Benign Validation (1% target FPR)
    if score > ${threshold.toFixed(4)}:
        return "Unknown anomaly"                  # zero-day candidate
    return "Benign"`}
            </pre>

            <div className="grid grid-cols-3 gap-3 text-xs">
              <div className="rounded border border-[#232838] bg-[#181c27] p-2.5">
                <div className="text-[11px] text-slate-400">Benign Val Median</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                  {valMedian.toFixed(4)}
                </div>
              </div>
              <div className="rounded border border-[#232838] bg-[#181c27] p-2.5">
                <div className="text-[11px] text-slate-400">Benign Val p95</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-white">
                  {valP95.toFixed(4)}
                </div>
              </div>
              <div className="rounded border border-red-500/40 bg-red-500/10 p-2.5">
                <div className="text-[11px] text-red-300">Threshold τ (p99)</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-red-300">
                  {threshold.toFixed(4)}
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <GitBranch className="h-4 w-4 text-blue-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Chronological Splitting &amp; Anti-Leakage Guarantees
            </h3>
          </div>

          <div className="p-4 space-y-4">
            <p className="text-xs leading-relaxed text-slate-400">
              Random splits allow adjacent flows from the same attack burst to leak into both train and test.
              Here, every campaign is sorted strictly by <code className="font-mono text-slate-200">Timestamp</code>{' '}
              before splitting:
            </p>

            <div className="space-y-3">
              <div>
                <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                  <span>Benign Traffic Stream (Earlier → Later)</span>
                  <span className="font-mono text-slate-300">
                    {(
                      (timeSplit?.split_metadata.train_distribution.Benign ?? 0) +
                      (timeSplit?.split_metadata.benign_val_rows ?? 0) +
                      (timeSplit?.split_metadata.test_distribution.Benign ?? 0)
                    ).toLocaleString()}{' '}
                    rows
                  </span>
                </div>
                <div className="flex h-7 w-full overflow-hidden rounded border border-[#232838] font-mono text-[10px] font-semibold">
                  <div className="flex items-center justify-center bg-blue-500/20 text-blue-300" style={{ width: '60%' }}>
                    60% Train (RF + IF)
                  </div>
                  <div
                    className="flex items-center justify-center border-x border-[#232838] bg-amber-500/20 text-amber-300"
                    style={{ width: '15%' }}
                  >
                    15% Val (τ)
                  </div>
                  <div className="flex items-center justify-center bg-emerald-500/20 text-emerald-300" style={{ width: '25%' }}>
                    25% Test
                  </div>
                </div>
              </div>

              <div>
                <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                  <span>Attack Campaigns (DoS · DDoS · BruteForce)</span>
                  <span className="font-mono text-slate-300">Held out 1-by-1 in LOAO</span>
                </div>
                <div className="flex h-7 w-full overflow-hidden rounded border border-[#232838] font-mono text-[10px] font-semibold">
                  <div className="flex items-center justify-center bg-red-500/20 text-red-300" style={{ width: '75%' }}>
                    75% Earlier Attack Train (Excluded in LOAO)
                  </div>
                  <div
                    className="flex items-center justify-center border-l border-[#232838] bg-violet-500/20 text-violet-300"
                    style={{ width: '25%' }}
                  >
                    25% Later Test
                  </div>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded border border-[#232838] bg-[#181c27] p-3">
                <div className="flex items-center gap-1.5 font-semibold text-emerald-400">
                  <Database className="h-3.5 w-3.5" /> Used as Features (18)
                </div>
                <p className="mt-1 text-[11px] text-slate-400">
                  Packet/byte counts, mean &amp; std packet size, flow duration, byte/packet rates, IAT stats, TCP flags.
                </p>
              </div>
              <div className="rounded border border-[#232838] bg-[#181c27] p-3">
                <div className="flex items-center gap-1.5 font-semibold text-red-400">
                  <Lock className="h-3.5 w-3.5" /> Explicitly Dropped
                </div>
                <p className="mt-1 font-mono text-[11px] text-slate-400">
                  {(featureDocs?.excluded_columns ?? ['Src IP', 'Dst IP', 'Dst Port', 'Timestamp']).join(', ')}
                </p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Empirical LOAO Summary */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="flex items-center gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
          <Layers className="h-4 w-4 text-blue-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Empirical Proof: Leave-One-Attack-Out (LOAO) Summary &amp; Design Trade-offs
          </h3>
        </div>
        <div className="p-4 space-y-3">
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3 text-xs">
            {(loao?.experiments ?? []).map((exp) => {
              const rf = exp.detectors.find((d) => d.detector === 'RF Alone');
              const cas = exp.detectors.find((d) => d.detector === 'Cascade (RF + IF)');
              const rule = exp.detectors.find((d) => d.detector === 'Threshold-Rule Baseline');
              return (
                <div key={exp.held_out_attack} className="rounded-md border border-[#232838] bg-[#181c27] p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">When {exp.held_out_attack} is Unseen</span>
                    <span className="font-mono text-[11px] text-slate-400">
                      n={exp.held_out_test_samples.toLocaleString()}
                    </span>
                  </div>
                  <div className="mt-2.5 space-y-1.5 font-mono text-[11px]">
                    <div className="flex justify-between">
                      <span className="text-slate-400">RF Alone Recall:</span>
                      <span className="text-red-400">{((rf?.novel_attack_recall ?? 0) * 100).toFixed(2)}%</span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Threshold Rule Recall:</span>
                      <span className="text-amber-400">
                        {((rule?.novel_attack_recall ?? 0) * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="flex justify-between font-semibold">
                      <span className="text-slate-200">Cascade (RF + IF):</span>
                      <span className="text-violet-300">
                        {((cas?.novel_attack_recall ?? 0) * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="flex justify-between border-t border-[#232838] pt-1.5">
                      <span className="text-slate-400">Cascade FA / Hour:</span>
                      <span className="text-slate-200">{cas?.false_alarms_per_hour ?? 0} / hr</span>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
          <p className="text-[11px] text-slate-400">
            <strong className="text-slate-200">Research Note:</strong> On single-flow records (where UNB stripped source
            IP), unseen volumetric DoS flows stand out clearly (19.25% recall at strict 1% FPR, 55%+ at 3% FPR),
            whereas individual HOIC HTTP / SSH flows resemble single normal sessions — motivating 5-second per-source-IP
            window aggregation on the live Raspberry Pi gateway.
          </p>
        </div>
      </div>
    </div>
  );
};
