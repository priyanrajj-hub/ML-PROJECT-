import React, { useState } from 'react';
import { BarChart3, CheckCircle2, Layers, ShieldCheck } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { DriftResponse, TimeSplitResults } from '../types';

interface Props {
  data: TimeSplitResults | null;
  drift?: DriftResponse | null;
}

const CLASS_COLORS: Record<string, string> = {
  Benign: '#22c55e',
  DoS: '#ef4444',
  DDoS: '#3b82f6',
  BruteForce: '#eab308',
};

export const TimeSplitView: React.FC<Props> = ({ data, drift }) => {
  const [curveTab, setCurveTab] = useState<'roc' | 'pr'>('roc');

  if (!data) {
    return <div className="text-xs text-slate-400">Loading time-split evaluation metrics...</div>;
  }

  const cmLabels = data.confusion_matrix.labels;
  const cmMatrix = data.confusion_matrix.matrix;
  const activeCurves = curveTab === 'roc' ? data.roc_curves : data.pr_curves;
  const curveClasses = Object.keys(activeCurves);
  const topFeatures = data.feature_importances.slice(0, 12);

  return (
    <div className="space-y-4">
      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-6">
        <div className="rounded-lg border border-[#232838] border-l-2 border-l-blue-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">Macro F1 (Time-Split)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-blue-300">
            {(data.macro_f1 * 100).toFixed(2)}%
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {data.macro_f1_ci95
              ? `95% CI [${(data.macro_f1_ci95[0] * 100).toFixed(1)}–${(data.macro_f1_ci95[1] * 100).toFixed(1)}%]`
              : `Weighted F1: ${(data.weighted_f1 * 100).toFixed(2)}%`}
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-cyan-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">Balanced Accuracy</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-cyan-300">
            {data.balanced_accuracy != null ? `${(data.balanced_accuracy * 100).toFixed(2)}%` : '—'}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {data.balanced_accuracy_ci95
              ? `95% CI [${(data.balanced_accuracy_ci95[0] * 100).toFixed(1)}–${(data.balanced_accuracy_ci95[1] * 100).toFixed(1)}%]`
              : `Raw Acc: ${(data.accuracy * 100).toFixed(2)}%`}
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-indigo-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">Matthews Corr (MCC)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-indigo-300">
            {data.mcc != null ? data.mcc.toFixed(4) : '—'}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Imbalance-robust [-1, +1]
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-emerald-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">Cascade Attack Recall</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-emerald-400">
            {(data.cascade_summary.attack_recall * 100).toFixed(2)}%
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Raw Acc: {(data.accuracy * 100).toFixed(2)}%
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-amber-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">False Alarms / Hr (5s)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-amber-300">
            {data.cascade_summary.false_alarms_per_hour_5s_window}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            Benign FPR: {(data.cascade_summary.benign_fpr * 100).toFixed(3)}%
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] border-l-2 border-l-violet-500 bg-[#13161f] p-3.5">
          <div className="text-xs text-slate-400">IF Threshold (Benign Val)</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-violet-300">
            {data.if_calibration.threshold.toFixed(4)}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">
            {data.if_calibration.percentile.toFixed(1)}th pct ·{' '}
            {data.split_metadata.benign_val_rows.toLocaleString()} val
          </div>
        </div>
      </div>

      {/* Methodology Strip */}
      <div className="rounded-lg border border-[#232838] bg-[#13161f] px-4 py-2.5 text-xs text-slate-300 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-4 w-4 text-blue-400 shrink-0" />
          <span>
            <strong className="text-white">Chronological Split (Zero Leakage):</strong> Train (
            {data.split_metadata.train_rows.toLocaleString()}) → Benign Val (
            {data.split_metadata.benign_val_rows.toLocaleString()}) → Test (
            {data.split_metadata.test_rows.toLocaleString()}). Imbalance handled via{' '}
            <code className="font-mono text-blue-300">class_weight=&quot;balanced&quot;</code> on Train only.
          </span>
        </div>
        <span className="inline-flex items-center gap-2 font-mono text-[11px] text-slate-400">
          <span className="rounded border border-blue-500/40 bg-blue-500/10 px-2 py-0.5 text-blue-300">
            CSE-CIC-IDS2018 SUBSET
          </span>
          {data.dataset_stats.rows_used.toLocaleString()} cleaned flows
        </span>
      </div>

      {/* Classification Report + Confusion Matrix */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <Layers className="h-4 w-4 text-blue-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Per-Class Classification Report
            </h3>
          </div>
          <div className="p-4">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#232838] text-slate-400 uppercase text-[10px]">
                  <tr>
                    <th className="py-2 pr-3">Class</th>
                    <th className="py-2 px-3 text-right">Precision</th>
                    <th className="py-2 px-3 text-right">Recall</th>
                    <th className="py-2 px-3 text-right">FNR</th>
                    <th className="py-2 px-3 text-right">F1-Score</th>
                    <th className="py-2 pl-3 text-right">Test Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1f2433]">
                  {data.classes.map((cls) => {
                    const m = data.per_class[cls];
                    const fnrVal = m.fnr != null ? m.fnr : 1 - m.recall;
                    return (
                      <tr key={cls} className="hover:bg-[#1a1f2c]">
                        <td className="py-2.5 pr-3 font-semibold flex items-center gap-2 text-slate-100">
                          <span
                            className="h-2.5 w-2.5 rounded-full"
                            style={{ backgroundColor: CLASS_COLORS[cls] ?? '#94a3b8' }}
                          />
                          {cls}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-200">
                          {(m.precision * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-200">
                          {(m.recall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-amber-300">
                          {(fnrVal * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono font-semibold text-blue-300">
                          {(m.f1 * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 pl-3 text-right font-mono text-slate-400">
                          {m.support.toLocaleString()}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 rounded border border-[#232838] bg-[#181c27] p-3 text-xs">
              <div>
                <div className="text-[11px] text-slate-400">Stage 2 Flags on Benign Test</div>
                <div className="font-mono text-sm font-semibold text-amber-300 mt-0.5">
                  {data.cascade_summary.unknown_flagged_on_benign} windows
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Stage 2 Catch on RF-Missed Attacks</div>
                <div className="font-mono text-sm font-semibold text-violet-300 mt-0.5">
                  {data.cascade_summary.unknown_flagged_on_known_attack} windows
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Confusion Matrix */}
        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Confusion Matrix (Actual vs Predicted)
            </h3>
            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="p-4 overflow-x-auto">
            <table className="w-full text-center text-xs border-collapse">
              <thead>
                <tr>
                  <th className="p-2 text-left text-[11px] text-slate-400">Actual \ Pred</th>
                  {cmLabels.map((lbl) => (
                    <th key={lbl} className="p-2 font-semibold text-slate-200">
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cmMatrix.map((row, rIdx) => {
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <tr key={cmLabels[rIdx]}>
                      <td className="p-2 text-left font-semibold text-slate-200">{cmLabels[rIdx]}</td>
                      {row.map((val, cIdx) => {
                        const pct = (val / rowSum) * 100;
                        const isDiag = rIdx === cIdx;
                        const alpha = Math.max(0.1, Math.min(0.85, val / rowSum));
                        return (
                          <td
                            key={cIdx}
                            className="p-2 border border-[#232838]"
                            style={{
                              backgroundColor: isDiag
                                ? `rgba(34, 197, 94, ${alpha * 0.34})`
                                : val > 0
                                ? `rgba(239, 68, 68, ${Math.min(0.45, alpha * 1.1)})`
                                : '#181c27',
                            }}
                          >
                            <div className="font-mono font-semibold text-white">
                              {val.toLocaleString()}
                            </div>
                            <div className="text-[10px] font-mono text-slate-300">
                              {pct.toFixed(1)}%
                            </div>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* ROC / PR Curves + Feature Importances */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center justify-between border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                {curveTab === 'roc' ? 'One-vs-Rest ROC Curves' : 'Precision-Recall (PR) Curves'}
              </h3>
              <p className="text-[11px] text-slate-400">Evaluated on chronological test split</p>
            </div>
            <div className="flex rounded border border-[#2a3042] bg-[#13161f] p-0.5 text-xs">
              <button
                onClick={() => setCurveTab('roc')}
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  curveTab === 'roc' ? 'bg-blue-500/20 text-blue-300 font-semibold' : 'text-slate-400'
                }`}
              >
                ROC (AUC)
              </button>
              <button
                onClick={() => setCurveTab('pr')}
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  curveTab === 'pr' ? 'bg-blue-500/20 text-blue-300 font-semibold' : 'text-slate-400'
                }`}
              >
                PR (AP)
              </button>
            </div>
          </div>

          <div className="p-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart margin={{ top: 10, right: 16, left: -10, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis
                  type="number"
                  dataKey="x"
                  domain={[0, 1]}
                  stroke="#64748b"
                  fontSize={11}
                  label={{
                    value: curveTab === 'roc' ? 'False Positive Rate' : 'Recall',
                    position: 'insideBottom',
                    offset: -4,
                    fill: '#94a3b8',
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1.02]}
                  stroke="#64748b"
                  fontSize={11}
                  label={{
                    value: curveTab === 'roc' ? 'True Positive Rate' : 'Precision',
                    angle: -90,
                    position: 'insideLeft',
                    fill: '#94a3b8',
                    fontSize: 11,
                  }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                {curveClasses.map((cls) => {
                  const cObj = activeCurves[cls] as {
                    auc?: number;
                    ap?: number;
                    points: { x: number; y: number }[];
                  };
                  const metricVal = curveTab === 'roc' ? cObj.auc : cObj.ap;
                  return (
                    <Line
                      key={cls}
                      data={cObj.points}
                      dataKey="y"
                      name={`${cls} (${curveTab === 'roc' ? 'AUC' : 'AP'}=${metricVal?.toFixed(4)})`}
                      stroke={CLASS_COLORS[cls] ?? '#94a3b8'}
                      strokeWidth={2}
                      dot={false}
                      isAnimationActive={false}
                    />
                  );
                })}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="flex items-center gap-2 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <BarChart3 className="h-4 w-4 text-blue-400" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Top 12 Behavioural Feature Importances (RF)
            </h3>
          </div>
          <div className="p-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={topFeatures}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 28, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" horizontal={false} />
                <XAxis type="number" stroke="#64748b" fontSize={11} />
                <YAxis
                  type="category"
                  dataKey="feature"
                  stroke="#cbd5e1"
                  fontSize={11}
                  width={132}
                  interval={0}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Bar dataKey="importance" radius={[0, 3, 3, 0]}>
                  {topFeatures.map((_, idx) => (
                    <Cell key={idx} fill={idx < 3 ? '#3b82f6' : '#60a5fa'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
      {/* Baselines, Threshold Sensitivity Sweep & Feature Drift (PSI) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Supervised Baseline Comparison
            </h3>
            <p className="text-[11px] text-slate-400">Chronological test split (same 18 features)</p>
          </div>
          <div className="p-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#232838] text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="py-1.5 pr-2">Model</th>
                  <th className="py-1.5 px-2 text-right">Macro-F1</th>
                  <th className="py-1.5 px-2 text-right">Bal Acc</th>
                  <th className="py-1.5 pl-2 text-right">MCC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f2433]">
                {(data.supervised_baselines ?? []).map((b) => (
                  <tr key={b.model}>
                    <td className="py-2 pr-2 font-medium text-slate-200">{b.model}</td>
                    <td className="py-2 px-2 text-right font-mono text-blue-300">
                      {(b.macro_f1 * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 px-2 text-right font-mono text-slate-300">
                      {(b.balanced_accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="py-2 pl-2 text-right font-mono text-indigo-300">{b.mcc.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              IF Threshold Sensitivity Sweep
            </h3>
            <p className="text-[11px] text-slate-400">Target FPR vs False Alarms/Hr trade-off</p>
          </div>
          <div className="p-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#232838] text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="py-1.5 pr-2">Target FPR</th>
                  <th className="py-1.5 px-2 text-right">τ</th>
                  <th className="py-1.5 px-2 text-right">Recall</th>
                  <th className="py-1.5 pl-2 text-right">FA/hr</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1f2433]">
                {(data.threshold_sensitivity ?? []).map((row) => (
                  <tr key={row.target_fpr}>
                    <td className="py-1.5 pr-2 font-mono text-slate-200">{(row.target_fpr * 100).toFixed(1)}%</td>
                    <td className="py-1.5 px-2 text-right font-mono text-slate-400">{row.threshold.toFixed(3)}</td>
                    <td className="py-1.5 px-2 text-right font-mono text-emerald-300">
                      {(row.attack_recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-1.5 pl-2 text-right font-mono text-amber-300">{row.false_alarms_per_hour}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5 flex items-center justify-between gap-2">
            <div>
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                Temporal Feature Drift (PSI)
              </h3>
              <p className="text-[11px] text-slate-400">Train → Chronological Test shift</p>
            </div>
            {drift?.chronological_test_psi && (
              <span className="rounded border border-amber-500/40 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                max PSI {drift.chronological_test_psi.max_psi}
              </span>
            )}
          </div>
          <div className="p-4 space-y-2 max-h-56 overflow-y-auto">
            {(drift?.chronological_test_psi?.per_feature ?? []).slice(0, 7).map((f) => (
              <div key={f.feature} className="flex items-center justify-between gap-2 text-xs">
                <span className="font-mono text-slate-200 truncate">{f.feature}</span>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="font-mono text-slate-400">{f.psi.toFixed(3)}</span>
                  <span
                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] uppercase ${
                      f.status === 'ood'
                        ? 'border-red-500/40 bg-red-500/15 text-red-300'
                        : f.status === 'moderate_drift'
                        ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                        : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    }`}
                  >
                    {f.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
