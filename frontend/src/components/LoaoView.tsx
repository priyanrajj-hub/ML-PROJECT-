import React, { useState } from 'react';
import { AlertCircle, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { LoaoResults } from '../types';

interface Props {
  data: LoaoResults | null;
}

export const LoaoView: React.FC<Props> = ({ data }) => {
  const [selectedAttack, setSelectedAttack] = useState<string>('ALL');

  if (!data) {
    return <div className="text-xs text-slate-400">Loading Leave-One-Attack-Out results...</div>;
  }

  const experiments =
    selectedAttack === 'ALL'
      ? data.experiments
      : data.experiments.filter((e) => e.held_out_attack === selectedAttack);

  const recallChartData = data.experiments.map((exp) => {
    const row: Record<string, string | number> = { attack: `${exp.held_out_attack} Held Out` };
    for (const d of exp.detectors) {
      row[d.detector] = Number((d.novel_attack_recall * 100).toFixed(2));
    }
    return row;
  });

  const faChartData = data.experiments.map((exp) => {
    const row: Record<string, string | number> = { attack: `${exp.held_out_attack} Held Out` };
    for (const d of exp.detectors) {
      row[d.detector] = d.false_alarms_per_hour;
    }
    return row;
  });

  return (
    <div className="space-y-4">
      <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
        <div className="border-b border-[#232838] bg-[#191d28] px-4 py-3 flex flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-violet-300">
              <span>Unseen Attack Family Evaluation · Leave-One-Attack-Out (LOAO)</span>
              <span className="rounded border border-blue-500/40 bg-blue-500/10 px-2 py-0.5 text-[10px] font-mono text-blue-300">
                CIC-IDS2018 SUBSET
              </span>
            </div>
            <h2 className="mt-0.5 text-base font-semibold text-white">
              Unseen Attack Family Recall vs False Alarms / Hour (5s Windows)
            </h2>
          </div>

          <div className="flex items-center gap-1 rounded border border-[#2a3042] bg-[#13161f] p-0.5 text-xs">
            {['ALL', ...data.experiments.map((e) => e.held_out_attack)].map((atk) => (
              <button
                key={atk}
                onClick={() => setSelectedAttack(atk)}
                className={`rounded px-2.5 py-1 text-[11px] font-medium transition ${
                  selectedAttack === atk
                    ? 'bg-violet-500/20 text-violet-200 font-semibold border border-violet-500/40'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {atk === 'ALL' ? 'All Held-Out' : `${atk} Held Out`}
              </button>
            ))}
          </div>
        </div>
        <p className="px-4 py-2.5 text-xs text-slate-400">
          Each attack family is excluded from Random Forest training. Stage 2 Isolation Forest is fitted strictly on
          Benign Train and calibrated to {(data.target_fpr * 100).toFixed(1)}% target FPR on held-out Benign
          Validation — never tuned on the held-out attack.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              Unseen Attack Family Recall (%) — Higher is Better
            </h3>
            <p className="text-[11px] text-slate-400">
              RF Alone vs IF vs Cascade vs Rule Baseline vs One-Class SVM vs Local Outlier Factor
            </p>
          </div>
          <div className="p-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={recallChartData} margin={{ top: 10, right: 12, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis dataKey="attack" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} domain={[0, 100]} unit="%" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#191d28',
                    borderColor: '#2e3548',
                    borderRadius: '6px',
                    fontSize: '12px',
                    color: '#f1f5f9',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="RF Alone" fill="#ef4444" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Isolation Forest Alone" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Cascade (RF + IF)" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Threshold-Rule Baseline" fill="#eab308" radius={[3, 3, 0, 0]} />
                <Bar dataKey="One-Class SVM (RBF)" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Local Outlier Factor" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
          <div className="border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
              False Alarms / Hour (5s Windows = 720 / hr) — Lower is Better
            </h3>
            <p className="text-[11px] text-slate-400">
              Measured on chronological Benign Test traffic
            </p>
          </div>
          <div className="p-4 h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={faChartData} margin={{ top: 10, right: 12, left: -10, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#222736" />
                <XAxis dataKey="attack" stroke="#64748b" fontSize={11} />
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
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="RF Alone" fill="#ef4444" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Isolation Forest Alone" fill="#3b82f6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Cascade (RF + IF)" fill="#8b5cf6" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Threshold-Rule Baseline" fill="#eab308" radius={[3, 3, 0, 0]} />
                <Bar dataKey="One-Class SVM (RBF)" fill="#06b6d4" radius={[3, 3, 0, 0]} />
                <Bar dataKey="Local Outlier Factor" fill="#10b981" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="space-y-4">
        {experiments.map((exp) => {
          const cas = exp.detectors.find((d) => d.detector === 'Cascade (RF + IF)');
          const rf = exp.detectors.find((d) => d.detector === 'RF Alone');
          return (
            <div key={exp.held_out_attack} className="rounded-lg border border-[#232838] bg-[#13161f] overflow-hidden">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#232838] bg-[#191d28] px-4 py-2.5">
                <div className="flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-violet-400" />
                  <div>
                    <h4 className="text-sm font-semibold text-white">
                      Held-Out Novel Attack: {exp.held_out_attack}
                    </h4>
                    <div className="text-[11px] text-slate-400">
                      {exp.held_out_test_samples.toLocaleString()} held-out attack flows ·{' '}
                      {exp.benign_test_samples.toLocaleString()} benign test flows · IF threshold τ ={' '}
                      <span className="font-mono text-slate-200">{exp.if_threshold}</span>
                    </div>
                  </div>
                </div>

                {cas && rf && (
                  <div className="rounded border border-violet-500/40 bg-violet-500/15 px-2.5 py-1 text-[11px] text-violet-200">
                    Stage 2 caught{' '}
                    <span className="font-mono font-bold text-white">
                      {cas.caught_as_unknown_anomaly?.toLocaleString() ?? 0}
                    </span>{' '}
                    as <strong>Unknown anomaly</strong> (RF Alone: {(rf.novel_attack_recall * 100).toFixed(1)}% →
                    Cascade: {(cas.novel_attack_recall * 100).toFixed(1)}%)
                  </div>
                )}
              </div>

              <div className="p-4 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="text-[10px] uppercase text-slate-400 border-b border-[#232838]">
                    <tr>
                      <th className="py-2 pr-3">Detector</th>
                      <th className="py-2 px-3 text-right">Novel Attack Recall</th>
                      <th className="py-2 px-3 text-right">Benign FPR</th>
                      <th className="py-2 pl-3 text-right">False Alarms / Hr (5s window)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1f2433]">
                    {exp.detectors.map((det) => (
                      <tr
                        key={det.detector}
                        className={det.detector === 'Cascade (RF + IF)' ? 'bg-violet-500/10 font-semibold' : ''}
                      >
                        <td className="py-2.5 pr-3 text-slate-100">{det.detector}</td>
                        <td className="py-2.5 px-3 text-right font-mono text-blue-300">
                          {(det.novel_attack_recall * 100).toFixed(2)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-300">
                          {(det.benign_fpr * 100).toFixed(3)}%
                        </td>
                        <td className="py-2.5 pl-3 text-right font-mono text-amber-300">
                          {det.false_alarms_per_hour} / hr
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })}
      </div>

      <div className="rounded-lg border border-[#232838] bg-[#13161f] p-3.5 text-xs text-slate-400 flex items-start gap-2">
        <AlertCircle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
        <div>
          <strong className="text-slate-200">Threshold-Rule Baseline (Benign Train 99.65th pct):</strong>{' '}
          {Object.entries(data.rule_baseline_thresholds)
            .map(([k, v]) => `${k} > ${v.toLocaleString(undefined, { maximumFractionDigits: 1 })}`)
            .join(' · ')}
        </div>
      </div>
    </div>
  );
};
