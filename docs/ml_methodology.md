# Machine Learning Methodology & Anti-Leakage Controls

## Two-Stage Cascade Design

1. **Stage 1 — Supervised Closed-Set Classifier (`RandomForestClassifier`)**
   - `120` estimators, `max_depth=20`, `class_weight="balanced"`.
   - Classes: `Benign`, `DoS`, `DDoS`, `BruteForce`.
   - Any flow classified as non-Benign immediately emits `Known: <class>`.

2. **Stage 2 — Unsupervised Anomaly Scorer (`IsolationForest`)**
   - `150` estimators, `max_samples=4096`, `contamination="auto"`.
   - Input pipeline (`log1p(clip(x, 0))` + `RobustScaler`) and `IsolationForest` are fitted **exclusively on Benign Train** traffic.
   - Anomaly threshold $\tau$ is calibrated as the $(1 - \text{FPR}_{\text{target}}) \times 100$ percentile on a **held-out Benign Validation split** — never tuned on attacks.
   - Any Stage-1 `Benign` flow with score $> \tau$ triggers `Unknown anomaly`.

## Temporal Split & Anti-Leakage Guarantees

- `ml/loader.py` normalizes CIC-IDS2018 12-hour timestamps (`08:00–12:59` AM, `01:00–07:59` +12h PM).
- `chronological_split()` in `ml/cascade.py` sorts every `(SourceFile, Label)` campaign chronologically before slicing:
  - Benign: `60%` Train → `15%` Benign Validation → `25%` Test
  - Attacks: `75%` Train → `25%` Test
- Identifier fields (`Timestamp`, `Src IP`, `Dst IP`, `Src Port`, `Dst Port`, `Protocol`, `Flow ID`) are stripped before matrix creation (`X`). No SMOTE or oversampling is performed before splitting.

## Evaluation Metrics & Baselines (`ml/outputs/`)

- **Time-Split Metrics**: Macro-F1 (`89.50%`, 95% CI `[89.24%, 89.66%]`), Balanced Accuracy (`87.76%`, 95% CI `[87.45%, 87.95%]`), Matthews Correlation Coefficient (`MCC = 0.8155`), Per-Class Precision/Recall/F1/FNR, Confusion Matrix, OvR ROC & PR curves, Threshold Sensitivity across 6 FPR setpoints (`0.2%` to `5.0%`), and `HistGradientBoostingClassifier` supervised baseline comparison.
- **Unseen Attack Family Detection (LOAO)**: Evaluates held-out DoS, DDoS, and BruteForce campaigns across **6 detectors**: `RF Alone`, `Isolation Forest Alone`, `Cascade (RF + IF)`, `Threshold-Rule Baseline`, `One-Class SVM (RBF)`, and `Local Outlier Factor`.
- **Distribution Shift / Drift Monitoring**: `ml/drift.py` builds a quantile reference profile on Train (`drift_baseline.json`) and computes Population Stability Index (`PSI`), flagging `moderate_drift` ($\text{PSI} \ge 0.1$) and `ood` ($\text{PSI} \ge 0.25$) features.
