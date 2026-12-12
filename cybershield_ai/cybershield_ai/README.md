# 🛡️ CyberShield AI — Intelligent Cyber Threat Detection System

An AI-assisted **threat detection and analysis** platform. It analyses network *flow records*, classifies traffic
(Normal / DoS-DDoS / Port Scan / Brute Force / Botnet / Web Attack), detects unusual flows, assigns a 0–100 risk
score, and presents everything in a dark, interactive Streamlit dashboard with a downloadable report.

> **Honest scope.** CyberShield AI **detects and alerts**. It does **not** capture live packets and does **not**
> block, filter or isolate anything. The "Live Monitor" page is a clearly-labelled **simulation**. The built-in
> dataset is **synthetic**, so its accuracy figures demonstrate the method — they are *not* real-world performance.

## Features

| # | Feature | Where |
|---|---------|-------|
| 1 | Interactive dark dashboard, sidebar navigation, KPI cards, Plotly charts | `app.py`, `src/ui.py`, `src/charts.py` |
| 2 | CSV upload (CIC-IDS2017-style flow features, optional `Label`) | *Data Analysis* page |
| 3 | Preprocessing + feature selection (cleaning, log-scale, mutual-information top-k, scaling) | `src/preprocessing.py` |
| 4 | Normal vs suspicious / multi-class classification — **Random Forest** | `src/models.py` |
| 5 | Anomaly detection — **Isolation Forest** trained on normal traffic only | `src/models.py` |
| 6 | Threat severity scoring (Low / Medium / High / Critical) | `src/scoring.py` |
| 7 | Threat distribution, severity, risk histogram, classifier-vs-anomaly scatter | *Overview*, *Data Analysis* |
| 8 | Simulated live monitoring with Start / Stop / Reset | *Live Monitor* page, `src/simulator.py` |
| 9 | Suspicious-activity alerts with filters and CSV export | *Alerts* page |
| 10 | Recommendations (rule-based playbook driven by detections) | `src/recommendations.py` |
| 11 | Report download (HTML — print to PDF — and Markdown) | `src/report.py` |
| 12 | Accuracy, precision, recall, F1, confusion matrix, per-class metrics | *Model Performance* page |

## Quick start

```bash
# 1. Python 3.11+ is required
python --version

# 2. (recommended) create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. install dependencies
pip install -r requirements.txt

# 4. (optional) pre-generate the demo CSV and train the model (~10 s)
python generate_dataset.py
python train.py

# 5. launch the dashboard
streamlit run app.py
```

Then open <http://localhost:8501>. If you skip step 4 the app trains a model on synthetic data automatically on
first launch (about 15 seconds).

Run the tests: `python -m pytest -q`

## Project structure

```
cybershield_ai/
├── app.py                  # Streamlit dashboard (all pages)
├── train.py                # CLI: train + save model (synthetic or real CSVs)
├── generate_dataset.py     # CLI: write a synthetic labelled CSV
├── requirements.txt
├── .streamlit/config.toml  # dark theme
├── src/
│   ├── config.py           # classes, features, severity policy, colours, paths
│   ├── data_generator.py   # synthetic CIC-IDS2017-style flow generator
│   ├── preprocessing.py    # CSV loading, label mapping, FeaturePipeline (selection + scaling)
│   ├── models.py           # Random Forest + Isolation Forest, training, metrics
│   ├── scoring.py          # risk score, severity bands, overall threat level
│   ├── recommendations.py  # rule-based security playbook
│   ├── simulator.py        # simulated traffic stream (NOT real monitoring)
│   ├── report.py           # Markdown / HTML report builders
│   ├── charts.py           # Plotly figures
│   ├── ui.py               # CSS, KPI cards, banners
│   └── pipeline.py         # train_default(): shared by train.py and the app
├── tests/                  # pytest suite (core logic + headless app smoke test)
├── data/                   # demo_traffic.csv (generated)
└── models/                 # saved model + metrics.json (generated)
```

## How it works

1. **Preprocess** — strip/standardise CIC-IDS2017 column names, replace ∞/NaN with training medians, signed
   log-transform, rank the 20 candidate features by **mutual information** and keep the top 16, standardise.
   Fitted on the training split only.
2. **Random Forest** (150 trees, balanced class weights) predicts the traffic class and P(attack).
3. **Isolation Forest** (200 trees) is fitted on *normal* flows only; its score is rescaled to 0–1 and calibrated so
   ~1% of normal training flows are flagged. This can surface patterns the classifier has never seen.
4. **Risk score** = `100 × (0.55·P(attack)·w_class + 0.25·P(attack) + 0.20·anomaly)`; anomaly-only flows get a Medium
   floor. `w_class` is a severity-weight *policy* in `config.py` (e.g. DoS 1.0, Port Scan 0.6), not a learned value.
   Bands: Low < 30 ≤ Medium < 60 ≤ High < 80 ≤ Critical.
5. **Overall threat level** blends the mean of the top-5% flow risks with the share of suspicious flows.

## About the metrics (no hard-coded accuracy)

Every number on the *Model Performance* page is computed by scikit-learn from held-out data at training time and
stored in `models/metrics.json`. Three evaluations are available:

* **Hold-out test set** — 25% stratified split of the training data.
* **Stress test** — a separately generated set (different seed) in which 25% of attacks are made to look like
  normal traffic, so accuracy is visibly lower.
* **Active dataset** — if an uploaded CSV has a `Label` column, the model is evaluated on it directly.

Because the default data is synthetic, even the stress test says little about a real network. For a meaningful
evaluation, train on real captures (below).

## Using the real CIC-IDS2017 dataset

1. Download the *MachineLearningCVE* CSVs from the Canadian Institute for Cybersecurity (University of New Brunswick).
2. Train: `python train.py --dataset path/Friday-WorkingHours-Afternoon-DDos.csv path/Monday-WorkingHours.csv --max-rows 300000`
3. Restart the app, or upload one of the CSVs on the *Data Analysis* page. Labels such as `BENIGN`, `DDoS`,
   `PortScan`, `FTP-Patator`, `Bot`, `Web Attack – …` are mapped automatically; unknown labels are kept as their
   own classes. (Evaluating a model on the same files it was trained on is optimistic — split by day or file.)

## Demo script for an expo (≈5 minutes)

1. **Overview** — point out the *Synthetic data* banner, KPI cards and threat level.
2. **Live Monitor** — choose *DoS/DDoS flood*, raise the attack share, press **Start**; watch alerts and the
   threat gauge react, then **Stop**. Show the *Detection vs simulation truth* panel (precision/recall measured live).
3. **Data Analysis** — download the demo CSV, upload it, show the labels-based evaluation.
4. **Model Performance** — confusion matrix, per-class scores, Random Forest vs Isolation Forest vs hybrid.
5. **Recommendations & Report** — open an expander, download the HTML report.
6. Be upfront on **About & Limits**: synthetic data, simulation, detection-only.

## Limitations

* Flow-level features only — no payload inspection, no encrypted-traffic analysis.
* Synthetic training data → metrics are illustrative; real traffic differs (concept drift, class imbalance).
* No live capture. To use real traffic, export flows with a tool such as CICFlowMeter and upload the CSV.
* Detection ≠ prevention: any blocking must be done by an operator with your firewall/EDR tooling.
* Recommendations are a rule-based playbook, not an LLM, and do not know your environment.

## Ideas for extension

SHAP explanations per alert · LightGBM / autoencoder comparison · CICFlowMeter live-feed ingestion ·
SIEM / webhook export · a *human-approved* response workflow that calls a real firewall API.
