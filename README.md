
# 🔍 Hybrid Risk Scoring System

A **research-grade fraud risk analytics system** designed for **public procurement auditing**, combining **forensic statistics, anomaly detection, and supervised learning** to prioritize high-risk tenders.

---

## 🚀 Overview

This project implements a **Hybrid Risk Scoring System** that:
- Detects fraud-prone procurement tenders
- Uses temporal validation (2019–2021)
- Combines statistical signals + ML
- Produces risk scores for audit prioritization

---

## 🧠 System Architecture

```
Procurement Dataset
        │
        ▼
Feature Engineering
(Benford • Price Z-score • Market Capture • Latency)
        │
        ▼
Unsupervised Risk Signal
(Isolation Forest)
        │
        ▼
Supervised Model
(HistGradientBoosting)
        │
        ▼
Temporal Validation
(Out-of-Time Split)
        │
        ▼
Risk Scores + Decile Analysis
```

---

## ⚙️ Features Used

| Category | Description |
|--------|-------------|
| Forensic Signal | Benford’s Law deviation |
| Market Behavior | Buyer HHI concentration |
| Price Analysis | CPV-wise Z-score |
| Operational Risk | Award delay |
| Complexity | Bid counts, description size |
| Anomaly Signal | Isolation Forest score |

---

## 📊 Model Performance (2019–2021)

| Metric | Value |
|------|-------|
| ROC-AUC | **0.9104** |
| PR-AUC | **0.6759** |
| Top 20% Capture | **76.0%** |
| Lift (Top Decile) | **5.36×** |



## 📁 Project Structure

```
Hybrid_Risk_Scoring_System/
│
├── src/
│   └── fraud_risk_pipeline.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 🛠 Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- HistGradientBoosting
- Isolation Forest
- Matplotlib


## 🔮 Future Enhancements

- SHAP explainability
- Network-based fraud detection
- Real-time risk scoring
- Dashboard integration


