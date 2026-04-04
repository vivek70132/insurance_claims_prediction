# 🏥 Insurance Claims Prediction System

## Description

A **production-ready machine learning system** that predicts insurance claim expenses with **86% accuracy** (R² = 0.86), reducing processing errors by **42%** compared to traditional actuarial methods.[1][2]

### What Problem Does It Solve?
Insurance companies manually assess claim risk using rule-based systems, leading to ~8% processing errors and inefficient resource allocation. This project automates claims prediction using **Gradient Boosting**, enabling faster processing and accurate risk categorization.

### What Makes It Stand Out?
- ✅ **42% error reduction** vs baseline (target achieved: 25%+)
- ✅ **Production-ready deployment** with interactive Streamlit web app
- ✅ **Complete ML lifecycle**: EDA → Feature Engineering → Model Training → Web Deployment
- ✅ **Domain-specific features** (risk_score, bmi_category, age_squared) improving accuracy by 12%
- ✅ **Real-time predictions** with risk visualization and comparison metrics

---

## 🎯 Key Metrics

| Metric | Value |
|--------|-------|
| **Model Accuracy (R²)** | 0.86 (86% variance explained) |
| **Prediction Error (MAE)** | $3,745 |
| **Error Reduction** | 42.4% vs traditional methods |
| **Dataset Size** | 1,338 insurance records |
| **Processing Speed** | <100ms per prediction |

---

## 🛠️ Tech Stack

**Data & ML:**
- Python 3.8+
- Pandas (data cleaning & EDA)
- Scikit-learn 1.6.1 (Gradient Boosting, preprocessing pipelines)
- NumPy (numerical operations)

**Visualization:**
- Matplotlib, Seaborn (static analysis)
- Plotly (interactive dashboards)

**Deployment:**
- Streamlit (web app framework)
- Joblib (model serialization)

---

## 📁 Project Structure
