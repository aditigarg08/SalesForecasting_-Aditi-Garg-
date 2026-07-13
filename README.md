# 📈 Sales Forecasting & Demand Analysis

An end-to-end retail sales forecasting project that analyzes historical sales data, predicts future sales using multiple forecasting models, detects anomalies, segments product demand, and provides an interactive Streamlit dashboard for business insights.

---

## 🚀 Features

- Data loading, cleaning, and preprocessing
- Exploratory Data Analysis (EDA)
- Time series decomposition and stationarity testing
- Sales forecasting using:
  - SARIMA
  - Prophet
  - XGBoost (Best Performing Model)
- Model evaluation using MAE, RMSE, and MAPE
- Product category and region-level forecasting
- Weekly sales anomaly detection using:
  - Isolation Forest
  - Z-Score Method
- Product demand segmentation using K-Means Clustering
- Interactive Streamlit dashboard
- Executive business report with actionable recommendations

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Statsmodels
- Prophet
- XGBoost
- Scikit-learn
- Streamlit

---

## 📂 Project Structure

```
Sales_Forecasting_Project/
│
├── Sales_Forecasting_Project.ipynb
├── app.py
├── clean_superstore.csv
├── requirements.txt
├── summary.pdf
└── README.md
```

---

## 📊 Dashboard Features

### Sales Overview
- Total sales by year
- Monthly sales trend
- Region and category filters

### Forecast Explorer
- Forecast by category or region
- 1–3 month sales prediction
- Model performance metrics (MAE & RMSE)

### Anomaly Report
- Weekly anomaly detection
- Interactive anomaly visualization
- Anomaly summary table

### Product Demand Segmentation
- K-Means clustering
- PCA visualization
- Demand cluster summary

---

## 📈 Model Performance

| Model | MAE | RMSE | MAPE |
|------|------:|------:|------:|
| SARIMA | 18031.40 | 19009.18 | 18.97% |
| Prophet | 20250.79 | 22318.41 | 21.86% |
| **XGBoost** | **14763.81** | **18337.41** | **14.48%** |

**Best Model:** XGBoost

---

## 📌 Business Insights

- Technology generated the highest sales revenue.
- Sales show strong seasonal patterns during year-end months.
- XGBoost delivered the most accurate forecasts.
- Anomaly detection identified unusual sales spikes and drops.
- Product demand segmentation supports optimized inventory planning.

---

## ▶️ How to Run

### Clone the repository

```bash
git clone https://github.com/yourusername/Sales_Forecasting_Project.git
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit application

```bash
streamlit run app.py
```

---

## 📄 Dataset

- Superstore Sales Dataset
- Video Game Sales Dataset (used for supplementary analysis)

---

## 👩‍💻 Author

**Aditi Garg**

B.Tech Computer Engineering  
J.C. Bose University of Science and Technology, YMCA

