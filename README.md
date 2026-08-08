# airbnb-price-prediction-model-
# 🏛️ Delhi Airbnb Analytics Dashboard
### From Reviews to Revenue: Predicting Airbnb Prices Using ML and Sentiment Insights

---

## 🔗 Live App

👉 **[Click here to open the app](https://imperialxpricepredictor.streamlit.app)**

> No installation needed. Just open the link in any browser on any device.

---

## 📌 About This Project

This project builds an end-to-end machine learning pipeline for the Delhi short-term rental market. It combines **price prediction** using structured listing features with **NLP-based sentiment analysis** on guest reviews — and investigates whether guest sentiment statistically improves prediction accuracy.

**Research Question:**  
*Does adding sentiment scores from guest reviews improve Airbnb price prediction accuracy over structured features alone?*

---

## 🚀 Features

| Tab | What it does |
|---|---|
| 📊 **Price Predictor** | Select a hotel, neighbourhood, room type, and check-in date → get predicted nightly price with seasonal adjustment |
| 💬 **Sentiment Analyser** | Paste any guest review → get positive/neutral/negative breakdown, compound score, and keyword highlighting |
| 📈 **EDA & Correlations** | Visualise price distributions, correlation heatmaps, Pearson & Spearman correlation between price and sentiment |

---

## 🧠 ML Models Used

| Model | Purpose |
|---|---|
| **XGBoost Regressor** | Best performing — handles non-linearity and feature interactions |
| **Random Forest Regressor** | Ensemble baseline with feature importance |
| **Linear Regression** | Interpretable baseline model |

All three models are trained **with and without** sentiment + amenity features so R² improvement can be compared directly inside the app.

---

## 🗂️ Project Structure

```
delhi-airbnb-dashboard/
├── app.py               ← Main Streamlit application
├── requirements.txt     ← Python dependencies
└── README.md            ← This file
```

---

## ⚙️ How to Run Locally

### Prerequisites
- Python 3.9 or above
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`

---

## 📦 Dependencies

```
streamlit
pandas
numpy
xgboost
scikit-learn
vaderSentiment
matplotlib
seaborn
nltk
scipy
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## 🏙️ Dataset

This prototype uses **synthetically generated data** calibrated to the real Delhi Airbnb market, covering:

- **8 real Delhi neighbourhoods** — Connaught Place, Hauz Khas, South Extension, Vasant Kunj, Saket, Lajpat Nagar, Karol Bagh, Dwarka
- **32 real-style hotel/property names** mapped to neighbourhoods
- **4 room types** — Entire home/apt, Private room, Shared room, Hotel room
- **Peak season pricing** — October to February (Delhi winter tourist season)
- **Sentiment scores** derived using VADER NLP on simulated guest reviews

> Synthetic data was generated because Inside Airbnb does not cover Indian cities. The data is calibrated to reflect realistic Delhi pricing ranges (₹500–₹25,000/night).

---

## 📊 Key Findings

- Adding **sentiment score** as a feature improves R² across all three models
- **XGBoost** achieves the highest R² both with and without sentiment features
- Positive Pearson and Spearman correlations confirm listings with better reviews command higher prices
- **Location (neighbourhood)** and **room type** are the strongest price predictors

---

## 🛠️ Tech Stack

`Python` · `Streamlit` · `XGBoost` · `Scikit-learn` · `VADER Sentiment` · `NLTK` · `Matplotlib` · `Seaborn` · `SciPy`

---


- Extend to real multi-city datasets (Bangkok, NYC, London via Inside Airbnb)
- Use BERT/RoBERTa for deeper sentiment classification
- Deploy with real-time Airbnb scraping pipeline
- Add LSTM-based deep learning price prediction

---

## 📬 Contact

**Shubh Verma**  
