# Customer Revenue Prediction System

This repository contains a data science project focused on predicting the total revenue per customer for the Google Merchandise Store. This was inspired by the **Google Analytics Customer Revenue Prediction** Kaggle competition.

To handle the "zero-inflation" problem (where the majority of customers do not make a purchase), I implemented a **Two-Stage Modeling Approach** that combines Classification and Regression.

---

## 🚀 Project Overview
The objective is to predict the natural log of the revenue per user. Since most website visits result in $0 revenue, a single regression model often struggles. This project solves that by first predicting *if* a user will buy, and then *how much* they will spend.

### Key Highlights:
* **Large Dataset:** Processed and engineered features for **500,000+ records**.
* **Two-Phase Pipeline:**
    1. **Classification:** Predicts the probability of a transaction ($y > 0$).
    2. **Regression:** Predicts the transaction value for predicted buyers.
* **Streamlit Deployment:** A web-based dashboard where users can input data and get a revenue prediction in **USD ($)**.

---

## 🛠️ Tech Stack
* **Language:** Python
* **Data Processing:** Pandas, NumPy (handling complex JSON-flattening)
* **Machine Learning:** Scikit-learn, LightGBM, XGBoost
* **Deployment:** Streamlit
* **Environment:** Kaggle / Jupyter Notebooks

---

## 📊 Modeling & Evaluation
I experimented with several algorithms for both the classification and regression stages:

| Phase | Models Tested | Best Model |
| :--- | :--- | :--- |
| **Stage 1: Classification** | Logistic Regression, Decision Tree, XGBClassifier, LightGBM | **LightGBM** |
| **Stage 2: Regression** | Linear Regression, Decision Tree, XGBRegressor, LightGBM | **LightGBM** |

### Optimization:
* **Cross-Validation:** Used K-Fold cross-validation to ensure model stability across the large 500k dataset.
* **Hyperparameter Tuning:** Fine-tuned learning rates, tree depth, and leave-size for LightGBM, which consistently outperformed other models in both phases.

---

## 💻 Streamlit Web App
The final model is deployed via **Streamlit**, providing an intuitive interface for:
1. Inputting customer session data (e.g., Device, Channel Grouping, Hits, Pageviews).
2. Processing the data through the two-stage pipeline.
3. Outputting the **Predicted Revenue in Dollars ($)**.

---

## 📂 Project Structure
```text
├── data/               # Dataset samples (if applicable)
├── notebooks/          # Data Cleaning, EDA, and Model Tuning
├── models/             # Saved pickle/joblib files for the best models
├── app.py              # Streamlit application code
├── requirements.txt    # Required libraries
└── README.md
```

---

## ⚙️ Installation & Usage
1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/ga-revenue-prediction.git
   ```
2. **Install requirements:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the App:**
   ```bash
   streamlit run app.py
   ```

---

## 📈 Results
By using the two-stage approach, the model was able to significantly reduce the error caused by the high volume of non-purchasing sessions, with **LightGBM** providing the most robust performance after extensive hyperparameter tuning.