# Customer Churn Prediction & Analysis System

An interactive, open-source AI & Data Science web application built with **Python**, **Streamlit**, **pandas**, **Plotly**, and **scikit-learn**. It runs locally out of the box with a pre-seeded 1,200-row dataset and requires no paid APIs.

## Features
- **Exploratory Analytics:** Interactive Plotly charts covering churn rates by contract type, tenure distribution, payment methods, and monthly charges (₹).
- **Model Comparison & Evaluation:** Switch between **Random Forest** and **Logistic Regression** pipelines with live Accuracy, Precision, Recall, F1-Score, ROC-AUC, confusion matrix, and top-12 feature importances.
- **Real-Time Churn Risk Scoring:** Interactive form to predict churn probability for an individual customer along with a recommended retention action.

## Tech Stack
- **UI:** Streamlit
- **Data Analysis:** pandas, NumPy
- **Visualisation:** Plotly
- **Machine Learning:** scikit-learn (`ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `RandomForestClassifier`, `LogisticRegression`)
- **Dataset:** Local CSV (`data/customer_churn.csv`)

## Project Structure
```text
customer_churn_prediction/
├── app.py                   # Main Streamlit dashboard
├── model_pipeline.py        # Preprocessing, training, evaluation & prediction
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
└── data/
    └── customer_churn.csv   # 1,200 pre-seeded customer records
```

## Setup & Run Locally
1. **Extract** the `.zip` archive and enter the project folder:
   ```bash
   cd customer_churn_prediction
   ```
2. **Create and activate a virtual environment** (recommended):
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Launch the app:**
   ```bash
   streamlit run app.py
   ```
The app will open automatically in your browser at `http://localhost:8501`.
