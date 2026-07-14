"""
Heart Disease Prediction Model Trainer
Uses Kaggle Heart Disease Dataset (heart.csv)
Saves model and scaler as .pkl files
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import pickle
import os

FEATURE_INFO = {
    "age":      {"label": "Age",                     "unit": "years",  "min": 20,  "max": 80},
    "sex":      {"label": "Sex",                     "unit": "0=F/1=M","min": 0,   "max": 1},
    "cp":       {"label": "Chest Pain Type",         "unit": "0-3",    "min": 0,   "max": 3},
    "trestbps": {"label": "Resting Blood Pressure",  "unit": "mmHg",   "min": 80,  "max": 200},
    "chol":     {"label": "Serum Cholesterol",       "unit": "mg/dl",  "min": 100, "max": 600},
    "fbs":      {"label": "Fasting Blood Sugar >120","unit": "0/1",    "min": 0,   "max": 1},
    "restecg":  {"label": "Resting ECG Result",      "unit": "0-2",    "min": 0,   "max": 2},
    "thalach":  {"label": "Max Heart Rate Achieved", "unit": "bpm",    "min": 60,  "max": 220},
    "exang":    {"label": "Exercise Induced Angina", "unit": "0/1",    "min": 0,   "max": 1},
    "oldpeak":  {"label": "ST Depression",           "unit": "mm",     "min": 0.0, "max": 6.2},
    "slope":    {"label": "Slope of ST Segment",     "unit": "0-2",    "min": 0,   "max": 2},
    "ca":       {"label": "Major Vessels Colored",   "unit": "0-4",    "min": 0,   "max": 4},
    "thal":     {"label": "Thalassemia",             "unit": "1-3",    "min": 1,   "max": 3},
}

def load_or_create_data():
    csv_path = os.path.join(os.path.dirname(__file__), "heart.csv")
    df = pd.read_csv(csv_path)
    print("✅ Loaded Kaggle Heart Disease dataset")
    df["target"] = (df["target"] > 0).astype(int)
    df.dropna(inplace=True)
    return df

def train_and_save():
    df = load_or_create_data()
    features = list(FEATURE_INFO.keys())
    X = df[features]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train_sc, y_train)

    y_pred = model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    cv  = cross_val_score(model, scaler.transform(X), y, cv=5).mean()
    print(f"\n📊 Test Accuracy:  {acc:.2%}")
    print(f"📊 CV Accuracy:    {cv:.2%}")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    os.makedirs("model", exist_ok=True)
    with open("model/heart_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("model/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("\n✅ Saved model/heart_model.pkl")
    print("✅ Saved model/scaler.pkl")
    return acc

if __name__ == "__main__":
    train_and_save()