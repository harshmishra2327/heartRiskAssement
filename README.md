# CardioSense — Heart Disease Prediction App

## Project Structure

```
heart_disease_app/
│
├── app.py              ← Flask backend (routes + report generator)
├── train_model.py      ← Model training script
├── requirements.txt    ← Python dependencies
│
├── model/              ← Auto-created after first run
│   ├── heart_model.pkl ← Trained RandomForest classifier
│   └── scaler.pkl      ← StandardScaler (fitted on training data)
│
└── templates/
    └── index.html      ← Full frontend UI
```

## Why .pkl Files?

| Reason | Explanation |
|--------|-------------|
| **Speed** | Loading a pre-trained model from disk takes milliseconds. Retraining on every request would take seconds. |
| **Consistency** | The `scaler.pkl` ensures test inputs are normalized using the exact same mean/std as training data. Fitting a new scaler on user inputs would produce wrong predictions. |
| **Portability** | pkl files can be versioned, shared, and deployed just like any other file. |
| **Separation of concerns** | Training (offline) and inference (online/real-time) are decoupled. |

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (auto-runs on first app start too)
python train_model.py

# 3. Start the Flask app
python app.py

# 4. Open browser at http://localhost:5000
```

## How It Works

1. User fills in 13 clinical parameters (age, cholesterol, BP, etc.)
2. Flask receives the form data via POST /predict
3. Values are scaled using the saved `scaler.pkl`
4. The scaled values are passed to `heart_model.pkl` (RandomForest)
5. Model returns a disease probability (0–100%)
6. The `generate_report()` function builds a personalised:
   - Risk level (Low / Moderate / High)
   - Diet plan (foods to eat + avoid)
   - Lifestyle recommendations
   - Personal risk flags based on their specific values

## Dataset

Uses the [UCI Cleveland Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+disease)
(303 patients, 13 features, binary target: disease / no disease).

If the dataset URL is unavailable, a synthetic dataset of 1000 samples is generated automatically.

## Disclaimer

This app is for educational/demo purposes only. It does NOT provide medical diagnosis.
