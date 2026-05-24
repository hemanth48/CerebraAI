# training/train_prediction.py
# ─────────────────────────────────────────────────────────────────────────────
# PURPOSE: Train two models using the extracted features:
#   Model 1 — Regression:    Predict hours since stroke onset
#   Model 2 — Classification: Predict tPA treatment eligibility (yes/no)
#
# WHY RANDOM FOREST?
#   - Works well with small medical datasets (we don't have millions of scans)
#   - Handles noisy features well
#   - Gives feature importance (tells us WHICH features matter most)
#   - Fast to train — no GPU needed
#   - Interpretable — doctors can understand why it made a decision
#
# NOTE ON SYNTHETIC DATA:
#   We don't have real labeled data yet (that comes with ISLES download).
#   So we generate synthetic training data that mimics real clinical patterns:
#   - Acute strokes:    high DWI, low FLAIR, large mismatch, < 4.5 hrs
#   - Subacute strokes: high DWI, high FLAIR, small mismatch, > 4.5 hrs
# ─────────────────────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import pickle
import os
from pathlib import Path


# ─── Feature column names (must match extract_features.py exactly) ────────────
FEATURE_COLS = [
    'lesion_volume_ml',
    'mean_dwi_intensity',
    'mean_adc_value',
    'mean_flair_signal',
    'dwi_flair_mismatch',
    'dwi_adc_ratio',
    'lesion_center_x',
    'lesion_center_y',
    'lesion_center_z',
    'hemisphere_ratio',
]


# ─── Generate synthetic training data ────────────────────────────────────────
# Mimics real clinical MRI patterns for acute vs subacute stroke
def generate_synthetic_data(n_samples: int = 500) -> pd.DataFrame:
    """
    Create a synthetic dataset that mirrors real stroke MRI patterns.
    This lets us build and test the prediction pipeline before
    downloading the full ISLES dataset.

    Clinical rules encoded here:
      Acute   (< 4.5 hrs): DWI high, FLAIR low, mismatch high, ADC low
      Subacute(> 4.5 hrs): DWI high, FLAIR high, mismatch low,  ADC low
    """
    np.random.seed(42)
    rows = []

    for _ in range(n_samples):
        # Randomly assign acute vs subacute
        is_acute = np.random.random() < 0.5

        if is_acute:
            # Acute stroke pattern (0 - 4.5 hours)
            onset_hrs      = np.random.uniform(0.5, 4.5)
            mean_dwi       = np.random.uniform(0.65, 0.95)   # HIGH
            mean_flair     = np.random.uniform(0.20, 0.45)   # LOW (key!)
            mean_adc       = np.random.uniform(0.15, 0.40)   # LOW
            lesion_vol     = np.random.uniform(0.5,  25.0)
            tpa_eligible   = 1
        else:
            # Subacute stroke pattern (4.5 - 48 hours)
            onset_hrs      = np.random.uniform(4.5, 48.0)
            mean_dwi       = np.random.uniform(0.60, 0.90)   # HIGH
            mean_flair     = np.random.uniform(0.55, 0.85)   # HIGH (key!)
            mean_adc       = np.random.uniform(0.20, 0.50)   # LOW-MEDIUM
            lesion_vol     = np.random.uniform(1.0,  80.0)
            tpa_eligible   = 0

        # Add small random noise to simulate real-world variability
        noise = lambda: np.random.normal(0, 0.02)

        rows.append({
            'lesion_volume_ml':   round(lesion_vol, 4),
            'mean_dwi_intensity': round(mean_dwi   + noise(), 4),
            'mean_adc_value':     round(mean_adc   + noise(), 4),
            'mean_flair_signal':  round(mean_flair + noise(), 4),
            'dwi_flair_mismatch': round((mean_dwi - mean_flair) + noise(), 4),
            'dwi_adc_ratio':      round(mean_dwi / (mean_adc + 1e-6), 4),
            'lesion_center_x':    round(np.random.uniform(0.3, 0.7), 4),
            'lesion_center_y':    round(np.random.uniform(0.3, 0.7), 4),
            'lesion_center_z':    round(np.random.uniform(0.3, 0.7), 4),
            'hemisphere_ratio':   round(np.random.uniform(0.5, 2.0), 4),
            'time_since_onset_hrs': round(onset_hrs, 2),
            'tpa_eligible':         tpa_eligible,
        })

    return pd.DataFrame(rows)


# ─── Train time prediction model ─────────────────────────────────────────────
def train_time_model(df: pd.DataFrame, save_dir: str):
    """
    Random Forest Regressor: predicts hours since stroke onset.
    """
    print("\n── Training Time Prediction Model ──────────────────")

    X = df[FEATURE_COLS].values
    y = df['time_since_onset_hrs'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features (helps Random Forest with very different ranges)
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = RandomForestRegressor(
        n_estimators  = 200,
        max_depth     = 10,
        min_samples_leaf = 3,
        random_state  = 42,
        n_jobs        = -1,   # Use all CPU cores
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mae    = mean_absolute_error(y_test, y_pred)
    print(f"  Mean Absolute Error: {mae:.2f} hours")
    print(f"  (Model is off by ~{mae:.1f} hours on average)")

    # Feature importance — which features matter most?
    importances = sorted(
        zip(FEATURE_COLS, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )
    print("\n  Top 5 most important features:")
    for feat, imp in importances[:5]:
        bar = '█' * int(imp * 50)
        print(f"    {feat:<25} {bar} {imp:.3f}")

    # Save model + scaler
    with open(f'{save_dir}/time_model.pkl',  'wb') as f:
        pickle.dump(model, f)
    with open(f'{save_dir}/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"\n  Saved: {save_dir}/time_model.pkl")

    return model, scaler


# ─── Train treatment eligibility model ───────────────────────────────────────
def train_eligibility_model(df: pd.DataFrame, save_dir: str):
    """
    Random Forest Classifier: predicts tPA eligibility (0 or 1).
    """
    print("\n── Training Treatment Eligibility Model ────────────")

    X = df[FEATURE_COLS].values
    y = df['tpa_eligible'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators = 200,
        max_depth    = 8,
        random_state = 42,
        n_jobs       = -1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"  Accuracy: {acc*100:.1f}%")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Not Eligible', 'tPA Eligible']))

    # Save model
    with open(f'{save_dir}/eligibility_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"  Saved: {save_dir}/eligibility_model.pkl")

    return model


# ─── Test a prediction ────────────────────────────────────────────────────────
def test_prediction(time_model, elig_model, scaler):
    """
    Simulate what happens when a real patient scan comes in.
    """
    print("\n── Simulating a Patient Prediction ────────────────")

    # Simulate an ACUTE stroke patient
    # (high DWI, low FLAIR = large mismatch = recent stroke)
    sample_features = np.array([[
        8.5,    # lesion_volume_ml
        0.82,   # mean_dwi_intensity    ← HIGH (acute)
        0.28,   # mean_adc_value        ← LOW  (acute)
        0.31,   # mean_flair_signal     ← LOW  (acute = FLAIR not yet bright)
        0.51,   # dwi_flair_mismatch    ← LARGE (key indicator!)
        2.93,   # dwi_adc_ratio
        0.52,   # lesion_center_x
        0.48,   # lesion_center_y
        0.50,   # lesion_center_z
        1.10,   # hemisphere_ratio
    ]])

    sample_scaled  = scaler.transform(sample_features)
    onset_hrs      = time_model.predict(sample_scaled)[0]
    elig_proba     = elig_model.predict_proba(sample_scaled)[0][1]
    tpa_eligible   = elig_proba > 0.5

    print(f"\n  ┌─────────────────────────────────────────┐")
    print(f"  │         STROKE ANALYSIS RESULT          │")
    print(f"  ├─────────────────────────────────────────┤")
    print(f"  │  Stroke Detected   : YES                │")
    print(f"  │  Lesion Volume     : 8.5 mL             │")
    print(f"  │  Onset Estimate    : {onset_hrs:.1f} hours ago      │")
    print(f"  │  tPA Eligible      : {'YES ✓' if tpa_eligible else 'NO ✗'}                │")
    print(f"  │  Confidence        : {elig_proba*100:.1f}%               │")
    print(f"  └─────────────────────────────────────────┘")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    save_dir = 'models/prediction'
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    print("Generating synthetic training data...")
    df = generate_synthetic_data(n_samples=500)
    print(f"  Generated {len(df)} synthetic patient records")
    print(f"  Acute cases:    {df['tpa_eligible'].sum()}")
    print(f"  Subacute cases: {(df['tpa_eligible']==0).sum()}")

    # Save dataset for reference
    df.to_csv('dataset/splits/synthetic_features.csv', index=False)
    print("  Saved to dataset/splits/synthetic_features.csv")

    # Train both models
    time_model, scaler = train_time_model(df, save_dir)
    elig_model         = train_eligibility_model(df, save_dir)

    # Test with a simulated patient
    test_prediction(time_model, elig_model, scaler)

