# train_model.py - Run this locally first to generate model files from your CSV
import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("--- Starting Model Training with Your CSV Data ---")

# --- 1. Load Your Actual CSV Data ---
try:
    # Use your actual CSV file path
    csv_path = r"C:\Users\97798\Downloads\cumulative_2025.10.04_08.40.26.csv"
    df = pd.read_csv(csv_path, skiprows=53)
    print(f"✅ CSV loaded successfully! Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
except FileNotFoundError:
    print(f"❌ Error: CSV file not found at {csv_path}")
    exit()
except Exception as e:
    print(f"❌ Error loading CSV: {e}")
    exit()

# --- 2. Define Features and Target ---
input_columns = [
    'koi_period', 'koi_duration', 'koi_depth', 'koi_impact',
    'koi_model_snr', 'koi_prad', 'koi_teq', 'koi_steff',
    'koi_slogg', 'koi_srad', 'koi_kepmag', 'koi_fpflag_nt'
]
output_column = 'koi_disposition'

# Check if all required columns exist
missing_columns = [col for col in input_columns + [output_column] if col not in df.columns]
if missing_columns:
    print(f"❌ Missing columns: {missing_columns}")
    print(f"Available columns: {df.columns.tolist()}")
    exit()

# Keep only relevant columns and drop rows with missing target values
df = df[input_columns + [output_column]].dropna(subset=[output_column])
print(f"✅ Data after cleaning: {df.shape}")

# --- 3. Preprocessing ---
X = df[input_columns]
Y = df[output_column]

# Handle missing values in features
print("Handling missing values...")
for col in X.columns:
    if X[col].isnull().any():
        median_val = X[col].median()
        X[col].fillna(median_val, inplace=True)
        print(f"   Filled missing values in '{col}' with median: {median_val}")

# Check target distribution
print(f"\nTarget distribution:")
print(Y.value_counts())

# Encode the target labels
label_encoder = LabelEncoder()
Y_encoded = label_encoder.fit_transform(Y)
print(f"Label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

# Split the data
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y_encoded, test_size=0.25, random_state=42, stratify=Y_encoded
)
print(f"Training set: {X_train.shape}, Test set: {X_test.shape}")

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- 4. Train the XGBoost Model ---
print("\nTraining XGBoost Classifier...")
model = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=len(label_encoder.classes_),
    use_label_encoder=False,
    eval_metric='mlogloss',
    n_estimators=150,
    learning_rate=0.1,
    max_depth=5,
    random_state=42
)

model.fit(X_train_scaled, Y_train)

# --- 5. Evaluate the Model ---
print("\nEvaluating model performance...")
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(Y_test, y_pred)
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(Y_test, y_pred, target_names=label_encoder.classes_))

# --- 6. Save the Model, Scaler, and Label Encoder ---
output_dir = 'saved_model'
os.makedirs(output_dir, exist_ok=True)

joblib.dump(model, os.path.join(output_dir, 'exoplanet_xgb_model.joblib'))
joblib.dump(scaler, os.path.join(output_dir, 'scaler.joblib'))
joblib.dump(label_encoder, os.path.join(output_dir, 'label_encoder.joblib'))
joblib.dump(input_columns, os.path.join(output_dir, 'input_columns.joblib'))

print(f"\n✅ Model, scaler, label encoder, and column list saved successfully in '{output_dir}' folder.")
print("Files created:")
print("  - exoplanet_xgb_model.joblib")
print("  - scaler.joblib")
print("  - label_encoder.joblib")
print("  - input_columns.joblib")

print("\n--- Model Training Complete ---")

# Test prediction with sample data
print("\nTesting with sample prediction...")
sample_data = {
    'koi_period': 9.488,
    'koi_duration': 2.957,
    'koi_depth': 615.8,
    'koi_impact': 0.146,
    'koi_model_snr': 35.8,
    'koi_prad': 2.26,
    'koi_teq': 793,
    'koi_steff': 5455,
    'koi_slogg': 4.467,
    'koi_srad': 0.927,
    'koi_kepmag': 15.347,
    'koi_fpflag_nt': 0
}

sample_df = pd.DataFrame([sample_data])
sample_scaled = scaler.transform(sample_df)
prediction = model.predict(sample_scaled)[0]
probability = model.predict_proba(sample_scaled)[0]

print(f"Sample prediction: {label_encoder.inverse_transform([prediction])[0]}")
print(f"Probabilities: {dict(zip(label_encoder.classes_, probability))}")