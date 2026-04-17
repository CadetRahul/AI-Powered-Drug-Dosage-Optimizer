import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error, r2_score)
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
 
# ─────────────────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────────────────
print("=" * 55)
print("   AI-Powered Drug Dosage Optimizer — Training")
print("=" * 55)
 
df = pd.read_csv('drug_dataset.csv')
print(f"\n✅ Loaded dataset: {df.shape[0]} samples, {df.shape[1]} columns")
 
# ─────────────────────────────────────────────────────────
# FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────
FEATURES = ['age', 'weight', 'gender', 'disease_code',
            'blood_pressure', 'glucose',
            'kidney_function', 'liver_function', 'allergy_flag']
 
X = df[FEATURES]
y_severity = df['severity_category']   # ML target
y_dosage   = df['recommended_dosage']  # DL target
 
# Encode severity labels: Low=0, Medium=1, High=2
le = LabelEncoder()
y_severity_enc = le.fit_transform(y_severity)
print(f"\nSeverity Classes: {list(le.classes_)}")
 
# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
 
# ─────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT
# ─────────────────────────────────────────────────────────
X_train, X_test, ys_train, ys_test, yd_train, yd_test = train_test_split(
    X_scaled, y_severity_enc, y_dosage,
    test_size=0.2, random_state=42, stratify=y_severity_enc
)
print(f"\nTrain samples: {X_train.shape[0]} | Test samples: {X_test.shape[0]}")
 
 
# ═════════════════════════════════════════════════════════
# MODEL 1 — RANDOM FOREST (Disease Severity Classifier)
# ═════════════════════════════════════════════════════════
print("\n" + "─" * 55)
print("  [1/2] Training Random Forest Classifier...")
print("─" * 55)
 
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, ys_train)
 
# Evaluate
ys_pred_train = rf_model.predict(X_train)
ys_pred_test  = rf_model.predict(X_test)
train_acc     = accuracy_score(ys_train, ys_pred_train)
test_acc      = accuracy_score(ys_test,  ys_pred_test)
 
print(f"\n  Train Accuracy : {train_acc * 100:.2f}%")
print(f"  Test  Accuracy : {test_acc  * 100:.2f}%")
print(f"\n  Classification Report (Test):")
print(classification_report(ys_test, ys_pred_test,
      target_names=le.classes_))
 
cm = confusion_matrix(ys_test, ys_pred_test)
print(f"  Confusion Matrix:\n{cm}")
 
# Feature importance
fi = pd.Series(rf_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
print(f"\n  Feature Importances:\n{fi.round(4)}")
 
 
# ═════════════════════════════════════════════════════════
# MODEL 2 — NEURAL NETWORK (Dosage Predictor)
# ═════════════════════════════════════════════════════════
print("\n" + "─" * 55)
print("  [2/2] Training Neural Network (Deep Learning)...")
print("─" * 55)
 
# Add severity score as extra feature for DL (it improves dosage prediction)
sev_score_train = np.array(df['severity_score'])
X_dl = np.column_stack([X_scaled, sev_score_train])
 
X_train_dl, X_test_dl, yd_train_s, yd_test_s = train_test_split(
    X_dl, y_dosage, test_size=0.2, random_state=42
)
 
# Scale dosage target
dosage_scaler = StandardScaler()
yd_train_s_arr = np.array(yd_train_s).reshape(-1, 1)
yd_test_s_arr  = np.array(yd_test_s).reshape(-1, 1)
yd_train_scaled = dosage_scaler.fit_transform(yd_train_s_arr).flatten()
yd_test_scaled  = dosage_scaler.transform(yd_test_s_arr).flatten()
 
# ─── Neural Network Architecture ───────────────────────
#  Input (10 features)
#    → Dense(128) + BatchNorm + ReLU + Dropout(0.3)
#    → Dense(64)  + BatchNorm + ReLU + Dropout(0.2)
#    → Dense(32)  + ReLU
#    → Dense(16)  + ReLU
#    → Dense(1)   Linear output (dosage)
# ───────────────────────────────────────────────────────
dl_model = Sequential([
    Dense(128, input_shape=(X_train_dl.shape[1],), activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
 
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.2),
 
    Dense(32, activation='relu'),
    Dense(16, activation='relu'),
    Dense(1)                          # Linear output for regression
], name='DosagePredictor')
 
dl_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)
 
dl_model.summary()
 
early_stop = EarlyStopping(
    monitor='val_loss', patience=15,
    restore_best_weights=True, verbose=1
)
 
history = dl_model.fit(
    X_train_dl, yd_train_scaled,
    validation_data=(X_test_dl, yd_test_scaled),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)
 
# Evaluate
yd_pred_scaled = dl_model.predict(X_test_dl).flatten()
yd_pred        = dosage_scaler.inverse_transform(
                     yd_pred_scaled.reshape(-1, 1)).flatten()
yd_actual      = np.array(yd_test_s)
 
mae  = mean_absolute_error(yd_actual, yd_pred)
r2   = r2_score(yd_actual, yd_pred)
 
print(f"\n  Mean Absolute Error (MAE) : {mae:.2f} mg")
print(f"  R² Score                  : {r2:.4f}")
print(f"  Final Val Loss            : {min(history.history['val_loss']):.4f}")
 
 
# ─────────────────────────────────────────────────────────
# SAVE ALL MODELS & SCALERS
# ─────────────────────────────────────────────────────────
print("\n" + "─" * 55)
print("  Saving Models...")
print("─" * 55)
 
with open('rf_severity_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("  ✅ Random Forest saved   → rf_severity_model.pkl")
 
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("  ✅ Label Encoder saved   → label_encoder.pkl")
 
with open('feature_scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("  ✅ Feature Scaler saved  → feature_scaler.pkl")
 
with open('dosage_scaler.pkl', 'wb') as f:
    pickle.dump(dosage_scaler, f)
print("  ✅ Dosage Scaler saved   → dosage_scaler.pkl")
 
dl_model.save('dl_dosage_model.h5')
print("  ✅ Neural Network saved  → dl_dosage_model.h5")
 
print("\n" + "=" * 55)
print("  ✅ ALL MODELS TRAINED & SAVED SUCCESSFULLY!")
print("  Next step: run  →  streamlit run app.py")
print("=" * 55)