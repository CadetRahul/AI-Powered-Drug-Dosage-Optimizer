import numpy as np
import pandas as pd
 
np.random.seed(42)
n_samples = 2000
 
# ─────────────────────────────────────────
# Disease & Drug Configuration
# ─────────────────────────────────────────
DISEASES     = ['Diabetes', 'Hypertension', 'Infection', 'Pain', 'Heart Disease']
DISEASE_CODE = {d: i for i, d in enumerate(DISEASES)}
 
# (drug_name, min_dose_mg, max_dose_mg)
DRUG_MAP = {
    'Diabetes'     : ('Metformin',   500,  2000),
    'Hypertension' : ('Amlodipine',    5,    10),
    'Infection'    : ('Amoxicillin', 250,  1000),
    'Pain'         : ('Ibuprofen',   200,   800),
    'Heart Disease': ('Aspirin',      75,   325),
}
 
# ─────────────────────────────────────────
# Generate Patient Features
# ─────────────────────────────────────────
age            = np.random.randint(18, 85,  n_samples).astype(float)
weight         = np.random.uniform(40, 120, n_samples)          # kg
gender         = np.random.randint(0, 2,    n_samples)          # 0=Female, 1=Male
disease_idx    = np.random.randint(0, 5,    n_samples)
blood_pressure = np.random.randint(90, 180, n_samples).astype(float)   # systolic mmHg
glucose        = np.random.randint(70, 300, n_samples).astype(float)   # mg/dL
kidney_fn      = np.round(np.random.uniform(0.3, 1.0, n_samples), 2)  # 1.0 = healthy
liver_fn       = np.round(np.random.uniform(0.3, 1.0, n_samples), 2)
allergy_flag   = np.random.randint(0, 2, n_samples)                    # 0=No, 1=Yes
 
# ─────────────────────────────────────────
# Calculate Severity Score (1–5)
# Based on patient's clinical indicators
# ─────────────────────────────────────────
bp_factor      = (blood_pressure - 90) / 90          # 0–1
glucose_factor = (glucose - 70) / 230                # 0–1
organ_penalty  = (2 - kidney_fn - liver_fn) / 2      # higher = worse organs (0–1)
age_factor     = (age - 18) / 67                     # older = slightly higher severity
 
severity_score = (
    1.5 * bp_factor
  + 1.5 * glucose_factor
  + 1.0 * organ_penalty
  + 0.5 * age_factor
  + np.random.normal(0, 0.2, n_samples)              # add noise
)
# Scale to 1–5
severity_score = np.clip(severity_score * 2.5 + 1, 1, 5)
 
# Severity Category for ML model
def get_severity_label(s):
    if s <= 2.3:
        return 'Low'
    elif s <= 3.7:
        return 'Medium'
    else:
        return 'High'
 
severity_label = np.array([get_severity_label(s) for s in severity_score])
 
# ─────────────────────────────────────────
# Calculate Recommended Dosage (Target)
# ─────────────────────────────────────────
recommended_dosage = []
drug_name_col      = []
 
for i in range(n_samples):
    disease      = DISEASES[disease_idx[i]]
    drug, mn, mx = DRUG_MAP[disease]
 
    # Base: severity drives dosage
    base        = mn + ((severity_score[i] - 1) / 4) * (mx - mn)
    # Weight adjustment (normalized to 70 kg)
    wt_factor   = weight[i] / 70
    # Organ impairment → reduce dose
    organ_f     = min(kidney_fn[i], liver_fn[i])
    # Elderly patients get ~15% lower dose
    age_f       = 0.85 if age[i] > 65 else 1.0
    # Allergy → slightly lower dose as precaution
    allergy_f   = 0.90 if allergy_flag[i] == 1 else 1.0
 
    dose = base * wt_factor * organ_f * age_f * allergy_f
    dose = np.clip(dose, mn, mx)
    dose += np.random.normal(0, (mx - mn) * 0.02)   # small noise
    dose = np.clip(dose, mn, mx)
 
    recommended_dosage.append(round(dose, 2))
    drug_name_col.append(drug)
 
# ─────────────────────────────────────────
# Build DataFrame
# ─────────────────────────────────────────
df = pd.DataFrame({
    'age'              : age.astype(int),
    'weight'           : np.round(weight, 1),
    'gender'           : gender,
    'disease'          : [DISEASES[i] for i in disease_idx],
    'disease_code'     : disease_idx,
    'blood_pressure'   : blood_pressure.astype(int),
    'glucose'          : glucose.astype(int),
    'kidney_function'  : kidney_fn,
    'liver_function'   : liver_fn,
    'allergy_flag'     : allergy_flag,
    'severity_score'   : np.round(severity_score, 2),
    'severity_category': severity_label,
    'drug_name'        : drug_name_col,
    'recommended_dosage': recommended_dosage,
})
 
df.to_csv('drug_dataset.csv', index=False)
print(f"✅ Dataset saved! Shape: {df.shape}")
print(f"\nSample:\n{df.head()}")
print(f"\nSeverity Distribution:\n{df['severity_category'].value_counts()}")
print(f"\nDisease Distribution:\n{df['disease'].value_counts()}")