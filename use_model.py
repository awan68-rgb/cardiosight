"""Contoh memakai model gagal jantung. Taruh berkas ini sejajar dengan hf_features.py dan heart_failure_models.joblib."""
from hf_features import add_fe          # WAJIB diimpor sebelum joblib.load
import joblib, pandas as pd

bundle = joblib.load("heart_failure_models.joblib")
meta, model = bundle["meta"], bundle["model_B"]      # model B = tanpa `time` (untuk pasien yang baru masuk)

pasien = pd.DataFrame([{
    "age": 72, "anaemia": 0, "creatinine_phosphokinase": 250, "diabetes": 1,
    "ejection_fraction": 25, "high_blood_pressure": 1, "platelets": 250000,
    "serum_creatinine": 2.1, "serum_sodium": 133, "sex": 1, "smoking": 0,
}])[meta["features_B"]]

p = float(model.predict_proba(pasien)[0, 1])
thr = meta["threshold_B"]
print(f"Probabilitas meninggal: {p:.2f}")
print(f"Threshold {thr:.2f} ->", "RISIKO TINGGI (perlu perhatian)" if p >= thr else "risiko lebih rendah")
print("Model:", meta["model_B"], "| scikit-learn saat disimpan:", meta["environment"]["scikit_learn"])
