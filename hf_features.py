import pandas as pd


def add_fe(X, mode="none"):
    """Feature engineering tanpa parameter yang dipelajari dari data (salinan persis dari notebook)."""
    X = X.copy()
    if mode in ("flags", "all"):
        X["ef_le_30"] = (X["ejection_fraction"] <= 30).astype(int)
        X["ef_le_40"] = (X["ejection_fraction"] <= 40).astype(int)
        X["hyponatremia"] = (X["serum_sodium"] < 135).astype(int)
        X["creat_gt_1_5"] = (X["serum_creatinine"] > 1.5).astype(int)
        X["age_ge_65"] = (X["age"] >= 65).astype(int)
        X["cpk_high"] = (X["creatinine_phosphokinase"] >= 1000).astype(int)
        X["thrombo_abn"] = ((X["platelets"] < 150000) | (X["platelets"] > 450000)).astype(int)
        X["n_flags"] = X[["ef_le_30", "hyponatremia", "creat_gt_1_5", "age_ge_65"]].sum(axis=1)
    if mode in ("interact", "all"):
        X["creat_per_ef"] = X["serum_creatinine"] / X["ejection_fraction"]
        X["age_per_ef"] = X["age"] / X["ejection_fraction"]
        X["age_x_creat"] = X["age"] * X["serum_creatinine"]
    return X
