import numpy as np
import pandas as pd


def clean(frame):
    """Stateless cleaning rules. Takes raw customer rows, returns cleaned rows."""
    out = frame.copy()                                              # never change the caller's data
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")         # blank text becomes missing
    out.loc[out["MonthlyCharges"] > 120, "MonthlyCharges"] = np.nan  # impossible price
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    # billing rule: TotalCharges = tenure x MonthlyCharges
    need_tenure = out["tenure"].isna() & out["TotalCharges"].notna() & (out["MonthlyCharges"] > 0)
    out.loc[need_tenure, "tenure"] = (out["TotalCharges"] / out["MonthlyCharges"]).round().clip(0, 72)[need_tenure]
    need_charge = out["MonthlyCharges"].isna() & out["TotalCharges"].notna() & (out["tenure"] > 0)
    out.loc[need_charge, "MonthlyCharges"] = (out["TotalCharges"] / out["tenure"])[need_charge]
    for col in out.columns:                                          # tidy repeated labels
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].replace({"No internet service": "No", "No phone service": "No"})
    return out


def add_features(frame):
    """Stateless features chosen on Day 19. Takes cleaned rows, returns rows with new columns."""
    out = frame.copy()
    support = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    streaming = ["StreamingTV", "StreamingMovies"]
    tenure, charge, total = out["tenure"], out["MonthlyCharges"], out["TotalCharges"]

    out["tenure_group"] = pd.cut(tenure, bins=[-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]).astype(object)
    out["is_new_customer"] = (tenure <= 6).astype(int)
    out["has_internet"] = (out["InternetService"] != "No").astype(int)
    out["support_services"] = (out[support] == "Yes").sum(axis=1)
    n_services = out["support_services"] + (out[streaming] == "Yes").sum(axis=1)

    ratio = (total / (tenure * charge)).where(tenure > 0)                       # billing consistency
    avg_spend = (total / tenure.where(tenure > 0)).fillna(charge)               # what the customer usually pays
    out["bill_change"] = (charge - avg_spend).where(ratio.between(0.5, 1.5) | ratio.isna(), 0.0)
    out["charge_per_service"] = charge / (1 + n_services)

    out["risky_profile"] = ((out["Contract"] == "Month-to-month") & (out["InternetService"] == "Fiber optic")
                            & (out["PaymentMethod"] == "Electronic check")).astype(int)
    out["is_autopay"] = out["PaymentMethod"].fillna("").str.contains("automatic", regex=False).astype(int)
    out["long_contract"] = (out["Contract"] != "Month-to-month").astype(int)
    out["household_size"] = (out["Partner"] == "Yes").astype(int) + (out["Dependents"] == "Yes").astype(int)
    out["senior_alone"] = ((out["SeniorCitizen"] == 1) & (out["Partner"] == "No") & (out["Dependents"] == "No")).astype(int)
    return out
