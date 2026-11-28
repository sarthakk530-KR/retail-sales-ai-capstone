import pandas as pd

def make_features(df):
    out = df.copy()
    out["discount_rate"] = out["discount_pct"] / 100
    out["month"] = out["date"].dt.month
    out["quarter"] = out["date"].dt.quarter
    out["day_of_week"] = out["date"].dt.dayofweek
    return out
