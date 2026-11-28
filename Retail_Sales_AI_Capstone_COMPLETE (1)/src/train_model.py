import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("../data/retail_sales_clean.csv", parse_dates=["date"])
df["month"] = df["date"].dt.month
df["quarter"] = df["date"].dt.quarter
df["day_of_week"] = df["date"].dt.dayofweek

features = ["category","region","channel","price","discount_pct","marketing_spend",
            "month","quarter","day_of_week"]
X, y = df[features], df["units_sold"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

cat = ["category","region","channel"]
num = [c for c in features if c not in cat]
prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                          ("num", "passthrough", num)])
pipe = Pipeline([("preprocess", prep),
                 ("model", RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1))])
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

metrics = {
    "MAE": float(mean_absolute_error(y_test, pred)),
    "RMSE": float(mean_squared_error(y_test, pred)**0.5),
    "R2": float(r2_score(y_test, pred))
}
joblib.dump(pipe, "../models/retail_units_model.joblib")
import json
with open("../experiments/run_metrics.json","w") as f:
    json.dump(metrics, f, indent=2)
print(metrics)
