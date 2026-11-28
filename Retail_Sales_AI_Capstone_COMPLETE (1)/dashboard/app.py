import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Retail Sales AI Dashboard", layout="wide")
st.title("Retail Sales AI Dashboard")
df = pd.read_csv("data/retail_sales_clean.csv", parse_dates=["date"])

c1, c2, c3 = st.columns(3)
c1.metric("Total Units", f"{df.units_sold.sum():,.0f}")
c2.metric("Avg Price", f"${df.price.mean():,.2f}")
c3.metric("Avg Discount", f"{df.discount_pct.mean():.1f}%")

st.subheader("Sales by Category")
st.bar_chart(df.groupby("category")["units_sold"].sum())

st.subheader("Monthly Trend")
monthly = df.set_index("date").resample("M")["units_sold"].sum()
st.line_chart(monthly)

st.subheader("Prediction")
model = joblib.load("models/retail_units_model.joblib")
category = st.selectbox("Category", sorted(df.category.unique()))
region = st.selectbox("Region", sorted(df.region.unique()))
channel = st.selectbox("Channel", sorted(df.channel.unique()))
price = st.number_input("Price", min_value=1.0, value=100.0)
discount = st.number_input("Discount %", min_value=0.0, max_value=100.0, value=10.0)
marketing = st.number_input("Marketing spend", min_value=0.0, value=500.0)
if st.button("Predict units"):
    row = pd.DataFrame([{
        "category": category, "region": region, "channel": channel,
        "price": price, "discount_pct": discount, "marketing_spend": marketing,
        "month": pd.Timestamp.today().month, "quarter": pd.Timestamp.today().quarter,
        "day_of_week": pd.Timestamp.today().dayofweek
    }])
    pred = model.predict(row)[0]
    st.success(f"Predicted units sold: {pred:.0f}")
