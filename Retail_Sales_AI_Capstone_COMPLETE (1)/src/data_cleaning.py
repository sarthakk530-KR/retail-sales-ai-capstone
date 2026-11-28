import pandas as pd

def load_and_clean(path):
    df = pd.read_csv(path, parse_dates=["date"])
    numeric = ["price", "discount_pct", "marketing_spend", "units_sold"]
    for col in numeric:
        df[col] = df[col].fillna(df[col].median())
    return df

if __name__ == "__main__":
    df = load_and_clean("../data/retail_sales_raw.csv")
    df.to_csv("../data/retail_sales_clean.csv", index=False)
    print(df.info())
