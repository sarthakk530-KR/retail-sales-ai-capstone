import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../data/retail_sales_clean.csv", parse_dates=["date"])
monthly = df.groupby(df["date"].dt.to_period("M"))["units_sold"].sum()
monthly.plot(kind="line", title="Monthly Units Sold")
plt.tight_layout()
plt.savefig("../reports/monthly_units.png", dpi=160)
plt.close()

cat = df.groupby("category")["units_sold"].sum().sort_values()
cat.plot(kind="barh", title="Units Sold by Category")
plt.tight_layout()
plt.savefig("../reports/category_units.png", dpi=160)
plt.close()
print(df.describe(include="all"))
