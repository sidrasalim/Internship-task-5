# Task 5: Exploratory Data Analysis (EDA) — Retail Sales
# Synthetic practice dataset; not real customer data.
# Keep retail_sales_eda_dataset.csv in the same folder before running.

# # Task 5: Exploratory Data Analysis (EDA) — Retail Sales
#
# **Objective:** Extract insights using visual and statistical exploration.
#
# **Dataset:** `retail_sales_eda_dataset.csv`, an original, reproducible practice dataset generated for this task because the brief permits a relevant dataset of our own. It contains 600 order records with product category, region, payment method, unit price, quantity, discount, order date and sales.
#
# **Tools:** Python, Pandas, Matplotlib and Seaborn.
#
# > The dataset is synthetic and is intended for demonstrating EDA techniques. It does not represent actual customer transactions.

# If required, install dependencies in a notebook cell:
# %pip install pandas matplotlib seaborn

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("retail_sales_eda_dataset.csv", parse_dates=["Order_Date"])
df.head()


# ## 1. Initial inspection

print("Shape:", df.shape)
df.info()


df.describe(include="all").T


print("Missing values by column:")
print(df.isna().sum())
print("\\nCategory counts:")
print(df["Category"].value_counts())


# ## 2. Data cleaning

# Work on a copy. Fill categorical missing values with the mode
# and the numeric discount field with its median.
eda = df.copy()
eda["Region"] = eda["Region"].fillna(eda["Region"].mode()[0])
eda["Discount_Percent"] = eda["Discount_Percent"].fillna(eda["Discount_Percent"].median())

# Check duplicate order identifiers and data types.
print("Duplicate Order_ID values:", eda["Order_ID"].duplicated().sum())
print(eda.isna().sum())


# ## 3. Univariate analysis

# Sales histogram
plt.figure(figsize=(8, 4))
sns.histplot(eda["Sales"], bins=25, kde=True)
plt.title("Distribution of Order Sales")
plt.xlabel("Sales")
plt.tight_layout()
plt.show()

# Boxplot
plt.figure(figsize=(8, 4))
sns.boxplot(data=eda, x="Category", y="Sales")
plt.title("Sales by Product Category")
plt.xticks(rotation=15)
plt.tight_layout()
plt.show()


# **Observation:** Sales are spread across a wide range because order value depends on product price and quantity. The boxplot helps compare medians, spread and potential unusually high-value orders across categories.

# ## 4. Bivariate analysis

plt.figure(figsize=(8, 4))
sns.scatterplot(data=eda, x="Quantity", y="Sales", hue="Category", alpha=0.7)
plt.title("Quantity vs Sales")
plt.tight_layout()
plt.show()

category_summary = eda.groupby("Category")["Sales"].agg(["count", "mean", "sum"]).sort_values("sum", ascending=False)
display(category_summary)


# **Observation:** Sales generally rise as quantity increases, although the strength of the relationship varies because unit prices and discounts differ. Category summaries identify which product groups contribute most to revenue.

# ## 5. Multivariate analysis and correlation

numeric = eda.select_dtypes(include="number")
corr = numeric.corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

sns.pairplot(eda[["Unit_Price", "Quantity", "Discount_Percent", "Sales"]].dropna())
plt.show()


# **Observation:** The heatmap summarizes pairwise linear correlations among numeric variables. Sales is expected to have a positive relationship with both unit price and quantity because these contribute directly to order value. Correlation does not prove causation, and the pairplot shows distributions and pairwise patterns.

# ## 6. Time-based trend

eda["Order_Date"] = pd.to_datetime(eda["Order_Date"])
monthly_sales = eda.groupby(eda["Order_Date"].dt.to_period("M"))["Sales"].sum()
monthly_sales.plot(marker="o", figsize=(8, 4), title="Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Total sales")
plt.tight_layout()
plt.show()


# **Observation:** Monthly totals vary over the year. With a single year of synthetic records, this chart demonstrates how time-based aggregation can reveal peaks and quieter periods; it should not be treated as a real market forecast.

# ## 7. Summary of findings

print("Total sales:", round(eda["Sales"].sum(), 2))
print("Average order sales:", round(eda["Sales"].mean(), 2))
print("Median order sales:", round(eda["Sales"].median(), 2))
print("\\nSales by category:")
print(eda.groupby("Category")["Sales"].sum().sort_values(ascending=False))


# ### Conclusion
# This EDA workflow demonstrates data inspection, missing-value treatment, descriptive statistics, value counts, univariate plots, bivariate plots, a pairplot, a correlation heatmap and a time trend. The main practical lesson is to combine summary statistics with visual exploration, then explain each chart in the context of the dataset.
#
# ### Limitations
# - The data is synthetic, not collected from a real business.
# - Patterns are illustrative and should not be used for business decisions.
# - Correlation indicates association, not causation.
