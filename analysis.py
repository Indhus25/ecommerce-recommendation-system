import pandas as pd

# Load dataset
df = pd.read_csv("data/events.csv")

print("========== BASIC INFORMATION ==========")

print("Total interactions:", len(df))
print("Unique users:", df["visitorid"].nunique())
print("Unique products:", df["itemid"].nunique())

print("\n========== EVENT ANALYSIS ==========")

event_counts = df["event"].value_counts()
print(event_counts)

print("\n========== EVENT PERCENTAGE ==========")

event_percentage = df["event"].value_counts(normalize=True) * 100
print(event_percentage.round(2))

print("\n========== USER INTERACTION ANALYSIS ==========")

user_interactions = df.groupby("visitorid").size()

print("Average interactions per user:",
      round(user_interactions.mean(), 2))

print("Maximum interactions by one user:",
      user_interactions.max())

print("Users with only 1 interaction:",
      (user_interactions == 1).sum())

print("\n========== PRODUCT INTERACTION ANALYSIS ==========")

product_interactions = df.groupby("itemid").size()

print("Average interactions per product:",
      round(product_interactions.mean(), 2))

print("Maximum interactions for one product:",
      product_interactions.max())

print("Products with only 1 interaction:",
      (product_interactions == 1).sum())