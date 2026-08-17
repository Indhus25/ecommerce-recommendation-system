import pandas as pd

# Load our filtered dataset
df = pd.read_csv("data/filtered_events.csv")

print("========== DATASET OVERVIEW ==========")

print("Total interactions:", len(df))
print("Unique users:", df["visitorid"].nunique())
print("Unique products:", df["itemid"].nunique())

print("\n========== EVENT DISTRIBUTION ==========")

event_counts = df["event"].value_counts()

print(event_counts)

print("\nEvent percentages:")
print((event_counts / len(df) * 100).round(2))

print("\n========== USER ACTIVITY ==========")

user_activity = df.groupby("visitorid")["itemid"].nunique()

print("Average unique products per user:",
      round(user_activity.mean(), 2))

print("Maximum unique products for a user:",
      user_activity.max())

print("Minimum unique products for a user:",
      user_activity.min())

print("\n========== PRODUCT POPULARITY ==========")

product_activity = df.groupby("itemid")["visitorid"].nunique()

print("Average unique users per product:",
      round(product_activity.mean(), 2))

print("Maximum unique users for a product:",
      product_activity.max())

print("Minimum unique users for a product:",
      product_activity.min())

print("\n========== TOP 10 PRODUCTS ==========")

top_products = (
    df.groupby("itemid")
      .size()
      .sort_values(ascending=False)
      .head(10)
)

print(top_products)

print("\n========== TOP 10 MOST PURCHASED PRODUCTS ==========")

top_purchased = (
    df[df["event"] == "transaction"]
      .groupby("itemid")
      .size()
      .sort_values(ascending=False)
      .head(10)
)

print(top_purchased)
import matplotlib.pyplot as plt

# Event distribution chart
event_counts = df["event"].value_counts()

plt.figure(figsize=(8, 5))
event_counts.plot(kind="bar")

plt.title("Distribution of User–Item Interactions")
plt.xlabel("Interaction Type")
plt.ylabel("Number of Interactions")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()
# Top 10 most popular products
top_products = (
    df.groupby("itemid")
      .size()
      .sort_values(ascending=False)
      .head(10)
)

plt.figure(figsize=(10, 5))
top_products.plot(kind="bar")

plt.title("Top 10 Most Popular Products")
plt.xlabel("Product ID")
plt.ylabel("Number of Interactions")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
# Top 10 most purchased products
top_purchased = (
    df[df["event"] == "transaction"]
    .groupby("itemid")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10, 5))
top_purchased.plot(kind="bar")

plt.title("Top 10 Most Purchased Products")
plt.xlabel("Product ID")
plt.ylabel("Number of Transactions")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
# User activity distribution
# User activity distribution - focused view
user_activity = df.groupby("visitorid")["itemid"].nunique()

plt.figure(figsize=(10, 5))
plt.hist(user_activity[user_activity <= 100], bins=20)

plt.title("User Activity Distribution (Up to 100 Products)")
plt.xlabel("Number of Unique Products Interacted With")
plt.ylabel("Number of Users")

plt.tight_layout()
plt.show()
# Customer journey / interaction funnel

event_counts = df["event"].value_counts()

view_count = event_counts.get("view", 0)
cart_count = event_counts.get("addtocart", 0)
purchase_count = event_counts.get("transaction", 0)

print("\n========== CUSTOMER JOURNEY ==========")

print("Views:", view_count)
print("Add to Cart:", cart_count)
print("Transactions:", purchase_count)

# Funnel visualization
funnel_data = pd.Series(
    [view_count, cart_count, purchase_count],
    index=["View", "Add to Cart", "Transaction"]
)

plt.figure(figsize=(8, 5))
funnel_data.plot(kind="bar")

plt.title("Customer Interaction Funnel")
plt.xlabel("Customer Action")
plt.ylabel("Number of Interactions")
plt.xticks(rotation=0)

plt.tight_layout()
plt.show()