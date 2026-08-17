import pandas as pd

# Load dataset
df = pd.read_csv("data/events.csv")

# Keep only useful interaction types
df = df[df["event"].isin(["view", "addtocart", "transaction"])]

# Count unique products interacted with by each user
user_item_count = df.groupby("visitorid")["itemid"].nunique()

# Count unique users interacting with each product
item_user_count = df.groupby("itemid")["visitorid"].nunique()


print("========== USER UNIQUE PRODUCT ANALYSIS ==========")

print("Average unique products per user:",
      round(user_item_count.mean(), 2))

print("Maximum unique products for one user:",
      user_item_count.max())

print("\nUsers with at least 2 products:",
      (user_item_count >= 2).sum())

print("Users with at least 3 products:",
      (user_item_count >= 3).sum())

print("Users with at least 5 products:",
      (user_item_count >= 5).sum())

print("Users with at least 10 products:",
      (user_item_count >= 10).sum())


print("\n========== PRODUCT UNIQUE USER ANALYSIS ==========")

print("Average unique users per product:",
      round(item_user_count.mean(), 2))

print("Maximum unique users for one product:",
      item_user_count.max())

print("\nProducts interacted by at least 2 users:",
      (item_user_count >= 2).sum())

print("Products interacted by at least 3 users:",
      (item_user_count >= 3).sum())

print("Products interacted by at least 5 users:",
      (item_user_count >= 5).sum())

print("Products interacted by at least 10 users:",
      (item_user_count >= 10).sum())

print("Products interacted by at least 20 users:",
      (item_user_count >= 20).sum())