import pandas as pd

print("Loading original dataset...")

df = pd.read_csv("data/events.csv")

print("Original dataset:", df.shape)

# Keep useful interaction types
df = df[df["event"].isin(["view", "addtocart", "transaction"])].copy()

print("After selecting useful events:", df.shape)


# --------------------------------------------------
# ITERATIVE FILTERING
# --------------------------------------------------

MIN_USER_ITEMS = 5
MIN_ITEM_USERS = 10

previous_shape = None

while previous_shape != df.shape:

    previous_shape = df.shape

    # Keep users who interacted with at least
    # 10 different products
    user_counts = df.groupby("visitorid")["itemid"].nunique()

    active_users = user_counts[
        user_counts >= MIN_USER_ITEMS
    ].index

    df = df[df["visitorid"].isin(active_users)]

    # Keep products interacted with by at least
    # 20 different users
    item_counts = df.groupby("itemid")["visitorid"].nunique()

    popular_items = item_counts[
        item_counts >= MIN_ITEM_USERS
    ].index

    df = df[df["itemid"].isin(popular_items)]


# --------------------------------------------------
# FINAL INFORMATION
# --------------------------------------------------

print("\n========== FINAL DATASET ==========")

print("Final interactions:", len(df))

print("Final unique users:",
      df["visitorid"].nunique())

print("Final unique products:",
      df["itemid"].nunique())

print("\nEvent distribution:")
print(df["event"].value_counts())

print("\nSaving filtered dataset...")

df.to_csv("data/filtered_events.csv", index=False)

print("\nDONE!")
print("Saved as: data/filtered_events.csv")