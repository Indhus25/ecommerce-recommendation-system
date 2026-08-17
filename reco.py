import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# STEP 1: LOAD DATASET
# ============================================================

df = pd.read_csv("data/filtered_events.csv")

print("Dataset loaded successfully!")

# ============================================================
# STEP 2: ASSIGN INTERACTION SCORES
# ============================================================

interaction_scores = {
    "view": 1,
    "addtocart": 3,
    "transaction": 5
}

df["score"] = df["event"].map(interaction_scores)

print("\n========== INTERACTION SCORES ==========")
print(df[["event", "score"]].drop_duplicates())

# ============================================================
# STEP 3: CREATE USER-ITEM MATRIX
# ============================================================

user_item_matrix = df.pivot_table(
    index="visitorid",
    columns="itemid",
    values="score",
    aggfunc="sum",
    fill_value=0
)

print("\n========== USER-ITEM MATRIX ==========")
print("Matrix shape:", user_item_matrix.shape)

print("\nFirst 5 users:")
print(user_item_matrix.head())

# ============================================================
# STEP 4: CALCULATE USER SIMILARITY
# ============================================================

user_similarity = cosine_similarity(user_item_matrix)

print("\n========== USER SIMILARITY ==========")
print("Similarity matrix shape:", user_similarity.shape)

# ============================================================
# STEP 5: SELECT TARGET USER
# ============================================================

target_user = user_item_matrix.index[0]

user_index = user_item_matrix.index.get_loc(target_user)

# Similarity scores of target user with all other users
similarity_scores = user_similarity[user_index]

# Convert similarity scores into a Series
similar_users = pd.Series(
    similarity_scores,
    index=user_item_matrix.index
)

# Remove target user itself
similar_users = similar_users.drop(target_user)

# Select top 5 most similar users
top_similar_users = (
    similar_users
    .sort_values(ascending=False)
    .head(5)
)

print("\n========== TARGET USER ==========")
print("User ID:", target_user)

print("\n========== TOP 5 SIMILAR USERS ==========")
print(top_similar_users)

# ============================================================
# STEP 6: FIND PRODUCTS ALREADY INTERACTED WITH
# ============================================================

target_user_items = set(
    user_item_matrix.loc[target_user][
        user_item_matrix.loc[target_user] > 0
    ].index
)

# ============================================================
# STEP 7: SIMILARITY-WEIGHTED RECOMMENDATIONS
# ============================================================

# Get interaction data of the similar users
similar_user_matrix = user_item_matrix.loc[
    top_similar_users.index
]

# Weight each user's product interactions
# according to how similar they are to the target user
weighted_interactions = (
    similar_user_matrix
    .multiply(top_similar_users, axis=0)
)

# Calculate total recommendation score for every product
recommendation_scores = weighted_interactions.sum(axis=0)

# Remove products the target user has already interacted with
recommendation_scores = recommendation_scores.drop(
    labels=target_user_items,
    errors="ignore"
)

# Select Top 5 recommendations
recommendations = (
    recommendation_scores
    .sort_values(ascending=False)
    .head(5)
)

# ============================================================
# STEP 8: DISPLAY FINAL RECOMMENDATIONS
# ============================================================

print("\n========== SIMILARITY-WEIGHTED RECOMMENDATIONS ==========")

print("Target User:", target_user)

print("\nRecommended Products:")

for rank, (item_id, score) in enumerate(
    recommendations.items(),
    start=1
):
    print(
        f"{rank}. Product {item_id} "
        f"→ Score: {score:.3f}"
    )