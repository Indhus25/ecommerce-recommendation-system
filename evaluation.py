import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# ============================================================
# STEP 1: LOAD DATA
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

# ============================================================
# STEP 3: SORT BY USER AND TIME
# ============================================================

df = df.sort_values(
    ["visitorid", "timestamp"]
)

# ============================================================
# STEP 4: CREATE TRAIN AND TEST DATA
# ============================================================

# Last interaction of every user → test
test_df = (
    df.groupby("visitorid")
      .tail(1)
)

# Everything before the last interaction → train
train_df = df.drop(
    test_df.index
)

print("\n========== TRAIN / TEST SPLIT ==========")

print("Training interactions:", len(train_df))
print("Testing interactions:", len(test_df))

# ============================================================
# STEP 5: CREATE TRAINING USER-ITEM MATRIX
# ============================================================

train_matrix = train_df.pivot_table(
    index="visitorid",
    columns="itemid",
    values="score",
    aggfunc="sum",
    fill_value=0
)

print("\nTraining matrix shape:", train_matrix.shape)

# ============================================================
# STEP 6: KEEP ONLY TEST USERS PRESENT IN TRAINING
# ============================================================

test_df = test_df[
    test_df["visitorid"].isin(train_matrix.index)
]

# ============================================================
# STEP 7: CALCULATE USER SIMILARITY
# ============================================================

user_similarity = cosine_similarity(train_matrix)

user_indices = pd.Series(
    range(len(train_matrix)),
    index=train_matrix.index
)

# ============================================================
# STEP 8: RECOMMENDATION FUNCTION
# ============================================================

def recommend_products(user_id, top_k=5):

    # Check whether user exists
    if user_id not in train_matrix.index:
        return []

    user_index = user_indices[user_id]

    # Similarity scores
    similarity_scores = user_similarity[user_index]

    similar_users = pd.Series(
        similarity_scores,
        index=train_matrix.index
    )

    # Remove target user
    similar_users = similar_users.drop(
        user_id
    )

    # Select top similar users
    top_users = (
        similar_users
        .sort_values(ascending=False)
        .head(5)
    )

    # Similar users' interactions
    similar_user_matrix = train_matrix.loc[
        top_users.index
    ]

    # Similarity-weighted interactions
    weighted_interactions = (
        similar_user_matrix
        .multiply(top_users, axis=0)
    )

    recommendation_scores = (
        weighted_interactions.sum(axis=0)
    )

    # Remove products already interacted with
    user_items = set(
        train_matrix.loc[user_id][
            train_matrix.loc[user_id] > 0
        ].index
    )

    recommendation_scores = (
        recommendation_scores
        .drop(
            labels=user_items,
            errors="ignore"
        )
    )

    # Return Top-K products
    return (
        recommendation_scores
        .sort_values(ascending=False)
        .head(top_k)
        .index
        .tolist()
    )


# ============================================================
# STEP 9: EVALUATE PRECISION@5 AND RECALL@5
# ============================================================

hits = 0
total_users = 0

for user_id, group in test_df.groupby("visitorid"):

    actual_items = set(
        group["itemid"]
    )

    recommendations = set(
        recommend_products(
            user_id,
            top_k=5
        )
    )

    if not recommendations:
        continue

    hit_count = len(
        actual_items.intersection(
            recommendations
        )
    )

    hits += hit_count
    total_users += 1


# ============================================================
# STEP 10: CALCULATE METRICS
# ============================================================

if total_users > 0:

    precision_at_5 = (
        hits / (total_users * 5)
    )

    recall_at_5 = (
        hits / total_users
    )

    print("\n========== MODEL EVALUATION ==========")

    print("Users evaluated:", total_users)

    print("Successful recommendation hits:", hits)

    print(
        f"Precision@5: "
        f"{precision_at_5:.4f}"
    )

    print(
        f"Recall@5: "
        f"{recall_at_5:.4f}"
    )

else:

    print(
        "No users available for evaluation."
    )