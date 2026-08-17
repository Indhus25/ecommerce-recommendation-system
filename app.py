import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="E-Commerce Recommendation System",
    page_icon="🛍️",
    layout="wide"
)


# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/filtered_events.csv"
    )

    return df


df = load_data()


# ============================================================
# INTERACTION WEIGHTS
# ============================================================

interaction_scores = {
    "view": 1,
    "addtocart": 4,
    "transaction": 8
}

df["score"] = df["event"].map(
    interaction_scores
)


# ============================================================
# USER-ITEM MATRIX
# ============================================================

@st.cache_data
def create_matrix(data):

    matrix = data.pivot_table(
        index="visitorid",
        columns="itemid",
        values="score",
        aggfunc="sum",
        fill_value=0
    )

    return matrix


user_item_matrix = create_matrix(df)


# ============================================================
# USER SIMILARITY
# ============================================================

@st.cache_data
def calculate_similarity(matrix):

    return cosine_similarity(matrix)


user_similarity = calculate_similarity(
    user_item_matrix
)


# ============================================================
# RECOMMENDATION FUNCTION
# ============================================================

def recommend_products(user_id, top_k=5):

    user_index = (
        user_item_matrix.index
        .get_loc(user_id)
    )

    similarity_scores = (
        user_similarity[user_index]
    )

    similar_users = pd.Series(
        similarity_scores,
        index=user_item_matrix.index
    )

    similar_users = (
        similar_users
        .drop(user_id)
        .sort_values(ascending=False)
        .head(20)
    )

    similar_user_matrix = (
        user_item_matrix.loc[
            similar_users.index
        ]
    )

    weighted_interactions = (
        similar_user_matrix
        .multiply(
            similar_users,
            axis=0
        )
    )

    recommendation_scores = (
        weighted_interactions.sum(axis=0)
    )

    user_items = set(
        user_item_matrix.loc[user_id][
            user_item_matrix.loc[user_id] > 0
        ].index
    )

    recommendation_scores = (
        recommendation_scores
        .drop(
            labels=user_items,
            errors="ignore"
        )
    )

    return (
        recommendation_scores
        .sort_values(ascending=False)
        .head(top_k)
    )


# ============================================================
# HEADER
# ============================================================

st.title(
    "🛍️ E-Commerce Recommendation System"
)

st.write(
    "Personalized product recommendations "
    "using user–item interaction data and "
    "collaborative filtering."
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "👤 Customer Selection"
)

selected_user = st.sidebar.selectbox(
    "Select User ID",
    user_item_matrix.index.tolist()
)


# ============================================================
# BUSINESS OVERVIEW
# ============================================================

st.subheader("📊 Business Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Users",
        f"{df['visitorid'].nunique():,}"
    )

with col2:
    st.metric(
        "Products",
        f"{df['itemid'].nunique():,}"
    )

with col3:
    st.metric(
        "Interactions",
        f"{len(df):,}"
    )

with col4:
    st.metric(
        "Transactions",
        f"{(df['event'] == 'transaction').sum():,}"
    )


st.divider()


# ============================================================
# RECOMMENDATIONS
# ============================================================

st.subheader(
    f"🎯 Recommended Products for User {selected_user}"
)

recommendations = recommend_products(
    selected_user
)

if len(recommendations) > 0:

    max_score = recommendations.max()

    for rank, (item_id, score) in enumerate(
        recommendations.items(),
        start=1
    ):

        col1, col2 = st.columns(
            [3, 1]
        )

        with col1:

            if rank == 1:
                st.markdown(
                    f"### 🥇 Product ID: {item_id}"
                )

            elif rank == 2:
                st.markdown(
                    f"### 🥈 Product ID: {item_id}"
                )

            elif rank == 3:
                st.markdown(
                    f"### 🥉 Product ID: {item_id}"
                )

            else:
                st.markdown(
                    f"### {rank}. Product ID: {item_id}"
                )

        with col2:

            st.metric(
                "Score",
                f"{score:.3f}"
            )

        st.progress(
            float(score / max_score)
        )

        st.caption(
            "Recommended using similarity-weighted "
            "user interaction patterns."
        )

else:

    st.warning(
        "No recommendations available."
    )


st.divider()


# ============================================================
# INTERACTION ANALYTICS
# ============================================================

st.subheader(
    "📈 Customer Interaction Analytics"
)

event_counts = (
    df["event"]
    .value_counts()
)

chart_data = pd.DataFrame({
    "Interactions": event_counts
})

st.bar_chart(
    chart_data
)


# ============================================================
# EVENT PERCENTAGES
# ============================================================

st.subheader(
    "📊 Interaction Distribution"
)

percentages = (
    event_counts /
    len(df) *
    100
).round(2)

percentage_df = pd.DataFrame({
    "Interaction": percentages.index,
    "Percentage": percentages.values
})

st.dataframe(
    percentage_df,
    hide_index=True,
    use_container_width=True
)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

st.subheader(
    "🤖 Recommendation Model"
)

col1, col2, col3 = st.columns(3)

with col1:
    st.info(
        "**Method**\n\n"
        "User-Based Collaborative Filtering"
    )

with col2:
    st.info(
        "**Similarity**\n\n"
        "Cosine Similarity"
    )

with col3:
    st.info(
        "**Recommendations**\n\n"
        "Top 5 Products"
    )


st.subheader(
    "⚙️ Interaction Weights"
)

weights_df = pd.DataFrame({
    "Interaction": [
        "View",
        "Add to Cart",
        "Transaction"
    ],
    "Weight": [
        1,
        4,
        8
    ]
})

st.dataframe(
    weights_df,
    hide_index=True,
    use_container_width=True
)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.subheader(
    "📊 Model Performance"
)

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Precision@5",
        "1.33%"
    )

with col2:
    st.metric(
        "Recall@5",
        "6.63%"
    )


# ============================================================
# BUSINESS INSIGHT
# ============================================================

st.subheader(
    "💡 Key Business Insight"
)

st.write(
    "The dataset contains a high proportion of product views "
    "compared with add-to-cart actions and transactions. "
    "Personalized recommendations can help users discover "
    "relevant products from the large number of products "
    "available on an e-commerce platform."
)