import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)
from sklearn.decomposition import PCA

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="App User Behavior Segmentation",
    layout="wide"
)

st.title("📊 App User Behavior Segmentation Using K-Means")

# =====================================================
# FILE UPLOAD
# =====================================================

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload app_user_behavior_dataset.csv")
    st.stop()

df = pd.read_csv(uploaded_file)

# =====================================================
# PREPROCESSING
# =====================================================

working_df = df.copy()

if "user_id" in working_df.columns:
    user_ids = working_df["user_id"].copy()
else:
    user_ids = None

cat_cols = working_df.select_dtypes(
    include=["object"]
).columns.tolist()

if "user_id" in cat_cols:
    cat_cols.remove("user_id")

num_cols = working_df.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

# Missing Values

for col in num_cols:
    working_df[col] = (
        working_df[col]
        .fillna(
            working_df[col].median()
        )
    )

for col in cat_cols:
    working_df[col] = (
        working_df[col]
        .fillna(
            working_df[col].mode()[0]
        )
    )

# Encoding

encoders = {}

for col in cat_cols:

    le = LabelEncoder()

    working_df[col] = le.fit_transform(
        working_df[col].astype(str)
    )

    encoders[col] = le

# =====================================================
# FEATURES
# =====================================================

feature_cols = [

    "sessions_per_week",
    "avg_session_duration_min",
    "daily_active_minutes",
    "feature_clicks_per_session",
    "messages_sent",
    "notifications_opened",
    "days_since_last_login",
    "ads_clicked_last_30_days",
    "content_downloads",
    "social_shares",
    "churn_risk_score",
    "engagement_score",
    "account_age_days"

]

feature_cols = [
    c for c in feature_cols
    if c in working_df.columns
]

X = working_df[feature_cols]

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# =====================================================
# ELBOW METHOD
# =====================================================

inertia = []

for k in range(1, 11):

    km = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    km.fit(X_scaled)

    inertia.append(
        km.inertia_
    )

# =====================================================
# CLUSTERING
# =====================================================

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(
    X_scaled
)

working_df["Cluster"] = clusters

# =====================================================
# AUTO CLUSTER NAMES
# =====================================================

cluster_stats = (
    working_df
    .groupby("Cluster")
    [
        [
            "engagement_score",
            "churn_risk_score"
        ]
    ]
    .mean()
)

highest_engagement = (
    cluster_stats[
        "engagement_score"
    ].idxmax()
)

highest_churn = (
    cluster_stats[
        "churn_risk_score"
    ].idxmax()
)

lowest_engagement = (
    cluster_stats[
        "engagement_score"
    ].idxmin()
)

cluster_names = {}

for c in cluster_stats.index:

    if c == highest_engagement:

        cluster_names[c] = (
            "High Engagement"
        )

    elif c == highest_churn:

        cluster_names[c] = (
            "High Churn Risk"
        )

    elif c == lowest_engagement:

        cluster_names[c] = (
            "Low Engagement"
        )

    else:

        cluster_names[c] = (
            "Moderate Engagement"
        )

working_df["Cluster_Name"] = (
    working_df["Cluster"]
    .map(cluster_names)
)

# =====================================================
# PCA
# =====================================================

pca = PCA(
    n_components=2
)

pca_result = pca.fit_transform(
    X_scaled
)

pca_df = pd.DataFrame(
    pca_result,
    columns=["PC1", "PC2"]
)

pca_df["Cluster_Name"] = (
    working_df["Cluster_Name"]
)

# =====================================================
# SIDEBAR
# =====================================================

page = st.sidebar.selectbox(

    "Navigation",

    [

        "Project Overview",
        "Dataset Explorer",
        "EDA",
        "Correlation Analysis",
        "User Overview",
        "Elbow Method",
        "Cluster Analysis",
        "Cluster Profiles",
        "Customer Identification",
        "PCA Visualization",
        "Cluster Insights",
        "Performance Metrics",
        "Business Recommendations",
        "Export Results"

    ]
)

# =====================================================
# PROJECT OVERVIEW
# =====================================================

if page == "Project Overview":

    st.header("Project Overview")

    st.markdown("""
### Objective

Segment app users based on:

- Engagement
- Session activity
- Churn risk
- App interactions

### Algorithm Used

- K-Means Clustering

### Business Outcome

- User Segmentation
- Churn Prevention
- Personalized Marketing
- Product Optimization
""")

# =====================================================
# DATASET EXPLORER
# =====================================================

elif page == "Dataset Explorer":

    st.dataframe(df.head())

    st.write(
        "Shape:",
        df.shape
    )

    st.dataframe(
        df.dtypes.reset_index()
    )

    st.dataframe(
        df.isnull().sum()
    )

# =====================================================
# EDA
# =====================================================

elif page == "EDA":

    selected_col = st.selectbox(
        "Feature",
        feature_cols
    )

    fig, ax = plt.subplots()

    sns.histplot(
        df[selected_col],
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

# =====================================================
# CORRELATION
# =====================================================

elif page == "Correlation Analysis":

    corr = (
        working_df[
            feature_cols
        ]
        .corr()
    )

    fig, ax = plt.subplots(
        figsize=(10,8)
    )

    sns.heatmap(
        corr,
        cmap="coolwarm",
        annot=False
    )

    st.pyplot(fig)

# =====================================================
# USER OVERVIEW
# =====================================================

elif page == "User Overview":

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Users",
        len(df)
    )

    c2.metric(
        "Avg Sessions",
        round(
            df["sessions_per_week"]
            .mean(),
            2
        )
    )

    c3.metric(
        "Engagement",
        round(
            df["engagement_score"]
            .mean(),
            2
        )
    )

    c4.metric(
        "Churn Risk",
        round(
            df["churn_risk_score"]
            .mean(),
            2
        )
    )

# =====================================================
# ELBOW
# =====================================================

elif page == "Elbow Method":

    fig, ax = plt.subplots()

    ax.plot(
        range(1,11),
        inertia,
        marker="o"
    )

    st.pyplot(fig)

# =====================================================
# CLUSTER ANALYSIS
# =====================================================

elif page == "Cluster Analysis":

    fig, ax = plt.subplots()

    sns.countplot(
        data=working_df,
        x="Cluster_Name",
        palette="Set2"
    )

    plt.xticks(rotation=20)

    st.pyplot(fig)

# =====================================================
# CLUSTER PROFILE
# =====================================================

elif page == "Cluster Profiles":

    profile = (

        working_df
        .groupby("Cluster_Name")
        [
            [
                "sessions_per_week",
                "daily_active_minutes",
                "engagement_score",
                "churn_risk_score"
            ]
        ]
        .mean()
    )

    st.dataframe(profile)

    st.bar_chart(profile)

# =====================================================
# CUSTOMER IDENTIFICATION
# =====================================================

elif page == "Customer Identification":

    selected_cluster = st.selectbox(
        "Select Cluster",
        working_df[
            "Cluster_Name"
        ].unique()
    )

    result = working_df[
        working_df[
            "Cluster_Name"
        ] == selected_cluster
    ]

    cols = [
        c for c in [
            "user_id",
            "Cluster_Name"
        ]
        if c in result.columns
    ]

    st.dataframe(
        result[cols]
    )

# =====================================================
# PCA
# =====================================================

elif page == "PCA Visualization":

    fig, ax = plt.subplots(
        figsize=(10,6)
    )

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster_Name",
        palette="Set2"
    )

    st.pyplot(fig)

# =====================================================
# CLUSTER INSIGHTS
# =====================================================

elif page == "Cluster Insights":

    profile = (
        working_df
        .groupby("Cluster_Name")
        [feature_cols]
        .mean()
    )

    fig, ax = plt.subplots(
        figsize=(12,6)
    )

    sns.heatmap(
        profile,
        cmap="coolwarm",
        annot=True
    )

    st.pyplot(fig)

# =====================================================
# METRICS
# =====================================================

elif page == "Performance Metrics":

    sil = silhouette_score(
        X_scaled,
        clusters
    )

    db = davies_bouldin_score(
        X_scaled,
        clusters
    )

    c1,c2 = st.columns(2)

    c1.metric(
        "Silhouette Score",
        round(sil,3)
    )

    c2.metric(
        "Davies Bouldin",
        round(db,3)
    )

# =====================================================
# BUSINESS
# =====================================================

elif page == "Business Recommendations":

    st.success("""
High Engagement
• Loyalty Programs
• Premium Plans
• Referral Campaigns

Moderate Engagement
• Personalized Content
• Product Recommendations

Low Engagement
• Re-engagement Strategies
• Discounts

High Churn Risk
• Retention Campaigns
• Support Outreach
• Win-back Incentives
""")

# =====================================================
# EXPORT
# =====================================================

elif page == "Export Results":

    csv = working_df.to_csv(
        index=False
    )

    st.download_button(
        "Download Clustered Dataset",
        csv,
        "clustered_users.csv",
        "text/csv"
    )