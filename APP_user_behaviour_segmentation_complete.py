import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    Birch,
    DBSCAN
)
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)
from sklearn.decomposition import PCA

from scipy.cluster.hierarchy import (
    dendrogram,
    linkage
)
import plotly.express as px

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="User Segmentation Dashboard",
    layout="wide"
)

st.title("📱 User Behavior Segmentation Dashboard")

# ==================================================
# FILE LOAD
# ==================================================

df = pd.read_csv(
    r"C:\Users\User\Downloads\app_user_behavior_dataset.csv"
)

# ==================================================
# PREPROCESSING
# ==================================================

@st.cache_data
def preprocess_data(data):

    df = data.copy()

    cat_cols = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    if "user_id" in cat_cols:
        cat_cols.remove("user_id")

    num_cols = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    for col in num_cols:
        df[col] = df[col].fillna(
            df[col].median()
        )

    for col in cat_cols:
        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(
            df[col].astype(str)
        )

    return df

@st.cache_data
def algorithm_comparison(X_scaled):

    results = []

    algorithms = {
        "K-Means": KMeans(
            n_clusters=4,
            random_state=42,
            n_init=10
        ),
        "BIRCH": Birch(
            n_clusters=4
        ),
        "DBSCAN": DBSCAN(
            eps=1.5,
            min_samples=5
        )
    }

    for algo_name, algo_model in algorithms.items():

        start_time = time.time()

        labels = algo_model.fit_predict(X_scaled)

        runtime_alg = round(time.time() - start_time, 3)

        unique_clusters = len(set(labels))

        if -1 in labels:
            unique_clusters -= 1

        if unique_clusters > 1:

            sil = silhouette_score(
                X_scaled,
                labels,
                sample_size=min(5000, len(X_scaled)),
                random_state=42
            )

            db = davies_bouldin_score(
                X_scaled,
                labels
            )

        else:
            sil = np.nan
            db = np.nan

        results.append({
            "Algorithm": algo_name,
            "Clusters": unique_clusters,
            "Silhouette": round(sil, 4) if pd.notna(sil) else np.nan,
            "Davies_Bouldin": round(db, 4) if pd.notna(db) else np.nan,
            "Runtime (sec)": runtime_alg
        })

    return pd.DataFrame(results)

working_df = preprocess_data(df)

# ==================================================
# FEATURES
# ==================================================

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
    col for col in feature_cols
    if col in working_df.columns
]

X = working_df[feature_cols]

# ==================================================
# SCALING
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ==================================================
# ALGORITHM SELECTOR
# ==================================================

algorithm = st.sidebar.selectbox(
    "Select Algorithm",
    [
        "K-Means",
        "Hierarchical",
        "BIRCH",
        "DBSCAN"
    ]
)

st.success(
    f"Selected Algorithm: {algorithm}"
)

# ==================================================
# CLUSTERING
# ==================================================

start = time.time()

if algorithm == "K-Means":

    model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

elif algorithm == "BIRCH":

    model = Birch(
        n_clusters=4
    )

elif algorithm == "DBSCAN":

    model = DBSCAN(
        eps=1.5,
        min_samples=5
    )

clusters = model.fit_predict(X_scaled)

runtime = round(
    time.time() - start,
    3
)

working_df["Cluster"] = clusters


# ==================================================
# DYNAMIC CLUSTER NAMES
# ==================================================

if "engagement_score" in working_df.columns:

    cluster_avg = (
        working_df[
            working_df["Cluster"] != -1
        ]
        .groupby("Cluster")["engagement_score"]
        .mean()
        .sort_values(ascending=False)
    )

    labels = [
        "High Engagement",
        "Moderate Engagement",
        "Low Engagement",
        "High Churn Risk"
    ]

    cluster_names = {}

    for i, cluster_id in enumerate(cluster_avg.index):

        if i < len(labels):

            cluster_names[cluster_id] = labels[i]

        else:

            cluster_names[cluster_id] = (
                f"Cluster {cluster_id}"
            )

    working_df["Cluster_Name"] = (
        working_df["Cluster"]
        .map(cluster_names)
        .fillna("Noise")
    )

else:

    working_df["Cluster_Name"] = (
        working_df["Cluster"]
        .astype(str)
    )

    st.warning(
        "engagement_score column not found. "
        "Default cluster labels applied."
    )


# Debug Information

st.sidebar.write(
    "No. of Clusters:",
    len(set(clusters))
)

st.sidebar.write(
    "Runtime:",
    runtime,
    "sec"
)

# ==================================================
# PCA
# ==================================================

pca = PCA(
    n_components=2,
    random_state=42
)

pca_data = pca.fit_transform(
    X_scaled
)

pca_df = pd.DataFrame(
    pca_data,
    columns=["PC1", "PC2"]
)

pca_df["Cluster"] = clusters

# Cluster Name சேர்க்க
pca_df["Cluster_Name"] = (
    working_df["Cluster_Name"]
)

# Explained Variance
st.sidebar.write(
    "PCA Variance:",
    round(
        pca.explained_variance_ratio_.sum() * 100,
        2
    ),
    "%"
)

# ==================================================
# SIDEBAR MENU
# ==================================================

page = st.sidebar.radio(
    "Navigation",
    [

        "Introduction",
        "Dataset Explorer",
        "User Overview",
        "Algorithm Comparison",
        "Dendrogram",
        "Cluster Analysis",
        "Cluster Profiles",
        "Cluster Comparison",
        "PCA Visualization",
        "User Search",
        "Performance Metrics",
        "Business Recommendations"
    ]
)

# ==================================================
# INTRODUCTION
# ==================================================
st.sidebar.write(
    "Feature Shape:",
    X_scaled.shape
)

if page == "Introduction":

    st.header(
        "Project Overview"
    )

    st.write(
        """
        User segmentation using multiple
        clustering algorithms to identify
        engagement patterns and churn-risk users.
        """
    )

# ==================================================
# DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.dataframe(
        df.head()
    )

    st.write(
        "Shape:",
        df.shape
    )

    st.subheader(
        "Missing Values"
    )

    st.write(
        df.isnull().sum()
    )

    st.subheader(
        "Statistics"
    )

    st.dataframe(
        df.describe()
    )

# ==================================================
# USER OVERVIEW
# ==================================================

elif page == "User Overview":

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Users",
        len(df)
    )

    c2.metric(
        "Avg Sessions",
        round(
            df["sessions_per_week"].mean(),
            2
        )
    )

    c3.metric(
        "Engagement Score",
        round(
            df["engagement_score"].mean(),
            2
        )
    )

    c4.metric(
        "Churn Risk",
        round(
            df["churn_risk_score"].mean(),
            2
        )
    )

# ==================================================
# ALGORITHM COMPARISON
# ==================================================

elif page == "Algorithm Comparison":

    st.header("Algorithm Comparison")

    results_df = algorithm_comparison(X_scaled)

    st.dataframe(
        results_df,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.bar(
            results_df,
            x="Algorithm",
            y="Silhouette",
            color="Algorithm",
            title="Silhouette Score Comparison"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig2 = px.bar(
            results_df,
            x="Algorithm",
            y="Runtime (sec)",
            color="Algorithm",
            title="Runtime Comparison"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

    fig3, ax = plt.subplots(figsize=(10, 5))

    results_df.set_index("Algorithm")[
        ["Silhouette", "Davies_Bouldin"]
    ].plot(
        kind="bar",
        ax=ax
    )

    st.pyplot(fig3)
    
#------------------------------------------
#Cluster Profiles
#------------------------------------------

elif page == "Cluster Profiles":

    st.write(
            "Feature Shape:",
            X_scaled.shape
        )

    st.write(
        "Feature Columns:",
        feature_cols
    )

    profile = (
        working_df
        .groupby("Cluster_Name")
        [[
            "sessions_per_week",
            "daily_active_minutes",
            "engagement_score",
            "churn_risk_score"
        ]]
        .mean()
    )

    st.dataframe(profile)

    st.bar_chart(profile)
#------------------------------------
#Executive Summary
#------------------------------------
elif page == "Executive Summary":

    st.header(
        "Executive Dashboard"
    )

    c1,c2,c3,c4 = st.columns(4)

    c1.metric(
        "Users",
        len(df)
    )

    c2.metric(
        "Clusters",
        len(set(clusters))
    )

    c3.metric(
        "Engagement",
        round(
            working_df[
                "engagement_score"
            ].mean(),
            2
        )
    )

    c4.metric(
        "Churn Risk",
        round(
            working_df[
                "churn_risk_score"
            ].mean(),
            2
        )
    )

    st.bar_chart(
        working_df[
            "Cluster_Name"
        ].value_counts()
    )
#---------------------------------------
#Dendogram
#--------------------------------------

elif page == "Dendrogram":

    st.subheader("Hierarchical Clustering Dendrogram")

    sample_data = X_scaled

    if len(sample_data) > 500:
        sample_data = sample_data[:500]

    linked = linkage(
        sample_data,
        method="ward"
    )

    fig, ax = plt.subplots(
        figsize=(14,6)
    )

    dendrogram(
        linked,
        truncate_mode="level",
        p=5,
        ax=ax
    )

    plt.title(
        "Dendrogram"
    )

    st.pyplot(fig)
#----------------------------------
#Cluster Analysis
#----------------------------------
elif page == "Cluster Analysis":

    st.subheader(
        "Cluster Distribution"
    )

    cluster_counts = (
        working_df["Cluster_Name"]
        .value_counts()
    )

    fig, ax = plt.subplots(
        figsize=(8,5)
    )

    sns.barplot(
        x=cluster_counts.index,
        y=cluster_counts.values,
        palette="Set2",
        ax=ax
    )

    plt.xticks(rotation=20)

    st.pyplot(fig)

    st.dataframe(
        cluster_counts.reset_index()
    )

# ==================================================
# CLUSTER COMPARISON
# ==================================================

elif page == "Cluster Comparison":

    comparison = (

        working_df
        .groupby(
            "Cluster_Name"
        )[feature_cols]
        .mean()
        .round(2)
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

    fig, ax = plt.subplots(
        figsize=(14,8)
    )

    sns.heatmap(
        comparison,
        annot=True,
        cmap="coolwarm",
        fmt=".1f"
    )

    st.pyplot(fig)

# ==================================================
# PCA
# ==================================================

elif page == "PCA Visualization":

    fig, ax = plt.subplots(
        figsize=(8,6)
    )

    sns.scatterplot(

        data=pca_df,
        x="PC1",
        y="PC2",
        hue=pca_df[
            "Cluster"
        ].astype(str),
        palette="Set2",
        ax=ax
    )

    st.pyplot(fig)

# ==================================================
# USER SEARCH
# ==================================================

elif page == "User Search":

    if "user_id" not in df.columns:

        st.warning(
            "user_id column not found."
        )

    else:

        user_id = st.text_input(
            "Enter User ID"
        )

        if user_id:

            result = df[
                df["user_id"]
                .astype(str)
                == user_id
            ]

            st.dataframe(result)

# ==================================================
# PERFORMANCE
# ==================================================

elif page == "Performance Metrics":

    unique_clusters = len(
        set(clusters)
    )

    if unique_clusters > 1:

        sil = silhouette_score(
            X_scaled,
            clusters
        )

        db = davies_bouldin_score(
            X_scaled,
            clusters
        )

        c1,c2,c3 = st.columns(3)

        c1.metric(
            "Silhouette",
            round(sil,3)
        )

        c2.metric(
            "Davies-Bouldin",
            round(db,3)
        )

        c3.metric(
            "Runtime",
            runtime
        )

# ==================================================
# RECOMMENDATIONS
# ==================================================

elif page == "Business Recommendations":

    st.success(
        """
        High Engagement
        • Loyalty Program
        • Premium Upsell

        Moderate Engagement
        • Personalized Content

        Low Engagement
        • Re-engagement Campaigns

        High Churn Risk
        • Retention Programs
        • Special Offers
        """
    )

