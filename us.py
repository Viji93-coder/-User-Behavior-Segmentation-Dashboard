import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
    DBSCAN,
    Birch
)

from scipy.cluster.hierarchy import (
    dendrogram,
    linkage
)

import time
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA

# ======================================
# PAGE CONFIG
# ======================================

st.set_page_config(
    page_title="User Segmentation Dashboard",
    layout="wide"
)

st.title("📱 User Behavior Segmentation")

st.markdown("""
<style>
div.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 50px;
    font-weight: bold;
    margin-bottom: 5px;
}
</style>
""", unsafe_allow_html=True)

# ======================================
# LOAD DATA
# ======================================

@st.cache_data
def load_data():
    return pd.read_csv(r"C:\Users\User\Downloads\app_user_behavior_dataset.csv")

df = load_data()

# ======================================
# PREPROCESSING
# ======================================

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

    # Missing values

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())

    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Encoding

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

    return df


working_df = preprocess_data(df)

# ======================================
# FEATURE SELECTION
# ======================================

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

# ======================================
# SCALING
# ======================================

@st.cache_resource
def scale_features(X):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler


X_scaled, scaler = scale_features(X)

# ======================================
# CLUSTERING
# ======================================

@st.cache_resource
def perform_clustering(X_scaled, algorithm):

    start_time = time.time()

    if algorithm == "K-Means":

        model = KMeans(
            n_clusters=4,
            random_state=42,
            n_init=10
        )

    elif algorithm == "Hierarchical":

        model = AgglomerativeClustering(
            n_clusters=4,
            linkage="ward"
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
        time.time()-start_time,
        3
    )

    return model, clusters, runtime

model, clusters, runtime = perform_clustering(
    X_scaled,
    algorithm
)
working_df["Cluster"] = clusters

cluster_names = {}

labels = [
    "High Engagement",
    "Moderate Engagement",
    "Low Engagement",
    "High Churn Risk"
]

for i, cluster_id in enumerate(
        cluster_avg.index
):
    if i < len(labels):
        cluster_names[
            cluster_id
        ] = labels[i]

working_df["Cluster_Name"] = (
    working_df["Cluster"]
    .map(
        cluster_names
    )
)

# ======================================
# PCA
# ======================================

@st.cache_resource
def perform_pca(X_scaled):

    pca = PCA(n_components=2)

    pca_data = pca.fit_transform(X_scaled)

    return pca, pca_data


pca, pca_data = perform_pca(X_scaled)

pca_df = pd.DataFrame(
    pca_data,
    columns=["PC1", "PC2"]
)

pca_df["Cluster"] = clusters

# ======================================
# SIDEBAR
# ======================================

# ======================================
# SIDEBAR RADIO MENU
# ======================================

st.sidebar.title("📋 Navigation")

page = st.sidebar.radio(
    "Select Page",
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
        "Performance Metrics",
        "Business Recommendations"
    ]
)

# ======================================
# INTRODUCTION
# ======================================

if page == "Introduction":

    st.header("Project Overview")

    st.markdown("""
    ### Objective

    Segment users based on:

    - User activity
    - Engagement
    - Session behavior
    - Churn risk

    ### Benefits

    - Improved retention
    - Personalized marketing
    - Better user engagement
    - Churn prevention
    """)

# ======================================
# DATASET
# ======================================

elif page == "Dataset Explorer":

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Shape")
    st.write(df.shape)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    st.subheader("Statistics")
    st.dataframe(df.describe())

# ======================================
# USER OVERVIEW
# ======================================

elif page == "User Overview":

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Users",
        len(df)
    )

    c2.metric(
        "Avg Sessions",
        round(df["sessions_per_week"].mean(), 2)
    )

    c3.metric(
        "Engagement Score",
        round(df["engagement_score"].mean(), 2)
    )

    c4.metric(
        "Churn Risk",
        round(df["churn_risk_score"].mean(), 2)
    )

elif page == "Algorithm Comparison":

    st.header(
        "Algorithm Comparison"
    )

    results = []

    km = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    km_clusters = km.fit_predict(
        X_scaled
    )

    results.append({
        "Algorithm":"KMeans",
        "Silhouette":
            silhouette_score(
                X_scaled,
                km_clusters
            ),
        "Davies_Bouldin":
            davies_bouldin_score(
                X_scaled,
                km_clusters
            )
    })

    hc = AgglomerativeClustering(
        n_clusters=4
    )

    hc_clusters = hc.fit_predict(
        X_scaled
    )

    results.append({
        "Algorithm":"Hierarchical",
        "Silhouette":
            silhouette_score(
                X_scaled,
                hc_clusters
            ),
        "Davies_Bouldin":
            davies_bouldin_score(
                X_scaled,
                hc_clusters
            )
    })

    birch = Birch(
        n_clusters=4
    )

    b_clusters = birch.fit_predict(
        X_scaled
    )

    results.append({
        "Algorithm":"BIRCH",
        "Silhouette":
            silhouette_score(
                X_scaled,
                b_clusters
            ),
        "Davies_Bouldin":
            davies_bouldin_score(
                X_scaled,
                b_clusters
            )
    })
    results_df = pd.DataFrame(
        results
    )

    st.dataframe(
        results_df,
        use_container_width=True
    )

#   ALGORITHM SELECTOR

    st.sidebar.subheader(
        "Clustering Settings"
    )

    algorithm = st.sidebar.selectbox(
        "Select Algorithm",
        [
            "K-Means",
            "Hierarchical",
            "BIRCH",
            "DBSCAN"
        ]
    )
elif page == "Dendrogram":

    st.header(
        "Hierarchical Clustering"
    )

    linkage_matrix = linkage(
        X_scaled,
        method="ward"
    )

    fig, ax = plt.subplots(
        figsize=(15,6)
    )

    dendrogram(
        linkage_matrix,
        truncate_mode="level",
        p=5
    )

    plt.title(
        "Hierarchical Tree"
    )

    st.pyplot(fig)

elif page == "Performance Metrics":

    st.header(
        "Model Performance"
    )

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

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Silhouette",
            round(sil,3)
        )

        c2.metric(
            "Davies-Bouldin",
            round(db,3)
        )

        c3.metric(
            "Runtime (sec)",
            runtime
        )

    else:

        st.warning(
            "Metrics unavailable due to single cluster."
        )
# ======================================
# CLUSTER ANALYSIS
# ======================================

elif page == "Cluster Analysis":

    st.subheader("Cluster Distribution")

    fig, ax = plt.subplots(figsize=(8,4))

    sns.countplot(
        data=working_df,
        x="Cluster_Name",
        palette="Set2",
        ax=ax
    )

    plt.xticks(rotation=20)

    st.pyplot(fig)

# ======================================
# CLUSTER PROFILES
# ======================================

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

# ======================================
# PCA VISUALIZATION
# ======================================

elif page == "PCA Visualization":

    fig, ax = plt.subplots(figsize=(8,6))

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="Cluster",
        palette="Set2",
        ax=ax
    )

    st.pyplot(fig)

# ======================================
# cluster comparison
# ======================================


elif page == "Cluster Comparison":

    st.header("📊 Cluster Comparison")

    comparison = (
        working_df
        .groupby("Cluster_Name")[feature_cols]
        .mean()
        .round(2)
    )

    st.subheader("Average Metrics by Cluster")

    st.dataframe(
        comparison,
        use_container_width=True
    )

# ======================================
# PERFORMANCE METRICS
# ======================================

elif page == "Performance Metrics":

    silhouette = silhouette_score(
        X_scaled,
        clusters
    )

    db_score = davies_bouldin_score(
        X_scaled,
        clusters
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Silhouette Score",
        round(silhouette, 3)
    )

    c2.metric(
        "Davies-Bouldin Score",
        round(db_score, 3)
    )

# ======================================
# BUSINESS RECOMMENDATIONS
# ======================================

elif page == "Business Recommendations":

    st.subheader("Recommendations")

    st.success("""
    High Engagement
    • Loyalty programs
    • Referral rewards
    • Premium subscriptions

    Moderate Engagement
    • Personalized content
    • Feature promotion campaigns

    Low Engagement
    • Re-engagement notifications
    • Discounts and offers

    High Churn Risk
    • Retention campaigns
    • Customer support outreach
    • Personalized incentives
    """)