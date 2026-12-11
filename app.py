import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from scipy.stats import mannwhitneyu
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)

st.set_page_config(page_title="Mall Customer Segmentation", layout="wide")
fitur = ["Age", "Income", "Spending"]

@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df = df.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Spending"})
    df["Age_group"] = pd.cut(df["Age"], bins=[17, 25, 35, 50, 100], labels=["18-25", "26-35", "36-50", ">50"])
    df["Income_group"] = pd.cut(df["Income"], bins=[0, 40, 70, 200], labels=["Low", "Mid", "High"])
    df["Spending_group"] = pd.cut(df["Spending"], bins=[0, 40, 60, 100], labels=["Low", "Mid", "High"])
    return df

@st.cache_data
def build_scenarios(df):
    x1 = pd.DataFrame(
        StandardScaler().fit_transform(df[["Age", "Income", "Spending"]]),
        columns=["Age", "Income", "Spending"],
        index=df.index,
    )
    x2 = df[["Age", "Income", "Spending", "Gender"]].copy()
    x2["Gender"] = x2["Gender"].map({"Female": 0, "Male": 1})
    x2 = pd.DataFrame(StandardScaler().fit_transform(x2), columns=x2.columns, index=df.index)
    x3 = pd.get_dummies(df[["Age_group", "Income_group", "Spending_group", "Gender"]], dtype=int)
    x4 = pd.DataFrame(
        StandardScaler().fit_transform(df[["Income", "Spending"]]),
        columns=["Income", "Spending"],
        index=df.index,
    )
    return {"S1": x1, "S2": x2, "S3": x3, "S4": x4}

@st.cache_data
def kmeans_grid(_scenarios, k_min, k_max):
    rows = []
    for nama, x in _scenarios.items():
        for k in range(k_min, k_max + 1):
            m = KMeans(n_clusters=k, n_init=10, random_state=42)
            lab = m.fit_predict(x)
            rows.append({
                "Scenario": nama,
                "K": k,
                "Inertia": m.inertia_,
                "Silhouette": silhouette_score(x, lab),
                "Davies-Bouldin": davies_bouldin_score(x, lab),
                "Calinski-Harabasz": calinski_harabasz_score(x, lab)
            })
    return pd.DataFrame(rows)

def metrik(x, label):
    return {
        "Silhouette": round(silhouette_score(x, label), 3),
        "Davies-Bouldin": round(davies_bouldin_score(x, label), 3),
        "Calinski-Harabasz": round(calinski_harabasz_score(x, label), 3)
    }

def scatter_cluster(df, column, title, centroid=False):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="Income", y="Spending", hue=column, palette="tab10", ax=ax)
    if centroid:
        c = df[df[column] != -1].groupby(column)[["Income", "Spending"]].mean()
        ax.scatter(c["Income"], c["Spending"], c="black", marker="X", s=200, label="Centroid")
    ax.set_title(title)
    ax.legend(title=column, bbox_to_anchor=(1.02, 1), loc="upper left")
    return fig

# Sidebar
st.sidebar.title("Mall Customer Segmentation")
upload = st.sidebar.file_uploader("Upload Mall_Customers.csv", type="csv")
source = upload if upload is not None else "Mall_Customers.csv"

try:
    df = load_data(source)
except FileNotFoundError:
    st.error(
        "File Mall_Customers.csv not found. "
        "Please upload the file through the sidebar."
    )
    st.stop()

scenarios = build_scenarios(df)

page = st.sidebar.radio(
    "Navigation",
    [
        "1. Data & EDA",
        "2. Feature Engineering",
        "3. K-Means",
        "4. Hierarchical Clustering",
        "5. DBSCAN",
        "6. Model Comparison",
    ],
)

st.sidebar.caption("DMV B Final Project — Kayla, Tazkira, Rameyza")

st.title("Customer Segmentation — Mall Customers")


# PAGE 1: DATA & EDA
if page.startswith("1"):
    st.header("Data & Exploratory Data Analysis")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", len(df))
    c2.metric("Missing Values", int(df.isna().sum().sum()))
    c3.metric("Duplicates", int(df.duplicated().sum()))
    c4.metric("Number of Features", df.shape[1])

    st.subheader("Data Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(df[fitur].describe().round(2), use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Skewness & Kurtosis**")
        st.dataframe(
            pd.DataFrame({
                "Skewness": df[fitur].skew(),
                "Kurtosis": df[fitur].kurtosis()
            }).round(2)
        )

    with col_b:
        st.markdown("**Outliers (IQR Method)**")
        out = []

        for k in fitur:
            q1, q3 = df[k].quantile([0.25, 0.75])
            iqr = q3 - q1
            bb = q1 - 1.5 * iqr
            ba = q3 + 1.5 * iqr

            out.append({
                "Feature": k,
                "Outliers": int(((df[k] < bb) | (df[k] > ba)).sum()),
                "Lower Bound": round(bb, 1),
                "Upper Bound": round(ba, 1)
            })

        st.dataframe(pd.DataFrame(out), hide_index=True)

    st.subheader("Feature Distributions")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, k in zip(axes, fitur):
        sns.histplot(df[k], kde=True, ax=ax)
        ax.set_title(f"{k} Distribution")

    plt.tight_layout()
    st.pyplot(fig)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Count by Gender")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.countplot(data=df, x="Gender", ax=ax)
        st.pyplot(fig)

    with col2:
        st.subheader("Feature Correlation")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(df[fitur].corr(), annot=True, cmap="coolwarm", ax=ax)
        st.pyplot(fig)

    st.subheader("Income vs Spending")
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Income",
        y="Spending",
        hue="Gender",
        ax=ax
    )
    st.pyplot(fig)

    st.subheader("Average Values by Group")

    t1, t2 = st.tabs(["By Gender", "By Age Group"])

    with t1:
        st.dataframe(
            df.groupby("Gender")[fitur]
            .agg(["mean", "median"])
            .round(2),
            use_container_width=True
        )

    with t2:
        st.dataframe(
            df.groupby("Age_group", observed=True)[fitur]
            .mean()
            .round(2),
            use_container_width=True
        )

    st.subheader("Mann-Whitney Test: Does Gender Differentiate Customers?")

    male = df[df["Gender"] == "Male"]
    female = df[df["Gender"] == "Female"]

    hasil = []

    for k in fitur:
        p = mannwhitneyu(male[k], female[k]).pvalue

        hasil.append({
            "Feature": k,
            "p-value": round(p, 3),
            "Conclusion": (
                "Significantly Different"
                if p < 0.05
                else "Not Significantly Different"
            )
        })

    st.dataframe(pd.DataFrame(hasil), hide_index=True)

    st.caption(
        "The p-value is greater than 0.05 for all features, "
        "indicating that gender does not significantly differentiate customers."
    )


# PAGE 2: FEATURE ENGINEERING
elif page.startswith("2"):
    st.header("Feature Engineering - 4 Scenarios")

    st.markdown(
        """
| Scenario | Features | Description |
|---|---|---|
| **S1** | Age, Income, Spending | Numerical features, standardized |
| **S2** | S1 + Gender | Gender encoded as 0/1, then standardized |
| **S3** | Age_group, Income_group, Spending_group, Gender | Categorical features, one-hot encoded |
| **S4** | Income, Spending | Two main features, standardized |
"""
    )

    pilih = st.selectbox(
        "Select a scenario to preview",
        list(scenarios.keys()),
        index=3
    )

    st.write("Shape:", scenarios[pilih].shape)
    st.dataframe(scenarios[pilih].head(), use_container_width=True)

    st.subheader("Groups for Customer Profiling")

    st.dataframe(
        df[
            [
                "Age",
                "Age_group",
                "Income",
                "Income_group",
                "Spending",
                "Spending_group",
            ]
        ],
        use_container_width=True
    )

# PAGE 3: K-MEANS CLUSTERING
elif page.startswith("3"):
    st.header("K-Means Clustering")

    k_min, k_max = st.sidebar.slider(
        "K Range", 2, 12, (2, 10)
    )

    hasil = kmeans_grid(scenarios, k_min, k_max)

    st.subheader("Best k per Scenario (Highest Silhouette Score)")

    terbaik = hasil.loc[
        hasil.groupby("Scenario")["Silhouette"].idxmax()
    ]

    st.dataframe(
        terbaik.round(3),
        hide_index=True,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Elbow Method (Inertia)**")

        fig, ax = plt.subplots(figsize=(6, 4))

        for nama in scenarios:
            d = hasil[hasil["Scenario"] == nama]
            ax.plot(d["K"], d["Inertia"], marker="o", label=nama)

        ax.set_xlabel("Number of Clusters (K)")
        ax.set_ylabel("Inertia")
        ax.legend()
        st.pyplot(fig)

    with col2:
        st.markdown("**Silhouette Score**")

        fig, ax = plt.subplots(figsize=(6, 4))

        for nama in scenarios:
            d = hasil[hasil["Scenario"] == nama]
            ax.plot(d["K"], d["Silhouette"], marker="o", label=nama)

        ax.set_xlabel("Number of Clusters (K)")
        ax.set_ylabel("Silhouette Score")
        ax.legend()
        st.pyplot(fig)

    with st.expander("Complete Results for All Scenarios and K Values"):
        st.dataframe(
            hasil.round(3),
            hide_index=True,
            use_container_width=True
        )

    st.subheader("Final Model")

    c1, c2 = st.columns(2)

    skenario_pilih = c1.selectbox(
        "Select a scenario",
        list(scenarios.keys()),
        index=3
    )

    k_final = c2.slider(
        "Number of Clusters (k)", 2, 12, 5
    )

    xp = scenarios[skenario_pilih]

    model = KMeans(
        n_clusters=k_final,
        n_init=10,
        random_state=42
    )

    df_km = df.copy()
    df_km["Cluster"] = model.fit_predict(xp)

    m = metrik(xp, df_km["Cluster"])

    a, b, c = st.columns(3)
    a.metric("Silhouette", m["Silhouette"])
    b.metric("Davies-Bouldin", m["Davies-Bouldin"])
    c.metric("Calinski-Harabasz", m["Calinski-Harabasz"])

    col1, col2 = st.columns([3, 2])

    with col1:
        st.pyplot(
            scatter_cluster(
                df_km,
                "Cluster",
                f"K-Means (k={k_final})",
                True
            )
        )

    with col2:
        profil = df_km.groupby("Cluster")[fitur].mean().round(1)
        profil["Count"] = df_km["Cluster"].value_counts().sort_index()

        st.markdown("**Cluster Profiles**")
        st.dataframe(profil, use_container_width=True)

    st.download_button(
        "Download Clustering Result (CSV)",
        df_km.to_csv(index=False).encode("utf-8"),
        "kmeans_result.csv",
        "text/csv",
    )


# PAGE 4: HIERARCHICAL CLUSTERING
elif page.startswith("4"):
    st.header("Hierarchical Clustering")

    x4 = scenarios["S4"]

    p = st.sidebar.slider(
        "Number of Dendrogram Leaves (Truncate)",
        5, 40, 20
    )

    garis = st.sidebar.slider(
        "Dendrogram Cut-off Height",
        1.0, 20.0, 7.0, 0.5
    )

    Z = linkage(x4, method="ward")

    fig, ax = plt.subplots(figsize=(10, 5))

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=p,
        leaf_rotation=90,
        ax=ax
    )

    ax.axhline(y=garis, color="r", linestyle="--")
    ax.set_title("Dendrogram (Ward)")
    ax.set_xlabel("Clusters")
    ax.set_ylabel("Distance")

    st.pyplot(fig)

    n_cl = st.slider("Number of Clusters", 2, 10, 5)

    hc = AgglomerativeClustering(
        n_clusters=n_cl,
        linkage="ward"
    )

    df_hc = df.copy()
    df_hc["Cluster_Hierarchical"] = hc.fit_predict(x4)

    m = metrik(x4, df_hc["Cluster_Hierarchical"])

    a, b, c = st.columns(3)
    a.metric("Silhouette Score", m["Silhouette"])
    b.metric("Davies-Bouldin Index", m["Davies-Bouldin"])
    c.metric("Calinski-Harabasz Index", m["Calinski-Harabasz"])

    col1, col2 = st.columns([3, 2])

    with col1:
        st.pyplot(
            scatter_cluster(
                df_hc,
                "Cluster_Hierarchical",
                "Hierarchical Clustering"
            )
        )

    with col2:
        profil = df_hc.groupby("Cluster_Hierarchical")[fitur].mean().round(1)
        profil["Count"] = (
            df_hc["Cluster_Hierarchical"].value_counts().sort_index()
        )

        st.markdown("**Cluster Profiles**")
        st.dataframe(profil, use_container_width=True)

# PAGE 5: DBSCAN CLUSTERING
elif page.startswith("5"):
    st.header("DBSCAN Clustering")

    x4 = scenarios["S4"]

    st.subheader("K-Distance Plot")

    ms_list = st.multiselect(
        "Select min_samples values to display",
        list(range(3, 11)),
        [4, 5, 7]
    )

    if ms_list:
        fig, axes = plt.subplots(
            1,
            len(ms_list),
            figsize=(4.5 * len(ms_list), 3.5),
            sharey=True
        )

        axes = np.atleast_1d(axes)

        for ax, ms in zip(axes, ms_list):
            nn = NearestNeighbors(n_neighbors=ms).fit(x4)
            jarak, _ = nn.kneighbors(x4)

            ax.plot(np.sort(jarak[:, -1]))
            ax.set_title(f"min_samples = {ms}")
            ax.set_xlabel("Data Points")

        axes[0].set_ylabel("K-Distance")
        plt.tight_layout()
        st.pyplot(fig)

    st.subheader("Grid Search: eps & min_samples")

    if st.button("Run Grid Search"):
        rows = []

        for eps in np.arange(0.2, 0.8, 0.05):
            for ms in range(3, 9):
                lab = DBSCAN(
                    eps=eps,
                    min_samples=ms
                ).fit_predict(x4)

                mask = lab != -1
                n_cl = len(set(lab[mask]))

                if n_cl >= 2 and mask.sum() > 50:
                    rows.append({
                        "eps": round(eps, 2),
                        "min_samples": ms,
                        "Clusters": n_cl,
                        "Noise": int((~mask).sum()),
                        "Silhouette": silhouette_score(
                            x4[mask],
                            lab[mask]
                        ),
                    })

        if rows:
            res = pd.DataFrame(rows).sort_values(
                "Silhouette",
                ascending=False
            )

            st.dataframe(
                res.head(10).round(3),
                hide_index=True
            )
        else:
            st.warning("No valid parameter combinations found.")

    st.subheader("DBSCAN Model")

    c1, c2 = st.columns(2)

    eps = c1.slider(
        "Epsilon (eps)", 0.1, 1.0, 0.3, 0.05
    )

    ms = c2.slider(
        "Minimum Samples", 3, 12, 7
    )

    df_db = df.copy()

    df_db["Cluster_DB"] = DBSCAN(
        eps=eps,
        min_samples=ms
    ).fit_predict(x4)

    mask = df_db["Cluster_DB"] != -1
    n_cl = df_db.loc[mask, "Cluster_DB"].nunique()

    a, b, c = st.columns(3)

    a.metric("Number of Clusters", n_cl)

    b.metric(
        "Noise Points",
        f"{(~mask).sum()} ({(~mask).mean():.0%})"
    )

    if n_cl >= 2:
        c.metric(
            "Silhouette Score (Without Noise)",
            round(
                silhouette_score(
                    x4[mask],
                    df_db.loc[mask, "Cluster_DB"]
                ),
                3
            )
        )
    else:
        c.metric("Silhouette Score (Without Noise)", "-")

        st.warning(
            "Fewer than 2 clusters were found. "
            "The Silhouette Score cannot be calculated."
        )

    col1, col2 = st.columns([3, 2])

    with col1:
        st.pyplot(
            scatter_cluster(
                df_db,
                "Cluster_DB",
                "DBSCAN (-1 = Noise)"
            )
        )

    with col2:
        profil = df_db.groupby("Cluster_DB")[fitur].mean().round(1)

        profil["Count"] = (
            df_db["Cluster_DB"].value_counts().sort_index()
        )

        st.markdown("**Cluster Profiles**")
        st.dataframe(profil, use_container_width=True)


# PAGE 6: MODEL COMPARISON
elif page.startswith("6"):
    st.header("Model Comparison (Scenario S4: Income + Spending)")

    x4 = scenarios["S4"]

    k = st.sidebar.slider(
        "k (K-Means & Hierarchical)", 2, 10, 5
    )

    eps = st.sidebar.slider(
        "eps (DBSCAN)", 0.1, 1.0, 0.3, 0.05
    )

    ms = st.sidebar.slider(
        "min_samples (DBSCAN)", 3, 12, 7
    )

    lab_km = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    ).fit_predict(x4)

    lab_hc = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    ).fit_predict(x4)

    lab_db = DBSCAN(
        eps=eps,
        min_samples=ms
    ).fit_predict(x4)

    mask = lab_db != -1

    rows = [
        {
            "Model": f"K-Means (k={k})",
            **metrik(x4, lab_km),
            "Noise": 0
        },
        {
            "Model": f"Hierarchical (k={k})",
            **metrik(x4, lab_hc),
            "Noise": 0
        },
    ]

    if len(set(lab_db[mask])) >= 2:
        rows.append({
            "Model": f"DBSCAN (eps={eps}, ms={ms})",
            **metrik(x4[mask], lab_db[mask]),
            "Noise": int((~mask).sum()),
        })

    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "DBSCAN metrics are calculated without noise points, "
        "so they are not directly comparable to K-Means "
        "and Hierarchical results."
    )

    d = df.copy()

    d["K-Means"] = lab_km
    d["Hierarchical"] = lab_hc
    d["DBSCAN"] = lab_db

    col1, col2, col3 = st.columns(3)

    for col, nama in zip(
        [col1, col2, col3],
        ["K-Means", "Hierarchical", "DBSCAN"]
    ):
        with col:
            st.pyplot(
                scatter_cluster(d, nama, nama)
            )
