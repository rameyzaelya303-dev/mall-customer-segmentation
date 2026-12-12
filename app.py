import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mc
import seaborn as sns
import streamlit as st

from scipy.stats import mannwhitneyu
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# =============================================================================
# COLOR PALETTE
# =============================================================================
BG_COLOR = "#FFFFFF"
NAVY = "#243447"
SIDEBAR_COLOR = "#F7F9FC"
PRIMARY = "#2563A6"
SECONDARY = "#477FAF"
TEXT_COLOR = "#263445"
MUTED = "#667085"
GRID_COLOR = "#E8EDF2"

FITUR = ["Age", "Income", "Spending"]

# Different colors for each numerical feature
C_FITUR = {
    "Age": "#2563A6",       # blue
    "Income": "#C56A16",    # burnt orange
    "Spending": "#16845B"   # green
}

# Consistent colors for cluster IDs across visualizations
CLUSTER_PALETTE = [
    "#2563A6",  # Blue
    "#C56A16",  # Orange
    "#16845B",  # Green
    "#7651A8",  # Purple
    "#C0445B",  # Rose
    "#9A7410",  # Gold
    "#087E8B",  # Teal
    "#985B3D",  # Brown
    "#586579"   # Slate
]

GENDER_PALETTE = {
    "Female": "#B64D78",
    "Male": "#2563A6"
}

# Soft scenario fills: each scenario stays visually distinct without
# turning the page into a block of saturated colors.
SCENARIO_PALETTE = {
    "S1": "#EAF2FB",  # pale blue
    "S2": "#F9EFE5",  # pale orange
    "S3": "#E9F4EF",  # pale green
    "S4": "#F0ECF8"   # pale purple
}

MODEL_PALETTE = {
    "K-Means": "#2563A6",
    "Hierarchical": "#16845B",
    "DBSCAN": "#C56A16"
}

# =============================================================================
# GLOBAL PLOT STYLE
# =============================================================================
sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#DCE3EB",
        "axes.labelcolor": TEXT_COLOR,
        "axes.titlecolor": NAVY,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID_COLOR,
        "grid.alpha": 0.7,
        "grid.linewidth": 0.7,
        "text.color": TEXT_COLOR,
        "font.family": "sans-serif"
    }
)

plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.titleweight"] = "semibold"
plt.rcParams["axes.titlesize"] = 11
plt.rcParams["axes.labelsize"] = 9
plt.rcParams["legend.frameon"] = False

# =============================================================================
# WEBSITE STYLING
# =============================================================================
st.markdown(
    """
    <style>
    /* Quiet, editorial layout: white canvas, restrained borders, no gradients. */
    :root {
        --ink: #263445;
        --muted: #667085;
        --line: #E6EAF0;
        --paper: #FFFFFF;
        --soft: #F8FAFC;
    }

    .stApp {
        background: var(--paper);
        color: var(--ink);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }

    [data-testid="stHeader"] { background: #FFFFFF; }
    [data-testid="stToolbar"] { right: 1rem; }

    .block-container {
        max-width: 1320px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #FBFCFD;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--ink); }
    [data-testid="stSidebar"] [data-baseweb="radio"] label {
        color: var(--ink);
        font-size: 0.92rem;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: var(--muted);
    }

    .banner {
        background: transparent;
        padding: 4px 0 20px 0;
        border-bottom: 1px solid var(--line);
        border-radius: 0;
        color: var(--ink);
        margin-bottom: 24px;
        box-shadow: none;
    }
    .banner h1 {
        margin: 0;
        font-size: 1.8rem;
        line-height: 1.25;
        font-weight: 650;
        letter-spacing: -0.035em;
        color: #202D3B;
    }
    .banner p {
        margin: 7px 0 0 0;
        color: var(--muted);
        font-size: 0.94rem;
    }

    h1, h2, h3, h4 {
        color: #202D3B;
        letter-spacing: -0.025em;
    }
    h2 { font-weight: 620; }
    h3 { font-weight: 600; }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        line-height: 1.62;
    }

    .kpi {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-top: 2px solid #2563A6;
        border-radius: 7px;
        padding: 12px 13px;
        text-align: left;
        margin-bottom: 8px;
        color: var(--ink);
    }
    .kpi .v {
        font-size: 1.42rem;
        font-weight: 650;
        line-height: 1.3;
        color: #202D3B;
    }
    .kpi .l { font-size: 0.8rem; color: var(--muted); }

    .scn {
        border-radius: 7px;
        padding: 14px;
        color: #263445;
        height: 100%;
        border: 1px solid #E1E6ED;
        box-shadow: none;
    }
    .scn h4 { margin: 0 0 8px 0; color: #263445; }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid var(--line);
        border-radius: 7px;
        padding: 10px 12px;
    }
    div[data-testid="stExpander"] {
        border-color: var(--line);
        border-radius: 7px;
    }
    div[data-testid="stAlert"] { border-radius: 7px; }
    hr { border-color: var(--line); }

    /* Keep charts visually contained and avoid oversized empty plot areas. */
    [data-testid="stImage"] img { max-width: 100%; }
    [data-testid="stPlotlyChart"] { border: 0; }

    button[kind="secondary"], .stDownloadButton button {
        border: 1px solid #D8DEE7;
        border-radius: 6px;
    }
    </style>

    <div class="banner">
        <h1>Customer Segmentation — Mall Customers</h1>
        <p>Segmenting mall customers based on age, income, and spending score</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def kpi(col, icon, label, value, color):
    """Display a compact KPI card."""
    col.markdown(
        f'<div class="kpi" style="border-top-color:{color}">'
        f'<div class="v">{value}</div>'
        f'<div class="l">{label}</div></div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# PERSONA / CLUSTER INTERPRETATION
# =============================================================================
PERSONA = {
    ("High", "High"): (
        "VIP Shopper", "💎", "#00b894",
        "Customers with high income and high spending activity. This is the most profitable segment for the mall.",
        "Offer premium loyalty programs, early access to new products, and personalized shopping services."
    ),
    ("High", "Mid"): (
        "Affluent Moderate", "🛍️", "#0984e3",
        "Customers with high income but moderate spending. There is still room to increase their spending.",
        "Offer product bundles and high-value products to encourage more spending."
    ),
    ("High", "Low"): (
        "Careful Saver", "🧐", "#6c5ce7",
        "Customers with high income but low spending. They represent significant untapped potential.",
        "Use exclusive campaigns, premium experiences, and personalized recommendations to encourage spending."
    ),
    ("Mid", "High"): (
        "Trendy Spender", "🛒", "#e17055",
        "Customers with moderate income but high spending activity.",
        "Offer seasonal promotions, 0% installment plans, and cashback programs to maintain loyalty."
    ),
    ("Mid", "Mid"): (
        "Everyday Shopper", "🙂", "#fdcb6e",
        "Customers with moderate income and spending levels. This segment is usually the largest group.",
        "Provide regular promotions, reward points, and family programs to increase visit frequency."
    ),
    ("Mid", "Low"): (
        "Selective Buyer", "🤔", "#a29bfe",
        "Customers with moderate income but low spending who tend to shop only for specific needs.",
        "Offer targeted vouchers and relevant product recommendations."
    ),
    ("Low", "High"): (
        "Enthusiastic Shopper", "🎉", "#fd79a8",
        "Customers with low income but high spending. They are often younger and more impulsive shoppers.",
        "Offer affordable discount tiers, flash sales, and community promotions. Encourage responsible spending."
    ),
    ("Low", "Mid"): (
        "Budget Regular", "👜", "#74b9ff",
        "Customers with low income and moderate spending who are generally price-sensitive.",
        "Offer budget-friendly packages and price promotions for everyday needs."
    ),
    ("Low", "Low"): (
        "Frugal Shopper", "🪙", "#b2bec3",
        "Customers with both low income and low spending. They are very careful with their money.",
        "Offer small-value vouchers, free coupons, and clearance promotions."
    ),
}


def level_income(x):
    return "Low" if x < 40 else ("Mid" if x < 70 else "High")


def level_spend(x):
    return "Low" if x < 40 else ("Mid" if x < 60 else "High")


def shade(color, f):
    return mc.to_hex(np.clip(np.array(mc.to_rgb(color)) * f, 0, 1))


def usia_text(a):
    return "young adults" if a < 30 else ("adults" if a < 45 else "middle-aged adults")


def build_info(df, col):
    """Generate names, icons, colors, and descriptions for each cluster."""
    info, used = {}, {}
    cluster_ids = sorted(df[col].unique())

    for rank, cid in enumerate(cluster_ids):
        sub = df[df[col] == cid]
        n = len(sub)

        if cid == -1:
            info[cid] = dict(
                name="Noise / Outlier",
                icon="⚠️",
                color="#586579",
                n=n,
                age=sub["Age"].mean(),
                inc=sub["Income"].mean(),
                sp=sub["Spending"].mean(),
                desc="Customers who do not belong to any dense cluster and have unique or scattered behavior.",
                tip="Review this group separately, as they may represent special or niche customers.",
                noise=True
            )
            continue

        age = sub["Age"].mean()
        inc = sub["Income"].mean()
        sp = sub["Spending"].mean()

        name, icon, _, desc, tip = PERSONA[
            (level_income(inc), level_spend(sp))
        ]

        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name} #{used[name]}"

        # Cluster colors are assigned consistently by cluster ID order.
        color = CLUSTER_PALETTE[rank % len(CLUSTER_PALETTE)]

        info[cid] = dict(
            name=name,
            icon=icon,
            color=color,
            n=n,
            age=age,
            inc=inc,
            sp=sp,
            desc=f"{desc} The average customer age is {age:.0f} years ({usia_text(age)}).",
            tip=tip,
            noise=False
        )

    return info


def label(cid, info):
    return f"C{cid} {info[cid]['name']}" if cid != -1 else "Noise"


# =============================================================================
# DATA
# =============================================================================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    df = df.rename(
        columns={
            "Annual Income (k$)": "Income",
            "Spending Score (1-100)": "Spending"
        }
    )

    required_columns = ["Age", "Income", "Spending", "Gender"]
    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(
            "The CSV file is missing required columns: "
            + ", ".join(missing_columns)
        )

    df["Age_group"] = pd.cut(
        df["Age"],
        bins=[17, 25, 35, 50, 100],
        labels=["18-25", "26-35", "36-50", ">50"]
    )

    df["Income_group"] = pd.cut(
        df["Income"],
        bins=[0, 40, 70, 200],
        labels=["Low", "Mid", "High"]
    )

    df["Spending_group"] = pd.cut(
        df["Spending"],
        bins=[0, 40, 60, 100],
        labels=["Low", "Mid", "High"]
    )

    return df


@st.cache_data
def build_scenarios(df):
    X1 = pd.DataFrame(
        StandardScaler().fit_transform(df[FITUR]),
        columns=FITUR,
        index=df.index
    )

    X2 = df[FITUR + ["Gender"]].copy()
    X2["Gender"] = X2["Gender"].map({"Female": 0, "Male": 1})

    X2 = pd.DataFrame(
        StandardScaler().fit_transform(X2),
        columns=X2.columns,
        index=df.index
    )

    X3 = pd.get_dummies(
        df[["Age_group", "Income_group", "Spending_group", "Gender"]],
        dtype=int
    )

    X4 = pd.DataFrame(
        StandardScaler().fit_transform(df[["Income", "Spending"]]),
        columns=["Income", "Spending"],
        index=df.index
    )

    return {"S1": X1, "S2": X2, "S3": X3, "S4": X4}


@st.cache_data
def kmeans_grid(_scenarios, k_min, k_max):
    rows = []

    for nama, X in _scenarios.items():
        for k in range(k_min, k_max + 1):
            m = KMeans(
                n_clusters=k,
                n_init=10,
                random_state=42
            )

            lab = m.fit_predict(X)

            rows.append(
                dict(
                    Skenario=nama,
                    k=k,
                    Inertia=m.inertia_,
                    Silhouette=silhouette_score(X, lab),
                    DBI=davies_bouldin_score(X, lab),
                    CH=calinski_harabasz_score(X, lab)
                )
            )

    return pd.DataFrame(rows)


@st.cache_data
def dbscan_grid(_X):
    rows = []

    for eps in np.round(np.arange(0.2, 0.8, 0.05), 2):
        for ms in range(3, 9):
            lab = DBSCAN(
                eps=eps,
                min_samples=ms
            ).fit_predict(_X)

            mask = lab != -1

            if len(set(lab[mask])) >= 2 and mask.sum() > 50:
                s = silhouette_score(_X[mask], lab[mask])
            else:
                s = np.nan

            rows.append(
                dict(
                    eps=eps,
                    min_samples=ms,
                    Silhouette=s
                )
            )

    return pd.DataFrame(rows)


def metrik(X, lab):
    return dict(
        Silhouette=silhouette_score(X, lab),
        DBI=davies_bouldin_score(X, lab),
        CH=calinski_harabasz_score(X, lab)
    )


# =============================================================================
# VISUALIZATION HELPERS
# =============================================================================
def draw_scatter(ax, df, col, info, centroid=False, legend=True):
    for cid in sorted(df[col].unique()):
        sub = df[df[col] == cid]

        ax.scatter(
            sub["Income"],
            sub["Spending"],
            s=34 if cid != -1 else 26,
            c=info[cid]["color"],
            marker="o" if cid != -1 else "x",
            alpha=0.85,
            edgecolor="white" if cid != -1 else info[cid]["color"],
            linewidth=0.5,
            label=label(cid, info)
        )

        if centroid and cid != -1:
            ax.scatter(
                sub["Income"].mean(),
                sub["Spending"].mean(),
                c=NAVY,
                marker="X",
                s=125,
                edgecolor="white",
                linewidth=1,
                zorder=5
            )

    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score")

    if legend:
        ax.legend(
            fontsize=8,
            loc="upper left",
            bbox_to_anchor=(1.01, 1),
            frameon=False
        )


def cluster_report(df, col, centroid=False):
    """Complete report: segment map, composition, persona cards, profiles, gender, age, and insights."""
    info = build_info(df, col)
    ids = sorted(info)
    total = len(df)

    # -------------------------------------------------------------------------
    # Segment map and customer composition
    # -------------------------------------------------------------------------
    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown("#### Customer Segment Map")
        fig, ax = plt.subplots(figsize=((7.5 * 0.78), (5 * 0.78)))
        draw_scatter(ax, df, col, info, centroid)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c2:
        st.markdown("#### Customer Composition")
        fig, ax = plt.subplots(figsize=((5 * 0.78), (5 * 0.78)))

        ax.pie(
            [info[i]["n"] for i in ids],
            colors=[info[i]["color"] for i in ids],
            labels=[f"C{i}" for i in ids],
            autopct="%1.0f%%",
            pctdistance=0.78,
            wedgeprops=dict(width=0.45, edgecolor="white"),
            textprops=dict(fontsize=9, color=TEXT_COLOR)
        )

        ax.text(
            0, 0,
            f"{total}\ncustomers",
            ha="center",
            va="center",
            fontsize=12,
            weight="bold",
            color=NAVY
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # -------------------------------------------------------------------------
    # Persona cards
    # -------------------------------------------------------------------------
    st.markdown("#### Who Are the Customers in Each Cluster?")

    cols = st.columns(2)

    for n_, i in enumerate(ids):
        d = info[i]
        pct = d["n"] / total * 100

        cols[n_ % 2].markdown(
            f"""
            <div style="
                border-left:6px solid {d['color']};
                background:#FFFFFF;
                border-top:1px solid #E2E8F0;
                border-right:1px solid #E2E8F0;
                border-bottom:1px solid #E2E8F0;
                padding:14px 16px;
                border-radius:10px;
                margin-bottom:12px;
                color:#293B4D;
            ">
                <div style="font-size:1.08rem;font-weight:700;color:#263D55">
                    {d['name']}
                </div>
                <div style="font-size:.8rem;color:#718096;margin-top:3px">
                    Cluster {i} · {d['n']} customers ({pct:.0f}%)
                </div>
                <div style="margin:10px 0;color:#40566D">
                    Age <b>{d['age']:.0f}</b> yrs
                    &nbsp;|&nbsp;
                    Income <b>${d['inc']:.0f}k</b>
                    &nbsp;|&nbsp;
                    Spending <b>{d['sp']:.0f}</b>
                </div>
                <div>{d['desc']}</div>
                <div style="margin-top:8px">
                    <b>Strategy:</b> {d['tip']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -------------------------------------------------------------------------
    # Cluster profile comparison
    # -------------------------------------------------------------------------
    valid = [i for i in ids if i != -1]

    if valid:
        st.markdown("#### Comparison of Cluster Profiles")

        fig, axes = plt.subplots(
            1, 3,
            figsize=((15 * 0.78), (3.2 * 0.78) + (0.25 * 0.78) * len(valid))
        )

        for ax, f, t in zip(
            axes,
            FITUR,
            ["Average Age", "Average Income (k$)", "Average Spending"]
        ):
            vals = [
                df[df[col] == i][f].mean()
                for i in valid
            ]

            bars = ax.barh(
                [f"C{i}" for i in valid],
                vals,
                color=[info[i]["color"] for i in valid]
            )

            ax.bar_label(bars, fmt="%.0f", padding=3)
            ax.set_title(t)
            ax.invert_yaxis()
            ax.set_xlim(0, max(vals) * 1.18 if max(vals) > 0 else 1)

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # ---------------------------------------------------------------------
        # Gender and age distributions
        # ---------------------------------------------------------------------
        g1, g2 = st.columns(2)

        with g1:
            st.markdown("#### Gender Composition")

            fig, ax = plt.subplots(
                figsize=((6 * 0.78), (3 * 0.78) + (0.2 * 0.78) * len(valid))
            )

            share = (
                df[df[col].isin(valid)]
                .groupby(col)["Gender"]
                .value_counts(normalize=True)
                .unstack()
                .fillna(0) * 100
            )

            female_share = share["Female"] if "Female" in share.columns else pd.Series(0, index=share.index)
            male_share = share["Male"] if "Male" in share.columns else pd.Series(0, index=share.index)

            ax.barh(
                [f"C{i}" for i in share.index],
                female_share,
                color=GENDER_PALETTE["Female"],
                label="Female"
            )

            ax.barh(
                [f"C{i}" for i in share.index],
                male_share,
                left=female_share,
                color=GENDER_PALETTE["Male"],
                label="Male"
            )

            ax.set_xlim(0, 100)
            ax.set_xlabel("%")
            ax.invert_yaxis()
            ax.legend(
                ncol=2,
                fontsize=8,
                loc="lower center",
                bbox_to_anchor=(0.5, 1)
            )

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with g2:
            st.markdown("#### Age Distribution")

            fig, ax = plt.subplots(
                figsize=((6 * 0.78), (3 * 0.78) + (0.2 * 0.78) * len(valid))
            )

            data = [
                df[df[col] == i]["Age"].dropna()
                for i in valid
            ]

            bp = ax.boxplot(
                data,
                vert=False,
                patch_artist=True,
                tick_labels=[f"C{i}" for i in valid],
                medianprops=dict(color=NAVY, linewidth=1.8),
                whiskerprops=dict(color="#718096"),
                capprops=dict(color="#718096"),
                flierprops=dict(
                    marker="o",
                    markerfacecolor="#A0AEC0",
                    markersize=3,
                    markeredgecolor="none"
                )
            )

            for patch, i in zip(bp["boxes"], valid):
                patch.set_facecolor(info[i]["color"])
                patch.set_alpha(0.85)

            ax.set_xlabel("Age")
            ax.invert_yaxis()

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ---------------------------------------------------------------------
        # Automatic insights
        # ---------------------------------------------------------------------
        st.markdown("#### Key Insights")

        big = max(valid, key=lambda i: info[i]["n"])
        top = max(valid, key=lambda i: info[i]["sp"])

        zi = lambda k: (
            info[k]["inc"] -
            np.mean([info[j]["inc"] for j in valid])
        ) / (
            np.std([info[j]["inc"] for j in valid]) + 1e-9
        )

        zs = lambda k: (
            info[k]["sp"] -
            np.mean([info[j]["sp"] for j in valid])
        ) / (
            np.std([info[j]["sp"] for j in valid]) + 1e-9
        )

        gap = max(valid, key=lambda k: zi(k) - zs(k))
        young = min(valid, key=lambda i: info[i]["age"])

        st.success(
            f"**Largest Segment:** {info[big]['name']} (Cluster {big}) "
            f"with {info[big]['n']} customers ({info[big]['n'] / total:.0%})."
        )

        st.info(
            f"**Highest Spending:** {info[top]['name']} (Cluster {top}), "
            f"with an average spending score of {info[top]['sp']:.0f}."
        )

        if zi(gap) - zs(gap) > 1:
            st.warning(
                f"**Untapped Potential:** {info[gap]['name']} (Cluster {gap}) "
                f"has an income of ${info[gap]['inc']:.0f}k but a spending "
                f"score of only {info[gap]['sp']:.0f}. "
                "This segment is worth targeting with marketing campaigns."
            )

        st.info(
            f"**Youngest Segment:** {info[young]['name']} "
            f"(average age of {info[young]['age']:.0f} years)."
        )

    if -1 in info:
        st.warning(
            f"{info[-1]['n']} customers "
            f"({info[-1]['n'] / total:.0%}) were classified as noise by DBSCAN."
        )

    return info


def metric_row(m):
    a, b, c = st.columns(3)

    kpi(
        a, "", "Silhouette (higher is better)",
        f"{m['Silhouette']:.3f}", PRIMARY
    )

    kpi(
        b, "", "Davies-Bouldin (lower is better)",
        f"{m['DBI']:.3f}", "#E18A45"
    )

    kpi(
        c, "", "Calinski-Harabasz (higher is better)",
        f"{m['CH']:.0f}", "#399B78"
    )


# =============================================================================
# SIDEBAR AND DATA
# =============================================================================
st.sidebar.title("Navigation")

upload = st.sidebar.file_uploader(
    "Upload Mall_Customers.csv",
    type="csv"
)

sumber = upload if upload is not None else "Mall_Customers.csv"

try:
    df = load_data(sumber)

except FileNotFoundError:
    st.error(
        "File `Mall_Customers.csv` was not found. "
        "Upload it through the sidebar or place it in the same folder as `app.py`."
    )
    st.stop()

except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

scenarios = build_scenarios(df)
X4 = scenarios["S4"]

halaman = st.sidebar.radio(
    "Page",
    [
        "1. Data & EDA",
        "2. Feature Engineering",
        "3. K-Means",
        "4. Hierarchical",
        "5. DBSCAN",
        "6. Model Comparison"
    ]
)

st.sidebar.caption("DMV Final Project B\nKayla · Tazkira · Rameyza")


# =============================================================================
# 1. EDA
# =============================================================================
if halaman.startswith("1."):

    st.header("Data & Exploratory Data Analysis")

    c = st.columns(5)

    kpi(c[0], "", "Total Customers", len(df), PRIMARY)
    kpi(c[1], "", "Average Age", f"{df['Age'].mean():.0f} yrs", "#E18A45")
    kpi(c[2], "", "Average Income", f"${df['Income'].mean():.0f}k", "#399B78")
    kpi(c[3], "", "Average Spending", f"{df['Spending'].mean():.0f}", "#9270B5")
    kpi(
        c[4], "", "Female Customers",
        f"{(df['Gender'] == 'Female').mean():.0%}",
        "#D45F86"
    )

    miss = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())

    if miss == 0 and dup == 0:
        st.success("Clean data: no missing values or duplicate records.")
    else:
        st.warning(
            f"Found {miss} missing values and {dup} duplicate records."
        )

    # Feature distributions
    st.subheader("Feature Distributions")

    fig, axes = plt.subplots(1, 3, figsize=((15 * 0.78), (3.8 * 0.78)))

    for ax, k in zip(axes, FITUR):
        sns.histplot(
            df[k],
            kde=True,
            color=C_FITUR[k],
            ax=ax
        )

        ax.set_title(f"{k} (skewness {df[k].skew():.2f})")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info(
        "The skewness values of all features are close to 0, indicating "
        "relatively symmetrical distributions that are suitable for "
        "distance-based clustering."
    )

    # Outlier detection
    st.subheader("Outlier Detection (IQR)")

    fig, axes = plt.subplots(1, 3, figsize=((15 * 0.78), (2.8 * 0.78)))
    notes = []

    for ax, k in zip(axes, FITUR):
        sns.boxplot(
            x=df[k],
            color=C_FITUR[k],
            ax=ax
        )

        q1, q3 = df[k].quantile([0.25, 0.75])
        iqr = q3 - q1

        n_out = int(
            (
                (df[k] < q1 - 1.5 * iqr) |
                (df[k] > q3 + 1.5 * iqr)
            ).sum()
        )

        ax.set_title(f"{k}: {n_out} outliers")

        if n_out:
            notes.append(f"{k} ({n_out})")

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    if notes:
        st.info(
            "Outliers were found in: " + ", ".join(notes) +
            ". This is reasonable because some customers have very high incomes, "
            "so the data is retained."
        )
    else:
        st.success("No outliers were detected.")

    # Gender
    st.subheader("Gender")

    g1, g2, g3 = st.columns([1, 2, 2])

    with g1:
        fig, ax = plt.subplots(figsize=((3.5 * 0.78), (3.5 * 0.78)))

        cnt = df["Gender"].value_counts()
        pie_colors = [
            GENDER_PALETTE.get(g, "#64748B")
            for g in cnt.index
        ]

        ax.pie(
            cnt,
            labels=cnt.index,
            colors=pie_colors,
            autopct="%1.0f%%",
            wedgeprops=dict(width=0.45, edgecolor="white")
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with g2:
        fig, ax = plt.subplots(figsize=((6 * 0.78), (3.5 * 0.78)))

        gm = df.groupby("Gender")[FITUR].mean().T

        gm.plot.bar(
            ax=ax,
            color=[
                GENDER_PALETTE.get(g, "#64748B")
                for g in gm.columns
            ],
            rot=0
        )

        for cont in ax.containers:
            ax.bar_label(
                cont,
                fmt="%.0f",
                padding=2,
                fontsize=8
            )

        ax.set_title("Average Features by Gender")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with g3:
        male = df[df["Gender"] == "Male"]
        female = df[df["Gender"] == "Female"]

        pv = {
            k: mannwhitneyu(
                male[k],
                female[k],
                alternative="two-sided"
            ).pvalue
            for k in FITUR
        }

        fig, ax = plt.subplots(figsize=((5 * 0.78), (3.5 * 0.78)))

        bars = ax.bar(
            pv.keys(),
            pv.values(),
            color=[C_FITUR[k] for k in pv]
        )

        ax.axhline(
            0.05,
            color="#D45F68",
            ls="--"
        )

        ax.text(
            2.45,
            0.06,
            "α = 0.05",
            color="#D45F68",
            ha="right",
            fontsize=9
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=2
        )

        ax.set_ylim(0, 1)
        ax.set_title("Mann-Whitney Test (p-value)")

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    if all(p > 0.05 for p in pv.values()):
        st.success(
            "All p-values are greater than 0.05, indicating no statistically "
            "significant differences between genders across the three features. "
            "Therefore, gender may not be a useful basis for customer segmentation."
        )

    # Customer behavior by age group
    st.subheader("Customer Behavior by Age Group")

    ag = (
        df.groupby("Age_group", observed=True)[["Income", "Spending"]]
        .mean()
    )

    fig, ax = plt.subplots(figsize=((9 * 0.78), (3.6 * 0.78)))

    ag.plot.bar(
        ax=ax,
        color=[C_FITUR["Income"], C_FITUR["Spending"]],
        rot=0
    )

    for cont in ax.containers:
        ax.bar_label(
            cont,
            fmt="%.0f",
            padding=2
        )

    ax.set_xlabel("")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    top_age = ag["Spending"].idxmax()
    low_age = ag["Spending"].idxmin()

    st.info(
        f"The **{top_age}** age group has the highest spending score "
        f"({ag.loc[top_age, 'Spending']:.0f}), while the **{low_age}** "
        f"age group has the lowest ({ag.loc[low_age, 'Spending']:.0f})."
    )

    # Relationships between features
    st.subheader("Relationships Between Features")

    h1, h2 = st.columns([2, 3])

    with h1:
        fig, ax = plt.subplots(figsize=((4.5 * 0.78), (3.8 * 0.78)))

        sns.heatmap(
            df[FITUR].corr(),
            annot=True,
            cmap="RdBu_r",
            center=0,
            vmin=-1,
            vmax=1,
            ax=ax
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with h2:
        fig, ax = plt.subplots(figsize=((6.5 * 0.78), (3.8 * 0.78)))

        sns.scatterplot(
            data=df,
            x="Income",
            y="Spending",
            hue="Gender",
            palette=GENDER_PALETTE,
            ax=ax
        )

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    corr = df[FITUR].corr()
    r_is = corr.loc["Income", "Spending"]

    st.info(
        f"The Income–Spending correlation is only **{r_is:.2f}**, indicating "
        "almost no linear relationship. The scatter plot shows clearly "
        "separated groups of points, making clustering a suitable approach "
        "for customer segmentation."
    )


# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
elif halaman.startswith("2."):

    st.header("Feature Engineering")

    st.markdown(
        "Four **feature scenarios** are tested to identify which combination "
        "produces the best clusters."
    )

    sc = [
        (
            "S1", "Basic Features",
            "Age, Income, Spending",
            "Numerical features, standardized",
            SCENARIO_PALETTE["S1"]
        ),
        (
            "S2", "Basic + Gender",
            "Age, Income, Spending, Gender",
            "Gender encoded as 0/1 and then standardized",
            SCENARIO_PALETTE["S2"]
        ),
        (
            "S3", "Customer Profile",
            "Age/Income/Spending group + Gender",
            "Categorical features, one-hot encoded",
            SCENARIO_PALETTE["S3"]
        ),
        (
            "S4", "Income + Spending",
            "Income, Spending",
            "Two main features, standardized",
            SCENARIO_PALETTE["S4"]
        ),
    ]

    cols = st.columns(4)

    scenario_tints = {
        "S1": "#EAF2FA",
        "S2": "#FBF1E7",
        "S3": "#EAF5EF",
        "S4": "#F1ECF8"
    }

    for col, (code, nama, fitur, ket, warna) in zip(cols, sc):
        col.markdown(
            f"""
            <div class="scn" style="background:{scenario_tints[code]};border-top:3px solid {warna}">
                <h4>{code} · {nama}</h4>
                <div>{fitur}</div>
                <div style="margin-top:6px">{ket}</div>
                <div style="margin-top:10px;font-size:1.3rem;font-weight:700">
                    {scenarios[code].shape[1]} dimensions
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Before and after standardization
    st.subheader("Before vs. After Standardization")

    raw = df[["Income", "Spending"]]

    fig, axes = plt.subplots(1, 2, figsize=((12 * 0.78), (3.6 * 0.78)))

    for k in ["Income", "Spending"]:
        sns.kdeplot(
            raw[k],
            ax=axes[0],
            color=C_FITUR[k],
            fill=True,
            alpha=0.25,
            label=k
        )

        sns.kdeplot(
            X4[k],
            ax=axes[1],
            color=C_FITUR[k],
            fill=True,
            alpha=0.25,
            label=k
        )

    axes[0].set_title("Original Scale: Different Ranges")
    axes[1].set_title("After StandardScaler: Comparable Scales")

    axes[0].legend()
    axes[1].legend()

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.info(
        "Standardization is important because K-Means and other distance-based "
        "algorithms are sensitive to differences in feature scales."
    )

    # Groups for profiling
    st.subheader("Groups for Profiling")

    fig, axes = plt.subplots(1, 3, figsize=((14 * 0.78), (3.4 * 0.78)))

    group_colors = {
        "Age_group": ["#3976A8", "#568DB8", "#83A9C8", "#A8C2D8"],
        "Income_group": ["#D18A48", "#E6A76D", "#EDC59E"],
        "Spending_group": ["#399B78", "#68B493", "#9ACDB6"]
    }

    for ax, col_ in zip(
        axes,
        ["Age_group", "Income_group", "Spending_group"]
    ):
        cnt = df[col_].value_counts().sort_index()

        bars = ax.bar(
            cnt.index.astype(str),
            cnt.values,
            color=group_colors[col_][:len(cnt)]
        )

        ax.bar_label(
            bars,
            padding=2
        )

        ax.set_title(col_.replace("_", " "))

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(
        "These groups are used in scenario S3 and help with cluster interpretation."
    )


# =============================================================================
# 3. K-MEANS
# =============================================================================
elif halaman.startswith("3."):

    st.header("K-Means Clustering")

    k_min, k_max = st.sidebar.slider(
        "k Range",
        2, 12, (2, 10)
    )

    hasil = kmeans_grid(
        scenarios,
        k_min,
        k_max
    )

    st.subheader("Finding the Best Scenario and k")

    c1, c2 = st.columns(2)

    with c1:
        fig, ax = plt.subplots(figsize=((6 * 0.78), (3.8 * 0.78)))

        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(
                d_["k"],
                d_["Inertia"],
                marker="o",
                color=SCENARIO_PALETTE[n_],
                label=n_
            )

        ax.set_title("Elbow Method (Inertia)")
        ax.set_xlabel("k")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c2:
        fig, ax = plt.subplots(figsize=((6 * 0.78), (3.8 * 0.78)))

        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(
                d_["k"],
                d_["Silhouette"],
                marker="o",
                color=SCENARIO_PALETTE[n_],
                label=n_
            )

        ax.set_title("Silhouette Score")
        ax.set_xlabel("k")
        ax.legend()

        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    best = (
        hasil.loc[
            hasil.groupby("Skenario")["Silhouette"].idxmax()
        ]
        .set_index("Skenario")
    )

    fig, ax = plt.subplots(figsize=((8 * 0.78), (3 * 0.78)))

    bars = ax.bar(
        best.index,
        best["Silhouette"],
        color=[SCENARIO_PALETTE[s] for s in best.index]
    )

    ax.bar_label(
        bars,
        labels=[
            f"{v:.3f}\n(k={int(k_)})"
            for v, k_ in zip(best["Silhouette"], best["k"])
        ],
        padding=2
    )

    ax.set_ylim(
        0,
        best["Silhouette"].max() * 1.25
    )

    ax.set_title("Best Silhouette Score for Each Scenario")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    win = best["Silhouette"].idxmax()

    st.success(
        f"The best scenario is **{win}** with k = **{int(best.loc[win, 'k'])}** "
        f"(silhouette score: {best.loc[win, 'Silhouette']:.3f}). "
        "Additional features such as Age and Gender tend to introduce noise, "
        "resulting in less separated clusters."
    )

    st.subheader("Final Model & Cluster Interpretation")

    c1, c2 = st.columns(2)

    skn = c1.selectbox(
        "Feature Scenario",
        list(scenarios.keys()),
        index=3
    )

    k_final = c2.slider(
        "Number of Clusters (k)",
        2, 12, 5
    )

    Xp = scenarios[skn]

    d_km = df.copy()

    d_km["Cluster"] = KMeans(
        n_clusters=k_final,
        n_init=10,
        random_state=42
    ).fit_predict(Xp)

    metric_row(
        metrik(Xp, d_km["Cluster"])
    )

    st.write("")

    cluster_report(
        d_km,
        "Cluster",
        centroid=True
    )

    st.download_button(
        "Download Clustering Results (CSV)",
        d_km.to_csv(index=False).encode("utf-8"),
        "hasil_kmeans.csv",
        "text/csv"
    )


# =============================================================================
# 4. HIERARCHICAL
# =============================================================================
elif halaman.startswith("4."):

    st.header("Hierarchical Clustering (Ward)")

    p = st.sidebar.slider(
        "Number of Dendrogram Leaves",
        5, 40, 20
    )

    garis = st.sidebar.slider(
        "Dendrogram Cut-off Line",
        1.0, 20.0, 7.0, 0.5
    )

    Z = linkage(
        X4,
        method="ward"
    )

    fig, ax = plt.subplots(figsize=((11 * 0.78), (4.5 * 0.78)))

    dendrogram(
        Z,
        truncate_mode="lastp",
        p=p,
        leaf_rotation=90,
        ax=ax,
        color_threshold=garis
    )

    ax.axhline(
        garis,
        color="#D45F68",
        ls="--"
    )

    ax.set_title("Dendrogram (Ward)")
    ax.set_ylabel("Distance")

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    n_cut = len(
        set(
            fcluster(
                Z,
                t=garis,
                criterion="distance"
            )
        )
    )

    st.info(
        f"A cut-off distance of **{garis}** produces **{n_cut} clusters**."
    )

    n_cl = st.slider(
        "Number of Clusters to Use",
        2, 10, 5
    )

    d_hc = df.copy()

    d_hc["Cluster_H"] = AgglomerativeClustering(
        n_clusters=n_cl,
        linkage="ward"
    ).fit_predict(X4)

    metric_row(
        metrik(X4, d_hc["Cluster_H"])
    )

    st.write("")

    cluster_report(
        d_hc,
        "Cluster_H"
    )


# =============================================================================
# 5. DBSCAN
# =============================================================================
elif halaman.startswith("5."):

    st.header("DBSCAN")

    st.caption(
        "DBSCAN groups data points based on density and can identify "
        "customers who do not belong to any cluster as noise."
    )

    st.subheader("k-Distance Plot")

    ms_list = st.multiselect(
        "min_samples",
        list(range(3, 11)),
        [4, 5, 7]
    )

    if ms_list:
        fig, axes = plt.subplots(
            1,
            len(ms_list),
            figsize=((4.3 * 0.78) * len(ms_list), 3.4),
            sharey=True
        )

        axes = np.atleast_1d(axes)

        for ax, ms in zip(axes, ms_list):
            dist, _ = NearestNeighbors(
                n_neighbors=ms
            ).fit(X4).kneighbors(X4)

            ax.plot(
                np.sort(dist[:, -1]),
                color=PRIMARY
            )

            ax.set_title(f"min_samples = {ms}")
            ax.set_xlabel("Data Points")

        axes[0].set_ylabel("k-distance")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            "Choose eps at the 'elbow' point of the curve, "
            "where the distance begins to increase sharply."
        )

    st.subheader("Silhouette Map (eps × min_samples)")

    grid = (
        dbscan_grid(X4)
        .pivot(
            index="min_samples",
            columns="eps",
            values="Silhouette"
        )
    )

    fig, ax = plt.subplots(figsize=((11 * 0.78), (3.5 * 0.78)))

    sns.heatmap(
        grid,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu",
        ax=ax,
        cbar_kws={"label": "Silhouette"},
        linewidths=0.5
    )

    ax.set_title(
        "Blank Cells = Combinations That Do Not Produce ≥ 2 Clusters"
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    if grid.notna().any().any():
        r, e = np.unravel_index(
            np.nanargmax(grid.values),
            grid.shape
        )

        st.success(
            f"Best Combination: eps = **{grid.columns[e]}**, "
            f"min_samples = **{grid.index[r]}** "
            f"(silhouette score: {grid.values[r, e]:.3f})."
        )
    else:
        st.warning(
            "No tested combination produced at least two non-noise clusters. "
            "Try reviewing the eps and min_samples values."
        )

    st.subheader("DBSCAN Model & Interpretation")

    c1, c2 = st.columns(2)

    eps = c1.slider(
        "eps",
        0.1, 1.0, 0.3, 0.05
    )

    ms = c2.slider(
        "min_samples",
        3, 12, 7
    )

    d_db = df.copy()

    d_db["Cluster_DB"] = DBSCAN(
        eps=eps,
        min_samples=ms
    ).fit_predict(X4)

    mask = d_db["Cluster_DB"] != -1
    n_cl = d_db.loc[mask, "Cluster_DB"].nunique()

    a, b, c = st.columns(3)

    kpi(
        a, "", "Number of Clusters",
        n_cl, PRIMARY
    )

    kpi(
        b, "", "Noise",
        f"{(~mask).sum()} ({(~mask).mean():.0%})",
        "#E18A45"
    )

    if n_cl >= 2 and mask.sum() > 1:
        db_silhouette = silhouette_score(
            X4[mask],
            d_db.loc[mask, "Cluster_DB"]
        )

        kpi(
            c, "", "Silhouette (Excluding Noise)",
            f"{db_silhouette:.3f}",
            "#399B78"
        )

    else:
        kpi(
            c, "", "Silhouette",
            "-",
            "#64748B"
        )

        st.warning(
            "Fewer than 2 clusters were produced, so the silhouette score "
            "cannot be calculated. Try adjusting eps or min_samples."
        )

    st.write("")

    cluster_report(
        d_db,
        "Cluster_DB"
    )

    if (~mask).mean() > 0.2:
        st.warning(
            "More than 20% of the data is classified as noise. "
            "A high silhouette score may be misleading because many customers "
            "are not assigned to any cluster."
        )


# =============================================================================
# 6. MODEL COMPARISON
# =============================================================================
else:

    st.header("Model Comparison (Scenario S4)")

    k = st.sidebar.slider(
        "k (K-Means & Hierarchical)",
        2, 10, 5
    )

    eps = st.sidebar.slider(
        "eps (DBSCAN)",
        0.1, 1.0, 0.3, 0.05
    )

    ms = st.sidebar.slider(
        "min_samples (DBSCAN)",
        3, 12, 7
    )

    d = df.copy()

    d["K-Means"] = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    ).fit_predict(X4)

    d["Hierarchical"] = AgglomerativeClustering(
        n_clusters=k,
        linkage="ward"
    ).fit_predict(X4)

    d["DBSCAN"] = DBSCAN(
        eps=eps,
        min_samples=ms
    ).fit_predict(X4)

    res = {
        "K-Means": metrik(X4, d["K-Means"]),
        "Hierarchical": metrik(X4, d["Hierarchical"])
    }

    mask = d["DBSCAN"] != -1

    if d.loc[mask, "DBSCAN"].nunique() >= 2 and mask.sum() > 1:
        res["DBSCAN"] = metrik(
            X4[mask],
            d.loc[mask, "DBSCAN"]
        )

    noise_pct = (~mask).mean() * 100

    st.subheader("Evaluation Scores")

    fig, axes = plt.subplots(
        1, 3,
        figsize=((14 * 0.78), (3.5 * 0.78))
    )

    metric_specs = [
        ("Silhouette", "Silhouette", "↑ Higher is Better"),
        ("DBI", "Davies-Bouldin", "↓ Lower is Better"),
        ("CH", "Calinski-Harabasz", "↑ Higher is Better")
    ]

    for ax, (key, judul, arah) in zip(axes, metric_specs):
        vals = [
            res[m][key]
            for m in res
        ]

        bars = ax.bar(
            list(res),
            vals,
            color=[MODEL_PALETTE[m] for m in res]
        )

        ax.bar_label(
            bars,
            fmt="%.2f" if key != "CH" else "%.0f",
            padding=2
        )

        ax.set_title(
            f"{judul}\n{arah}",
            fontsize=10
        )

        ax.set_ylim(
            0,
            max(vals) * 1.2 if max(vals) > 0 else 1
        )

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    if "DBSCAN" in res:
        st.caption(
            f"DBSCAN metrics are calculated after excluding {noise_pct:.0f}% "
            "of the data classified as noise, so the results are not entirely "
            "comparable with the other two models."
        )

    st.subheader("Segmentation Results for Each Model")

    cols = st.columns(3)

    for col, m in zip(
        cols,
        ["K-Means", "Hierarchical", "DBSCAN"]
    ):
        with col:
            st.markdown(f"**{m}**")

            info = build_info(d, m)

            fig, ax = plt.subplots(figsize=((5 * 0.78), (4 * 0.78)))

            draw_scatter(
                ax,
                d,
                m,
                info,
                legend=False
            )

            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            for cid in sorted(info):
                st.markdown(
                    f"<span style='color:{info[cid]['color']}'>●</span> "
                    f"**{info[cid]['name']}** ({info[cid]['n']})",
                    unsafe_allow_html=True
                )

    st.subheader("Conclusion")

    if res:
        best_sil = max(
            res,
            key=lambda m: res[m]["Silhouette"]
        )

        best_dbi = min(
            res,
            key=lambda m: res[m]["DBI"]
        )

        best_ch = max(
            res,
            key=lambda m: res[m]["CH"]
        )

        st.success(
            f"Best Silhouette Score: **{best_sil}** · "
            f"Best Davies-Bouldin Score: **{best_dbi}** · "
            f"Best Calinski-Harabasz Score: **{best_ch}**"
        )

    st.info(
        "**K-Means** and **Hierarchical** produce similar and easily "
        "interpretable segments. **DBSCAN** is useful for identifying "
        "outliers but is sensitive to parameter settings and may classify "
        "many customers as noise. For marketing purposes, K-Means with "
        "k = 5 is the most practical choice."
    )
