import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
# PAGE CONFIG
# =============================================================================
st.set_page_config(
    page_title="Mall Customer Segmentation",
    page_icon="📊",
    layout="wide",
)

# =============================================================================
# ONE COLOR PALETTE FOR EVERYTHING
# =============================================================================
INK = "#332B2D"
MUTED = "#766C6A"
LINE = "#EEE5D5"
ACCENT = "#C87596"

# Pastel palette inspired by the requested pink / blue / yellow / green mix.
PINK = "#E7A9BE"
BLUE = "#AFCBE8"
YELLOW = "#F0D58A"
GREEN = "#B6D5B5"
PURPLE = "#C8B8DF"
PEACH = "#F1C1A8"
TEAL = "#A9D5D0"
ROSE = "#D98FA9"
LILAC = "#B9B5DE"
ORANGE = PEACH
RED = PINK
AMBER = YELLOW
INDIGO = LILAC
GRAY = "#B8B5B0"

CLUSTER_PALETTE = [PINK, BLUE, YELLOW, GREEN, PURPLE, PEACH, TEAL, ROSE, LILAC]

FITUR = ["Age", "Income", "Spending"]
C_FITUR = {"Age": PINK, "Income": BLUE, "Spending": GREEN}
GENDER_PALETTE = {"Female": PINK, "Male": BLUE}
# Related but distinguishable colors across feature scenarios and algorithms.
SCENARIO_PALETTE = {"S1": PINK, "S2": BLUE, "S3": YELLOW, "S4": GREEN}
MODEL_PALETTE = {"K-Means": BLUE, "Hierarchical": GREEN, "DBSCAN": PINK}

# =============================================================================
# PLOT STYLE
# =============================================================================
sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#E8DFE3",
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": "#F1E9ED",
        "grid.linewidth": 0.55,
        "text.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
    },
)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "legend.frameon": False,
    }
)

# =============================================================================
# WEBSITE STYLE
# =============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Lato:wght@400;700;900&family=Playfair+Display:wght@500;600;700&display=swap');

html, body, .stApp, [class*="css"] {
    font-family: 'Lato', 'Segoe UI', Arial, sans-serif;
    color: #382D35;
}
.stApp {
    background: #FFFEFE;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
    max-width: 1240px;
    padding-top: 2.7rem;
    padding-bottom: 3.2rem;
}
[data-testid="stSidebar"] {
    background: #FBF6F8;
    border-right: 1px solid #F0E5EA;
    color: #493944;
}
[data-testid="stSidebar"] * { color: #493944 !important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: #FFFFFF; border: 1px dashed #E7CCD7;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label,
[data-testid="stSidebar"] [data-testid="stSlider"] label { color: #493944 !important; }
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input { background: #FFFFFF !important; color: #493944 !important; }

/* ---- Typography ---- */
.eyebrow {
    color: #B85C7A; font-size: .78rem; font-weight: 700;
    letter-spacing: .09em; text-transform: uppercase; margin-bottom: .2rem;
}
.ptitle {
    font-size: 2.55rem; font-weight: 600; letter-spacing: -0.025em;
    line-height: 1.12; margin: 0 0 .65rem 0; color: #382D35; font-family: 'Playfair Display', Georgia, serif;
    max-width: 760px;
}
.psub { color: #766C6A; font-size: 1rem; margin-bottom: 2rem; max-width: 690px; line-height: 1.65; }
.stitle {
    font-size: 1.22rem; font-weight: 600; letter-spacing: -0.025em;
    margin: 2.7rem 0 .85rem 0; color: #493944; font-family: 'Lato', sans-serif;
    padding-bottom: .55rem; border-bottom: 1px solid #EADFE3;
}

/* ---- Cards ---- */
.card, .kpi, .chip, .pc, .scn {
    background: #FFFFFF;
    border: 1px solid #F0E7EB;
    border-radius: 7px;
    box-shadow: 0 2px 7px rgba(87, 55, 70, .045);
}
/* Keep information panels understated; avoid the repetitive dashboard-card look. */
.kpi { padding: 10px 12px 13px 0; margin-bottom: 12px; border: 0; border-bottom: 1px solid #EBD8E0; border-radius: 0; box-shadow: none; background: transparent; }
.card:hover, .kpi:hover, .chip:hover, .pc:hover, .scn:hover { box-shadow: 0 3px 10px rgba(87,55,70,.07); }
.kpi .v { font-size: 2.05rem; font-weight: 700; letter-spacing: -0.025em; line-height: 1.12; font-family: 'Lato', sans-serif; }
.kpi .l { font-size: .82rem; color: #6E6E73; margin-top: 2px; }
.kpi .bar { width: 28px; height: 4px; border-radius: 4px; margin-bottom: 10px; }

.chip { padding: 10px 14px; border: 0; border-left: 2px solid var(--c); border-radius: 0; margin-bottom: 10px; box-shadow: none; background: transparent; }
.chip .k { font-size: .7rem; font-weight: 700; letter-spacing: .08em;
           text-transform: uppercase; color: #6E6E73; }
.chip .t { font-size: 1.2rem; font-weight: 800; letter-spacing: -0.02em; margin: 4px 0 2px; }
.chip .s { font-size: .85rem; color: #6E6E73; }

.pc { padding: 15px 18px; border: 0; border-left: 2px solid var(--c); border-radius: 0; margin-bottom: 18px; box-shadow: none; background: #FFFFFF; }
.pc .n { font-size: 1.15rem; font-weight: 800; letter-spacing: -0.02em; }
.pc .m { font-size: .8rem; color: #6E6E73; margin-top: 2px; }
.pc .st { display: flex; gap: 22px; margin: 14px 0 12px; }
.pc .st b { display: block; font-size: 1.6rem; font-weight: 800; letter-spacing: -0.03em; color: var(--c); line-height: 1.1; }
.pc .st span { font-size: .75rem; color: #6E6E73; }
.pc .d { font-size: .92rem; font-weight: 500; }
.pc .tp { font-size: .88rem; color: #6E6E73; margin-top: 4px; }

.scn { padding: 13px 15px; border: 0; border-top: 1px solid var(--c); border-radius: 0; min-height: 128px; box-shadow: none; background: #FFFFFF; }
.scn .k { font-size: .75rem; font-weight: 700; color: var(--c); letter-spacing: .08em; }
.scn .t { font-size: 1.15rem; font-weight: 800; margin: 4px 0 6px; letter-spacing: -0.02em; }
.scn .s { font-size: .85rem; color: #6E6E73; }
.scn .v { font-size: 1.5rem; font-weight: 800; margin-top: 10px; }

.take {
    background: #FFF5F8; border-left: 3px solid #D98FA9; color: #654252;
    border-radius: 3px; padding: 11px 15px; margin: 12px 0 4px; font-size: .97rem;
}
.take b { font-weight: 700; color: #A94F70; }

/* ---- Charts as cards ---- */
[data-testid="stImage"] img {
    background: transparent; border: 0; border-radius: 0;
    box-shadow: none; padding: 0; max-width: 100%;
}
.comp-legend {
    font-size: .76rem; line-height: 1.45; color: #555D66;
    min-height: 58px; padding: 7px 9px; border-top: 1px solid #EEF0F3;
}
.comp-legend span { display: inline-block; margin: 1px 8px 2px 0; white-space: nowrap; }

/* ---- Buttons ---- */
.stButton > button, .stDownloadButton > button {
    border-radius: 5px; border: 1px solid #E6B9C9; color: #A94F70;
    background: #FFFFFF; font-weight: 600;
}
.stDownloadButton > button:hover { border-color: #B85C7A; }
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# UI HELPERS
# =============================================================================
def header(step, title, sub=None):
    html = f'<div class="eyebrow">{step}</div><div class="ptitle">{title}</div>'
    if sub:
        html += f'<div class="psub">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def page_lead(kicker, headline, description):
    st.markdown(
        f'<div style="display:grid;grid-template-columns:minmax(0,1.55fr) minmax(190px,.8fr);gap:34px;align-items:end;margin:4px 0 28px">'
        f'<div><div class="eyebrow">{kicker}</div><div style="font:600 2rem/1.18 Playfair Display,Georgia,serif;color:#493944;max-width:650px">{headline}</div></div>'
        f'<div style="font-size:.91rem;line-height:1.65;color:#766C6A;border-left:1px solid #EADFE3;padding-left:18px">{description}</div></div>',
        unsafe_allow_html=True,
    )


def editorial_rule():
    st.markdown('<div style="height:1px;background:#EADFE3;margin:25px 0 27px"></div>', unsafe_allow_html=True)


def stitle(text):
    st.markdown(f'<div class="stitle">{text}</div>', unsafe_allow_html=True)


def takeaway(text):
    st.markdown(f'<div class="take">{text}</div>', unsafe_allow_html=True)


def kpi(col, label, value, color=ACCENT):
    col.markdown(
        f'<div class="kpi"><div class="bar" style="background:{color}"></div>'
        f'<div class="v">{value}</div><div class="l">{label}</div></div>',
        unsafe_allow_html=True,
    )


def chip(col, key, title, sub, color):
    col.markdown(
        f'<div class="chip" style="--c:{color}"><div class="k">{key}</div>'
        f'<div class="t">{title}</div><div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def show(fig):
    # Keep plots at their authored dimensions instead of stretching across the page.
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


# =============================================================================
# PERSONA
# =============================================================================
PERSONA = {
    ("High", "High"): ("VIP Shopper", "High income, high spending. Most valuable.",
                       "Premium loyalty and early access."),
    ("High", "Mid"): ("Affluent Moderate", "High income, moderate spending.",
                      "Bundles and high-value offers."),
    ("High", "Low"): ("Careful Saver", "High income, low spending. Untapped.",
                      "Exclusive, personalized campaigns."),
    ("Mid", "High"): ("Trendy Spender", "Moderate income, high spending.",
                      "Seasonal promos and cashback."),
    ("Mid", "Mid"): ("Everyday Shopper", "Moderate income and spending.",
                     "Regular promos and reward points."),
    ("Mid", "Low"): ("Selective Buyer", "Moderate income, low spending.",
                     "Targeted vouchers."),
    ("Low", "High"): ("Enthusiastic Shopper", "Low income, high spending.",
                      "Affordable deals and flash sales."),
    ("Low", "Mid"): ("Budget Regular", "Low income, moderate spending.",
                     "Budget bundles."),
    ("Low", "Low"): ("Frugal Shopper", "Low income, low spending.",
                     "Small vouchers and clearance deals."),
}


def level_income(x):
    return "Low" if x < 40 else ("Mid" if x < 70 else "High")


def level_spend(x):
    return "Low" if x < 40 else ("Mid" if x < 60 else "High")


def build_info(df, col):
    """Name, color, and short description for each cluster."""
    info, used, idx = {}, {}, 0
    for cid in sorted(df[col].unique()):
        sub = df[df[col] == cid]
        age, inc, sp = sub["Age"].mean(), sub["Income"].mean(), sub["Spending"].mean()

        if cid == -1:
            info[cid] = dict(name="Noise / Outlier", color=GRAY, n=len(sub), age=age,
                             inc=inc, sp=sp, desc="Not part of any dense group.",
                             tip="Review separately.")
            continue

        name, desc, tip = PERSONA[(level_income(inc), level_spend(sp))]
        used[name] = used.get(name, 0) + 1
        if used[name] > 1:
            name = f"{name} #{used[name]}"

        info[cid] = dict(name=name, color=CLUSTER_PALETTE[idx % len(CLUSTER_PALETTE)],
                         n=len(sub), age=age, inc=inc, sp=sp, desc=desc, tip=tip)
        idx += 1
    return info


def label(cid, info):
    return f"C{cid} {info[cid]['name']}" if cid != -1 else "Noise"


# =============================================================================
# DATA
# =============================================================================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df = df.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Spending"})

    missing = [c for c in ["Age", "Income", "Spending", "Gender"] if c not in df.columns]
    if missing:
        raise ValueError("The CSV file is missing required columns: " + ", ".join(missing))

    df["Age_group"] = pd.cut(df["Age"], bins=[17, 25, 35, 50, 100], labels=["18-25", "26-35", "36-50", ">50"])
    df["Income_group"] = pd.cut(df["Income"], bins=[0, 40, 70, 200], labels=["Low", "Mid", "High"])
    df["Spending_group"] = pd.cut(df["Spending"], bins=[0, 40, 60, 100], labels=["Low", "Mid", "High"])
    return df


@st.cache_data
def build_scenarios(df):
    X1 = pd.DataFrame(StandardScaler().fit_transform(df[FITUR]), columns=FITUR, index=df.index)

    X2 = df[FITUR + ["Gender"]].copy()
    X2["Gender"] = X2["Gender"].map({"Female": 0, "Male": 1})
    X2 = pd.DataFrame(StandardScaler().fit_transform(X2), columns=X2.columns, index=df.index)

    X3 = pd.get_dummies(df[["Age_group", "Income_group", "Spending_group", "Gender"]], dtype=int)

    X4 = pd.DataFrame(StandardScaler().fit_transform(df[["Income", "Spending"]]),
                      columns=["Income", "Spending"], index=df.index)
    return {"S1": X1, "S2": X2, "S3": X3, "S4": X4}


@st.cache_data
def kmeans_grid(_scenarios, k_min, k_max):
    rows = []
    for nama, X in _scenarios.items():
        for k in range(k_min, k_max + 1):
            m = KMeans(n_clusters=k, n_init=10, random_state=42)
            lab = m.fit_predict(X)
            rows.append(dict(Skenario=nama, k=k, Inertia=m.inertia_,
                             Silhouette=silhouette_score(X, lab),
                             DBI=davies_bouldin_score(X, lab),
                             CH=calinski_harabasz_score(X, lab)))
    return pd.DataFrame(rows)


@st.cache_data
def dbscan_grid(_X):
    rows = []
    for eps in np.round(np.arange(0.2, 0.8, 0.05), 2):
        for ms in range(3, 9):
            lab = DBSCAN(eps=eps, min_samples=ms).fit_predict(_X)
            mask = lab != -1
            s = silhouette_score(_X[mask], lab[mask]) if (len(set(lab[mask])) >= 2 and mask.sum() > 50) else np.nan
            rows.append(dict(eps=eps, min_samples=ms, Silhouette=s))
    return pd.DataFrame(rows)


def metrik(X, lab):
    return dict(Silhouette=silhouette_score(X, lab),
                DBI=davies_bouldin_score(X, lab),
                CH=calinski_harabasz_score(X, lab))


# =============================================================================
# CHART HELPERS
# =============================================================================
def draw_scatter(ax, df, col, info, centroid=False, legend=True):
    for cid in sorted(df[col].unique()):
        sub = df[df[col] == cid]
        noise = cid == -1
        ax.scatter(sub["Income"], sub["Spending"], s=16 if noise else 23,
                   c=info[cid]["color"], marker="x" if noise else "o", alpha=.78,
                   edgecolor=info[cid]["color"] if noise else "white", linewidth=.5,
                   label=label(cid, info))
        if centroid and not noise:
            ax.scatter(sub["Income"].mean(), sub["Spending"].mean(), c=INK, marker="X",
                       s=78, edgecolor="white", linewidth=1.2, zorder=5)
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
    if legend:
        ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))


def metric_row(m):
    a, b, c = st.columns(3)
    kpi(a, "Silhouette · higher is better", f"{m['Silhouette']:.3f}", BLUE)
    kpi(b, "Davies-Bouldin · lower is better", f"{m['DBI']:.3f}", ORANGE)
    kpi(c, "Calinski-Harabasz · higher is better", f"{m['CH']:.0f}", GREEN)


def cluster_report(df, col, centroid=False):
    info = build_info(df, col)
    ids = sorted(info)
    valid = [i for i in ids if i != -1]
    total = len(df)

    # ---- Map + composition ----
    stitle("Segments")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(5.4, 3.4))
        draw_scatter(ax, df, col, info, centroid)
        ax.set_title("Income vs Spending")
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(3.5, 3.4))
        ax.pie([info[i]["n"] for i in ids], colors=[info[i]["color"] for i in ids],
               labels=[f"C{i}" for i in ids], autopct="%1.0f%%", pctdistance=.78,
               wedgeprops=dict(width=.42, edgecolor="white", linewidth=2),
               textprops=dict(fontsize=9, color=INK, weight="bold"))
        ax.text(0, 0, f"{total}", ha="center", va="center", fontsize=24, weight="bold", color=INK)
        ax.text(0, -.2, "customers", ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_title("Composition")
        show(fig)

    # ---- Key insights ----
    if valid:
        big = max(valid, key=lambda i: info[i]["n"])
        top = max(valid, key=lambda i: info[i]["sp"])
        young = min(valid, key=lambda i: info[i]["age"])

        inc_all = [info[j]["inc"] for j in valid]
        sp_all = [info[j]["sp"] for j in valid]
        z = lambda k: ((info[k]["inc"] - np.mean(inc_all)) / (np.std(inc_all) + 1e-9)
                       - (info[k]["sp"] - np.mean(sp_all)) / (np.std(sp_all) + 1e-9))
        gap = max(valid, key=z)

        chips = [
            ("Largest segment", big, f"{info[big]['n']} customers · {info[big]['n'] / total:.0%}"),
            ("Top spender", top, f"Spending score {info[top]['sp']:.0f}/100"),
        ]
        if z(gap) > 1:
            chips.append(("Untapped potential", gap,
                          f"Income ${info[gap]['inc']:.0f}k · Spending score {info[gap]['sp']:.0f}/100"))
        chips.append(("Youngest", young, f"Average age {info[young]['age']:.0f}"))

        stitle("Key insights")
        cols = st.columns(len(chips))
        for c, (k, cid, sub) in zip(cols, chips):
            chip(c, k, info[cid]["name"], sub, info[cid]["color"])

    # ---- Persona cards ----
    stitle("Customer personas")
    cols = st.columns(2)
    for n_, i in enumerate(ids):
        d = info[i]
        cols[n_ % 2].markdown(
            f'<div class="pc" style="--c:{d["color"]}">'
            f'<div class="n">{d["name"]}</div>'
            f'<div class="m">Cluster {i} · {d["n"]} customers · {d["n"] / total:.0%}</div>'
            f'<div class="st"><div><b>{d["age"]:.0f}</b><span>Age</span></div>'
            f'<div><b>${d["inc"]:.0f}k</b><span>Income</span></div>'
            f'<div><b>{d["sp"]:.0f}/100</b><span>Spending score</span></div></div>'
            f'<div class="d">{d["desc"]}</div>'
            f'<div class="tp">→ {d["tip"]}</div></div>',
            unsafe_allow_html=True,
        )

    if not valid:
        return info

    # ---- Profile comparison ----
    stitle("Profile comparison")
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.2 + .16 * len(valid)))
    for ax, f, t in zip(axes, FITUR, ["Average age", "Average income (k$)", "Average spending"]):
        vals = [df[df[col] == i][f].mean() for i in valid]
        bars = ax.barh([f"C{i}" for i in valid], vals, color=[info[i]["color"] for i in valid], height=.65)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontweight="bold", fontsize=9)
        ax.set_title(t)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    plt.tight_layout()
    show(fig)

    # ---- Gender + age ----
    g1, g2 = st.columns(2)
    with g1:
        share = (df[df[col].isin(valid)].groupby(col)["Gender"]
                 .value_counts(normalize=True).unstack().fillna(0) * 100)
        fem = share["Female"] if "Female" in share.columns else pd.Series(0, index=share.index)
        mal = share["Male"] if "Male" in share.columns else pd.Series(0, index=share.index)

        fig, ax = plt.subplots(figsize=(4.2, 2.0 + .16 * len(valid)))
        ax.barh([f"C{i}" for i in share.index], fem, color=GENDER_PALETTE["Female"], label="Female", height=.65)
        ax.barh([f"C{i}" for i in share.index], mal, left=fem, color=GENDER_PALETTE["Male"], label="Male", height=.65)
        ax.set_xlim(0, 100)
        ax.set_xlabel("%")
        ax.invert_yaxis()
        ax.set_title("Gender mix")
        ax.legend(ncol=2, fontsize=8.5, loc="lower right")
        show(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(4.2, 2.0 + .16 * len(valid)))
        data = [df[df[col] == i]["Age"].dropna() for i in valid]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=.6,
                        medianprops=dict(color=INK, linewidth=2),
                        whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY),
                        flierprops=dict(marker="o", markerfacecolor=GRAY, markersize=2.5, markeredgecolor="none"))
        for patch, i in zip(bp["boxes"], valid):
            patch.set_facecolor(info[i]["color"])
            patch.set_edgecolor("white")
        ax.set_yticks(range(1, len(valid) + 1))
        ax.set_yticklabels([f"C{i}" for i in valid])
        ax.set_xlabel("Age")
        ax.invert_yaxis()
        ax.set_title("Age distribution")
        show(fig)

    return info


# =============================================================================
# SIDEBAR + DATA
# =============================================================================
st.sidebar.markdown('<div class="eyebrow">Customer analytics</div>'
                    '<div style="font-size:1.25rem;font-weight:800;letter-spacing:-0.03em;margin-bottom:10px">'
                    'Mall Segmentation</div>', unsafe_allow_html=True)

upload = st.sidebar.file_uploader("Upload Mall_Customers.csv", type="csv")
sumber = upload if upload is not None else "Mall_Customers.csv"

try:
    df = load_data(sumber)
except FileNotFoundError:
    st.error("`Mall_Customers.csv` not found. Upload it in the sidebar or place it next to `app.py`.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

scenarios = build_scenarios(df)
X4 = scenarios["S4"]

halaman = st.sidebar.radio(
    "Page",
    ["1. Data & EDA", "2. Feature Engineering", "3. K-Means",
     "4. Hierarchical", "5. DBSCAN", "6. Model Comparison"],
    label_visibility="collapsed",
)
st.sidebar.caption("DMV Final Project B · Kayla · Tazkira · Rameyza")

# =============================================================================
# 1. EDA
# =============================================================================
if halaman.startswith("1."):
    # Editorial opening: a large narrative headline beside a compact data snapshot.
    total = len(df)
    avg_age = df["Age"].mean()
    avg_income = df["Income"].mean()
    avg_spend = df["Spending"].mean()
    female_share = (df["Gender"] == "Female").mean()
    miss, dup = int(df.isna().sum().sum()), int(df.duplicated().sum())

    hero_l, hero_r = st.columns([1.65, 1], gap="large")
    with hero_l:
        st.markdown('<div class="eyebrow">FIELD NOTES / 01 — THE AUDIENCE</div>', unsafe_allow_html=True)
        st.markdown('<div class="ptitle" style="font-size:3.35rem;max-width:620px">Getting to know<br>the customers.</div>', unsafe_allow_html=True)
        st.markdown('<div class="psub" style="margin: .9rem 0 1.3rem">Before building segments, let’s understand the people behind the shopping patterns — their age, income, spending habits, and how these variables relate.</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:.78rem;color:#A65E7C;letter-spacing:.1em;font-weight:700">DATASET STATUS</div><div style="font:600 1.05rem Lato;color:#493944;margin-top:5px">{"Clean and ready to explore" if miss == 0 and dup == 0 else "Needs a closer data check"}</div>', unsafe_allow_html=True)
    with hero_r:
        st.markdown('<div style="border-left:1px solid #E8DCE2;padding:5px 0 8px 22px;margin-top:12px">', unsafe_allow_html=True)
        st.markdown('<div class="eyebrow">AT A GLANCE</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="font:600 3.1rem Georgia;color:#493744;line-height:1.1">{total:,}</div><div style="font-size:.85rem;color:#766C6A;margin-bottom:20px">customers in the dataset</div>', unsafe_allow_html=True)
        st.markdown(f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:18px 12px"><div><div style="font-size:.7rem;color:#9A7A89;letter-spacing:.08em">AVERAGE AGE</div><div style="font-size:1.55rem;font-weight:700">{avg_age:.0f}</div></div><div><div style="font-size:.7rem;color:#9A7A89;letter-spacing:.08em">AVG. INCOME</div><div style="font-size:1.55rem;font-weight:700">${avg_income:.0f}k</div></div><div><div style="font-size:.7rem;color:#9A7A89;letter-spacing:.08em">AVG. SPENDING</div><div style="font-size:1.55rem;font-weight:700">{avg_spend:.0f}<span style="font-size:.8rem;color:#766C6A"> / 100</span></div></div><div><div style="font-size:.7rem;color:#9A7A89;letter-spacing:.08em">FEMALE SHARE</div><div style="font-size:1.55rem;font-weight:700">{female_share:.0%}</div></div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div style="height:1px;background:#EADFE3;margin:24px 0 30px"></div>', unsafe_allow_html=True)

    # Distribution gets the full visual stage rather than three equal dashboard cards.
    st.markdown('<div class="eyebrow">01 / THE SHAPE OF THE DATA</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.8rem Georgia;color:#493944;margin-bottom:4px">What does a typical customer look like?</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#766C6A;font-size:.92rem;margin-bottom:12px">The spread of age, annual income, and spending score across all customers.</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, feature in zip(axes, FITUR):
        sns.histplot(df[feature], kde=True, color=C_FITUR[feature], edgecolor="white", ax=ax)
        ax.set_title(feature, loc="left", fontsize=11, pad=12)
        ax.set_xlabel("")
        ax.set_ylabel("Customers" if feature == "Age" else "")
    plt.tight_layout(w_pad=2.5)
    show(fig)

    st.markdown('<div style="height:1px;background:#EADFE3;margin:24px 0 26px"></div>', unsafe_allow_html=True)
    # Two-column editorial spread: outlier commentary beside compact boxplots.
    out_l, out_r = st.columns([.85, 1.7], gap="large")
    with out_l:
        st.markdown('<div class="eyebrow">02 / LOOKING CLOSER</div>', unsafe_allow_html=True)
        st.markdown('<div style="font:600 1.65rem Georgia;color:#493944;line-height:1.2">A few customers sit far from the middle.</div>', unsafe_allow_html=True)
        notes = []
        for feature in FITUR:
            q1, q3 = df[feature].quantile([.25, .75]); iqr = q3-q1
            n_out = int(((df[feature] < q1-1.5*iqr) | (df[feature] > q3+1.5*iqr)).sum())
            if n_out: notes.append(f"{feature}: {n_out}")
        st.markdown('<p style="color:#766C6A;line-height:1.6">Outliers are reviewed, not automatically removed. Unusually high values may represent genuine high-income or high-spending customers.</p>', unsafe_allow_html=True)
        st.markdown(f'<div style="font-size:.82rem;color:#A65E7C;font-weight:700;letter-spacing:.04em">{(" · ".join(notes)) if notes else "NO OUTLIERS DETECTED"}</div>', unsafe_allow_html=True)
    with out_r:
        fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.45))
        for ax, feature in zip(axes, FITUR):
            sns.boxplot(x=df[feature], color=C_FITUR[feature], ax=ax, fliersize=3, linecolor=INK, linewidth=1)
            ax.set_title(feature, loc="left", fontsize=10)
            ax.set_xlabel("")
        plt.tight_layout()
        show(fig)

    st.markdown('<div style="height:1px;background:#EADFE3;margin:24px 0 26px"></div>', unsafe_allow_html=True)
    # Gender section: one large chart, with the statistical reading in a narrow rail.
    gen_l, gen_r = st.columns([1.65, 1], gap="large")
    with gen_l:
        st.markdown('<div class="eyebrow">03 / CUSTOMER PROFILE</div>', unsafe_allow_html=True)
        st.markdown('<div style="font:600 1.7rem Georgia;color:#493944">Does gender change the picture?</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7.2, 3.0))
        gm = df.groupby("Gender")[FITUR].mean().T
        gm.plot.bar(ax=ax, color=[GENDER_PALETTE.get(g, GRAY) for g in gm.columns], rot=0, width=.68)
        for cont in ax.containers: ax.bar_label(cont, fmt="%.0f", padding=2, fontsize=8)
        ax.set_xlabel(""); ax.set_ylabel("Average value"); ax.legend(title="")
        plt.tight_layout(); show(fig)
    with gen_r:
        cnt = df["Gender"].value_counts()
        fig, ax = plt.subplots(figsize=(3.3, 2.7))
        ax.pie(cnt, labels=cnt.index, colors=[GENDER_PALETTE.get(g, GRAY) for g in cnt.index], autopct="%1.0f%%", startangle=90, wedgeprops=dict(width=.38, edgecolor="white", linewidth=2), textprops=dict(weight="bold", fontsize=9))
        ax.set_title("Customer mix", loc="left", fontsize=10)
        plt.tight_layout(); show(fig)
        pv = {feature: mannwhitneyu(df.loc[df.Gender == "Male", feature], df.loc[df.Gender == "Female", feature], alternative="two-sided").pvalue for feature in FITUR}
        st.markdown('<div style="font-size:.72rem;letter-spacing:.08em;color:#A65E7C;font-weight:700;margin-top:5px">MANN–WHITNEY TEST</div>', unsafe_allow_html=True)
        for feature, value in pv.items():
            st.markdown(f'<div style="display:flex;justify-content:space-between;border-bottom:1px solid #F0E7EB;padding:5px 0;font-size:.88rem"><span>{feature}</span><b>p = {value:.3f}</b></div>', unsafe_allow_html=True)
    if all(value > .05 for value in pv.values()):
        takeaway("No significant gender difference was found across these features (all p > 0.05). Gender may be a weak basis for segmentation.")

    st.markdown('<div style="height:1px;background:#EADFE3;margin:24px 0 26px"></div>', unsafe_allow_html=True)
    # Age-group feature story.
    age_l, age_r = st.columns([.8, 1.8], gap="large")
    ag = df.groupby("Age_group", observed=True)[["Income", "Spending"]].mean()
    top_age, low_age = ag["Spending"].idxmax(), ag["Spending"].idxmin()
    with age_l:
        st.markdown('<div class="eyebrow">04 / AGE & BEHAVIOUR</div>', unsafe_allow_html=True)
        st.markdown('<div style="font:600 1.65rem Georgia;color:#493944;line-height:1.2">Age tells part of the story.</div>', unsafe_allow_html=True)
        st.markdown(f'<p style="color:#766C6A;line-height:1.6">The <b>{top_age}</b> group has the highest average spending score at <b>{ag.loc[top_age, "Spending"]:.0f}/100</b>. The lowest is <b>{low_age}</b>.</p>', unsafe_allow_html=True)
    with age_r:
        fig, ax = plt.subplots(figsize=(8.0, 3.0))
        ag.plot.bar(ax=ax, color=[C_FITUR["Income"], C_FITUR["Spending"]], rot=0, width=.7)
        for cont in ax.containers: ax.bar_label(cont, fmt="%.0f", padding=2, fontsize=8)
        ax.set_xlabel(""); ax.set_ylabel("Average value"); ax.legend(title="")
        plt.tight_layout(); show(fig)

    st.markdown('<div style="height:1px;background:#EADFE3;margin:24px 0 26px"></div>', unsafe_allow_html=True)
    # Closing spread: correlation matrix + a dominant scatter plot.
    st.markdown('<div class="eyebrow">05 / THE RELATIONSHIP</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.8rem Georgia;color:#493944;margin-bottom:5px">Income alone doesn’t explain spending.</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#766C6A;font-size:.92rem;margin-bottom:10px">Customers with similar incomes can still behave very differently — one reason segmentation can be useful.</div>', unsafe_allow_html=True)
    rel_l, rel_r = st.columns([.8, 2], gap="large")
    with rel_l:
        fig, ax = plt.subplots(figsize=(3.0, 2.8))
        sns.heatmap(df[FITUR].corr(), annot=True, fmt=".2f", cmap="crest", center=0, vmin=-1, vmax=1, ax=ax, cbar=False, annot_kws=dict(weight="bold"), linewidths=2, linecolor="white")
        ax.set_title("Correlation", loc="left", fontsize=10)
        plt.tight_layout(); show(fig)
    with rel_r:
        fig, ax = plt.subplots(figsize=(7.5, 3.1))
        sns.scatterplot(data=df, x="Income", y="Spending", hue="Gender", palette=GENDER_PALETTE, s=48, edgecolor="white", linewidth=.5, ax=ax)
        ax.legend(title="", frameon=False); ax.set_title("Income vs. spending score", loc="left", fontsize=10)
        plt.tight_layout(); show(fig)
    r_is = df[FITUR].corr().loc["Income", "Spending"]
    takeaway(f"The Income–Spending correlation is <b>{r_is:.2f}</b>. The spread suggests that income by itself does not neatly predict spending behaviour.")

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
elif halaman.startswith("2."):
    header("Step 2 / PREPARING THE DATA", "Building the feature space.", "How customer attributes are prepared before clustering.")
    page_lead("THE METHOD / 02", "Different inputs can create different customer groups.", "We compare four feature scenarios, then scale numeric values so distance-based models can compare them fairly.")

    sc = [
        ("S1", "Basic", "Age, Income, Spending", "Standardized"),
        ("S2", "Basic + Gender", "Age, Income, Spending, Gender", "Standardized"),
        ("S3", "Customer Profile", "Age / Income / Spending groups + Gender", "One-hot encoded"),
        ("S4", "Income + Spending", "Income, Spending", "Standardized"),
    ]
    st.markdown('<div class="eyebrow">01 / FOUR WAYS TO DESCRIBE A CUSTOMER</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.65rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:12px">The ingredients behind each scenario.</div>', unsafe_allow_html=True)
    for code, nama, fitur, ket in sc:
        left, right = st.columns([.28, 2.2], gap="large")
        with left:
            st.markdown(f'<div style="font:600 1.7rem Georgia;color:{SCENARIO_PALETTE[code]};padding-top:7px">{code}</div>', unsafe_allow_html=True)
        with right:
            st.markdown(f'<div style="display:flex;justify-content:space-between;gap:18px;align-items:baseline;border-bottom:1px solid #EADFE3;padding:7px 0 11px"><div><b style="font-size:1.03rem;color:#493944">{nama}</b><div style="color:#766C6A;font-size:.87rem;margin-top:3px">{fitur} · {ket}</div></div><div style="white-space:nowrap;color:#A65E7C;font-weight:700">{scenarios[code].shape[1]} dimensions</div></div>', unsafe_allow_html=True)

    editorial_rule()
    st.markdown('<div class="eyebrow">02 / MAKING THE SCALE FAIR</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.65rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:4px">Why standardization matters.</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#766C6A;font-size:.9rem;margin-bottom:12px">Income and spending use different numeric ranges. Standardization puts them on a comparable scale.</div>', unsafe_allow_html=True)
    raw = df[["Income", "Spending"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.5))
    for k in ["Income", "Spending"]:
        sns.kdeplot(raw[k], ax=axes[0], color=C_FITUR[k], fill=True, alpha=.2, linewidth=2, label=k)
        sns.kdeplot(X4[k], ax=axes[1], color=C_FITUR[k], fill=True, alpha=.2, linewidth=2, label=k)
    axes[0].set_title("Before · different scales")
    axes[1].set_title("After · comparable scales")
    for ax in axes:
        ax.legend()
        ax.set_xlabel("")
    plt.tight_layout()
    show(fig)
    takeaway("Distance-based algorithms need <b>comparable scales</b>.")

    editorial_rule()
    st.markdown('<div class="eyebrow">03 / CUSTOMER GROUPS</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.65rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:4px">Turning numbers into profiles.</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.4))
    palettes = {"Age_group": [BLUE, ORANGE, GREEN, PURPLE], "Income_group": [BLUE, ORANGE, GREEN],
                "Spending_group": [BLUE, ORANGE, GREEN]}
    for ax, col_ in zip(axes, ["Age_group", "Income_group", "Spending_group"]):
        cnt = df[col_].value_counts().sort_index()
        bars = ax.bar(cnt.index.astype(str), cnt.values, color=palettes[col_][:len(cnt)], width=.65)
        ax.bar_label(bars, padding=2, fontweight="bold")
        ax.set_title(col_.replace("_", " "))
    plt.tight_layout()
    show(fig)

# =============================================================================
# 3. K-MEANS
# =============================================================================
elif halaman.startswith("3."):
    header("Step 3 / PARTITIONING", "Finding the natural groups.", "K-Means tests different feature sets and cluster counts.")
    page_lead("THE MODEL / 03", "How many groups describe the customers best?", "We first compare model fit across scenarios. Then choose a feature set and cluster count to inspect the resulting customer profiles.")

    k_min, k_max = st.sidebar.slider("k range", 2, 12, (2, 10))
    hasil = kmeans_grid(scenarios, k_min, k_max)

    st.markdown('<div class="eyebrow">01 / SEARCHING FOR THE RIGHT K</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Two views of model fit.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        fig, ax = plt.subplots(figsize=(4.8, 2.8))
        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(d_["k"], d_["Inertia"], marker="o", lw=2, color=SCENARIO_PALETTE[n_], label=n_)
        ax.set_title("Elbow · inertia")
        ax.set_xlabel("k")
        ax.legend()
        show(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.2, 2.6))
        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(d_["k"], d_["Silhouette"], marker="o", lw=2, color=SCENARIO_PALETTE[n_], label=n_)
        ax.set_title("Silhouette score")
        ax.set_xlabel("k")
        ax.legend()
        show(fig)

    editorial_rule()
    st.markdown('<div class="eyebrow">02 / COMPARING THE SCENARIOS</div>', unsafe_allow_html=True)
    best = hasil.loc[hasil.groupby("Skenario")["Silhouette"].idxmax()].set_index("Skenario")
    left, center, right = st.columns([1, 2, 1])
    with center:
        fig, ax = plt.subplots(figsize=(4.8, 1.9))
        bars = ax.bar(best.index, best["Silhouette"],
                      color=[SCENARIO_PALETTE[s] for s in best.index], width=.48)
        ax.bar_label(
            bars,
            labels=[f"{v:.3f} · k={int(k_)}" for v, k_ in zip(best["Silhouette"], best["k"])],
            padding=2, fontweight="bold", fontsize=8
        )
        ax.set_ylim(0, best["Silhouette"].max() * 1.22)
        ax.set_title("Best silhouette per scenario", fontsize=9.5, pad=7)
        ax.tick_params(axis="both", labelsize=8)
        fig.tight_layout(pad=.7)
        show(fig)

    win = best["Silhouette"].idxmax()
    takeaway(f"Best: <b>{win}</b> with k = <b>{int(best.loc[win, 'k'])}</b> "
             f"(silhouette <b>{best.loc[win, 'Silhouette']:.3f}</b>). Extra features add noise.")

    editorial_rule()
    st.markdown('<div class="eyebrow">03 / EXPLORE THE FINAL MODEL</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Choose a scenario to inspect its segments.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    skn = c1.selectbox("Feature scenario", list(scenarios.keys()), index=3)
    k_final = c2.slider("Clusters (k)", 2, 12, 5)

    Xp = scenarios[skn]
    d_km = df.copy()
    d_km["Cluster"] = KMeans(n_clusters=k_final, n_init=10, random_state=42).fit_predict(Xp)

    metric_row(metrik(Xp, d_km["Cluster"]))
    cluster_report(d_km, "Cluster", centroid=True)

    st.download_button("Download results (CSV)", d_km.to_csv(index=False).encode("utf-8"),
                       "hasil_kmeans.csv", "text/csv")

# =============================================================================
# 4. HIERARCHICAL
# =============================================================================
elif halaman.startswith("4."):
    header("Step 4 / HIERARCHICAL", "Reading the family tree.", "A hierarchical view of customer similarity using Ward linkage.")
    page_lead("THE MODEL / 04", "Clusters emerge by joining similar customers.", "The dendrogram shows how observations merge. A distance cut determines the number of groups, which we can then profile.")
    st.markdown('<div class="eyebrow">01 / THE DENDROGRAM</div>', unsafe_allow_html=True)

    p = st.sidebar.slider("Dendrogram leaves", 5, 40, 20)
    garis = st.sidebar.slider("Cut-off distance", 1.0, 20.0, 7.0, .5)

    Z = linkage(X4, method="ward")
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    dendrogram(Z, truncate_mode="lastp", p=p, leaf_rotation=90, ax=ax, color_threshold=garis,
               above_threshold_color=GRAY)
    ax.axhline(garis, color=ORANGE, ls="--", lw=1.2)
    ax.set_title("Dendrogram")
    ax.set_ylabel("Distance")
    show(fig)

    n_cut = len(set(fcluster(Z, t=garis, criterion="distance")))
    takeaway(f"Cut at <b>{garis}</b> gives <b>{n_cut} clusters</b>.")

    editorial_rule()
    st.markdown('<div class="eyebrow">02 / BUILD THE SEGMENTS</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Turn the hierarchy into customer groups.</div>', unsafe_allow_html=True)
    n_cl = st.slider("Clusters to use", 2, 10, 5)
    d_hc = df.copy()
    d_hc["Cluster_H"] = AgglomerativeClustering(n_clusters=n_cl, linkage="ward").fit_predict(X4)

    metric_row(metrik(X4, d_hc["Cluster_H"]))
    cluster_report(d_hc, "Cluster_H")

# =============================================================================
# 5. DBSCAN
# =============================================================================
elif halaman.startswith("5."):
    header("Step 5 / DENSITY", "Finding the crowded neighbourhoods.", "DBSCAN groups customers by density and marks isolated observations as noise.")
    page_lead("THE MODEL / 05", "Not every customer needs to belong to a cluster.", "We inspect neighbourhood distances and parameter combinations before evaluating the resulting groups and noise points.")
    st.markdown('<div class="eyebrow">01 / CHOOSING THE PARAMETERS</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Where does the density begin to thin out?</div>', unsafe_allow_html=True)

    stitle("k-distance")
    ms_list = st.multiselect("min_samples", list(range(3, 11)), [4, 5, 7])
    if ms_list:
        fig, axes = plt.subplots(1, len(ms_list), figsize=(2.8 * len(ms_list), 2.3), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, ms in zip(axes, ms_list):
            dist, _ = NearestNeighbors(n_neighbors=ms).fit(X4).kneighbors(X4)
            ax.plot(np.sort(dist[:, -1]), color=BLUE, lw=2)
            ax.set_title(f"min_samples = {ms}")
            ax.set_xlabel("Points")
        axes[0].set_ylabel("k-distance")
        plt.tight_layout()
        show(fig)
        st.caption("Pick eps where the curve bends sharply.")

    stitle("Silhouette by eps × min_samples")
    grid = dbscan_grid(X4).pivot(index="min_samples", columns="eps", values="Silhouette")
    fig, ax = plt.subplots(figsize=(8.0, 2.6))
    sns.heatmap(grid, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False,
                linewidths=2, linecolor="white", annot_kws=dict(fontsize=8))
    show(fig)

    if grid.notna().any().any():
        r, e = np.unravel_index(np.nanargmax(grid.values), grid.shape)
        takeaway(f"Best: eps <b>{grid.columns[e]}</b>, min_samples <b>{grid.index[r]}</b> "
                 f"(silhouette <b>{grid.values[r, e]:.3f}</b>).")
    else:
        st.warning("No combination produced 2 or more clusters.")

    editorial_rule()
    st.markdown('<div class="eyebrow">02 / THE RESULTING MODEL</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Inspect the clusters and the noise.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    eps = c1.slider("eps", 0.1, 1.0, 0.3, 0.05)
    ms = c2.slider("min_samples", 3, 12, 7)

    d_db = df.copy()
    d_db["Cluster_DB"] = DBSCAN(eps=eps, min_samples=ms).fit_predict(X4)
    mask = d_db["Cluster_DB"] != -1
    n_cl = d_db.loc[mask, "Cluster_DB"].nunique()

    a, b, c = st.columns(3)
    kpi(a, "Clusters", n_cl, BLUE)
    kpi(b, "Noise", f"{(~mask).sum()} · {(~mask).mean():.0%}", ORANGE)
    if n_cl >= 2 and mask.sum() > 1:
        kpi(c, "Silhouette (without noise)",
            f"{silhouette_score(X4[mask], d_db.loc[mask, 'Cluster_DB']):.3f}", GREEN)
    else:
        kpi(c, "Silhouette", "–", GRAY)
        st.warning("Fewer than 2 clusters. Adjust eps or min_samples.")

    cluster_report(d_db, "Cluster_DB")

    if (~mask).mean() > .2:
        takeaway("Over <b>20% noise</b>: the silhouette score may look better than it really is.")

# =============================================================================
# 6. MODEL COMPARISON
# =============================================================================
else:
    header("Step 6 / THE VERDICT", "Three models, one comparison.", "A side-by-side evaluation using the same Income + Spending feature set.")
    page_lead("THE RESULTS / 06", "Which algorithm gives the most useful segmentation?", "We compare internal validation scores, visual separation, and the customer profiles produced by each method. DBSCAN noise is treated separately in its score calculation.")

    k = st.sidebar.slider("k (K-Means & Hierarchical)", 2, 10, 5)
    eps = st.sidebar.slider("eps (DBSCAN)", 0.1, 1.0, 0.3, 0.05)
    ms = st.sidebar.slider("min_samples (DBSCAN)", 3, 12, 7)

    d = df.copy()
    d["K-Means"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X4)
    d["Hierarchical"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X4)
    d["DBSCAN"] = DBSCAN(eps=eps, min_samples=ms).fit_predict(X4)

    res = {"K-Means": metrik(X4, d["K-Means"]), "Hierarchical": metrik(X4, d["Hierarchical"])}
    mask = d["DBSCAN"] != -1
    if d.loc[mask, "DBSCAN"].nunique() >= 2 and mask.sum() > 1:
        res["DBSCAN"] = metrik(X4[mask], d.loc[mask, "DBSCAN"])
    noise_pct = (~mask).mean() * 100

    st.markdown('<div class="eyebrow">01 / MODEL PERFORMANCE</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">Three metrics, three perspectives.</div>', unsafe_allow_html=True)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.4))
    for ax, (key, judul, arah) in zip(axes, [("Silhouette", "Silhouette", "higher is better"),
                                              ("DBI", "Davies-Bouldin", "lower is better"),
                                              ("CH", "Calinski-Harabasz", "higher is better")]):
        vals = [res[m][key] for m in res]
        bars = ax.bar(list(res), vals, color=[MODEL_PALETTE[m] for m in res], width=.52, alpha=.88)
        ax.tick_params(axis="x", labelsize=8)
        ax.bar_label(bars, fmt="%.2f" if key != "CH" else "%.0f", padding=2, fontweight="bold")
        ax.set_title(judul, fontsize=9.5)
        ax.text(.5, 1.01, arah, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.5, color=MUTED)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    plt.tight_layout()
    show(fig)
    if "DBSCAN" in res:
        st.caption(f"DBSCAN scores exclude {noise_pct:.0f}% noise.")

    editorial_rule()
    st.markdown('<div class="eyebrow">02 / THE SHAPE OF EACH SEGMENTATION</div>', unsafe_allow_html=True)
    st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">What the algorithms actually separate.</div>', unsafe_allow_html=True)
    cols = st.columns(3, gap="medium")
    for col, m in zip(cols, ["K-Means", "Hierarchical", "DBSCAN"]):
        with col:
            info = build_info(d, m)
            fig, ax = plt.subplots(figsize=(3.15, 2.55))
            draw_scatter(ax, d, m, info, legend=False)
            ax.set_title(m, pad=8)
            ax.tick_params(labelsize=8)
            fig.tight_layout(pad=1.1)
            show(fig)
            legend_items = "".join(
                f'<span><b style="color:{info[cid]["color"]}">●</b> {info[cid]["name"]} ({info[cid]["n"]})</span>'
                for cid in sorted(info)
            )
            col.markdown(f'<div class="comp-legend">{legend_items}</div>', unsafe_allow_html=True)

    if res:
        editorial_rule()
        st.markdown('<div class="eyebrow">03 / THE TAKEAWAY</div>', unsafe_allow_html=True)
        st.markdown('<div style="font:600 1.6rem Playfair Display,Georgia,serif;color:#493944;margin-bottom:8px">A winner for each measure.</div>', unsafe_allow_html=True)
        best_sil = max(res, key=lambda m: res[m]["Silhouette"])
        best_dbi = min(res, key=lambda m: res[m]["DBI"])
        best_ch = max(res, key=lambda m: res[m]["CH"])
        cols = st.columns(3)
        chip(cols[0], "Silhouette", best_sil, f"{res[best_sil]['Silhouette']:.3f}", MODEL_PALETTE[best_sil])
        chip(cols[1], "Davies-Bouldin", best_dbi, f"{res[best_dbi]['DBI']:.3f}", MODEL_PALETTE[best_dbi])
        chip(cols[2], "Calinski-Harabasz", best_ch, f"{res[best_ch]['CH']:.0f}", MODEL_PALETTE[best_ch])

    takeaway("For marketing, <b>K-Means with k = 5</b> is the most practical: clear segments, no noise.")
