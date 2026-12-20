import base64
import io
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import mannwhitneyu
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster, set_link_color_palette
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

# Pastel trio: pink, blue and green, each in light-to-dark shades so groups stay distinguishable.
PINK = "#E7A9BE"
ROSE = "#D98FA9"
PINK_L = "#F5CBD9"
PINK_D = "#C87596"
PINK_DD = "#B65F84"
BLUE = "#AFCBE8"
BLUE_L = "#C4DAF0"
BLUE_D = "#7FA8D1"
BLUE_DD = "#5F8BB8"
GREEN = "#B6D5B5"
GREEN_L = "#D3E8D2"
GREEN_D = "#8CBF8E"
GREEN_DD = "#6E9A78"
GRAY = "#9CA3AF"  # neutral gray: noise points and neutral lines, apart from the pastel cluster hues

CLUSTER_PALETTE = [ROSE, BLUE, GREEN, BLUE_D, PINK_L, GREEN_D, PINK_DD, BLUE_L, GREEN_L]
DENDRO_PALETTE = [BLUE_D, PINK_D, GREEN_D, BLUE_DD, ROSE, GREEN_DD, BLUE, PINK, "#9BC7A0", "#9DC0E6"]

FITUR = ["Age", "Income", "Spending"]
C_FITUR = {"Age": PINK, "Income": BLUE, "Spending": GREEN}
GENDER_PALETTE = {"Female": PINK, "Male": BLUE}
# One pastel per feature scenario; S4 is a deeper rose so all four lines stay apart.
SCENARIO_PALETTE = {"S1": PINK, "S2": BLUE, "S3": GREEN, "S4": PINK_DD}
SC_NAMES = {"S1": "S1 · Basic", "S2": "S2 · Basic + Gender", "S3": "S3 · Customer Profile", "S4": "S4 · Income + Spending"}
# Model colors: blue, pink and green (DBSCAN is also hatched).
MODEL_PALETTE = {"K-Means": "#9BBFE3", "Hierarchical": "#EDB3C7", "DBSCAN": "#A5CBA4"}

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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --ink: #332B2D;
    --ink-2: #51464A;
    --muted: #766C6A;
    --hairline: #ECE6EA;
    --surface: #FFFFFF;
    --canvas: #FBFAFC;
    --accent: #C87596;
    --radius: 14px;
    --shadow: 0 1px 2px rgba(60, 40, 52, .04), 0 4px 14px rgba(60, 40, 52, .035);
}

/* ---------- Base ---------- */
html, body, .stApp, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif;
    color: var(--ink);
    -webkit-font-smoothing: antialiased;
}
.stApp { background: var(--canvas); }
#MainMenu, footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] {
    max-width: 1240px;
    padding-top: 1.6rem;
    padding-bottom: 4rem;
}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
    background: #F8F5F9;
}
[data-testid="stSidebar"] { border-right: 1px solid #EFE8EE; }
[data-testid="stSidebar"] .brand {
    display: flex; align-items: center; gap: 10px; margin: 2px 0 6px;
}
[data-testid="stSidebar"] .brand .logo {
    width: 34px; height: 34px; border-radius: 10px; display: flex;
    align-items: center; justify-content: center; font-size: 1.05rem;
    background: linear-gradient(135deg, #F3D3DF 0%, #D6E5F4 100%);
    border: 1px solid #FFFFFF; box-shadow: 0 1px 4px rgba(60, 40, 52, .08);
}
[data-testid="stSidebar"] .brand .nm {
    font-size: 1.02rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.15;
}
[data-testid="stSidebar"] .brand .sb {
    font-size: .68rem; color: #927C85; letter-spacing: .1em;
    text-transform: uppercase; font-weight: 600;
}
[data-testid="stSidebar"] .eyebrow {
    color: #927C85; font-size: .66rem; font-weight: 700;
    letter-spacing: .12em; text-transform: uppercase; margin: 18px 0 7px;
}
[data-testid="stSidebar"] .meta {
    display: inline-flex; gap: 6px; flex-wrap: wrap; margin-top: 6px;
}
[data-testid="stSidebar"] .meta span {
    font-size: .72rem; color: #5D4F55; background: #FFFFFF;
    border: 1px solid #EBE3E8; border-radius: 999px; padding: 2px 9px;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: #FFFFFF; border: 1px dashed #DDCFD5; border-radius: 12px;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] input { background: #FFFFFF !important; }

/* Navigation as a clean list instead of radio dots */
[data-testid="stSidebar"] [role="radiogroup"] { gap: 3px; }
[data-testid="stSidebar"] [role="radiogroup"] label {
    border-radius: 10px; padding: .45rem .7rem; margin: 0;
    border: 1px solid transparent; width: 100%;
    transition: background .15s ease, border-color .15s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
[data-testid="stSidebar"] [role="radiogroup"] label p {
    font-size: .88rem; font-weight: 500; color: #51464A;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: #F1EAF0; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #FFFFFF; border-color: #EADDE4;
    box-shadow: 0 1px 3px rgba(60, 40, 52, .06);
    border-left: 3px solid var(--accent);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: #332B2D; font-weight: 650;
}

/* ---------- Page header ---------- */
[data-testid="stMainBlockContainer"] h1 {
    color: #332B2D; font-size: 2.05rem; font-weight: 700;
    letter-spacing: -.04em; line-height: 1.16; margin: 0 0 .5rem 0; padding: 0 0 1.1rem 0;
    border-bottom: 1px solid var(--hairline);
}

/* ---------- Section titles ---------- */
.stitle {
    display: flex; align-items: center; gap: 10px;
    font-size: 1.1rem; font-weight: 680; letter-spacing: -.02em;
    margin: 2.2rem 0 1rem 0; color: #40363A;
}
.stitle::before {
    content: ""; width: 4px; height: 18px; border-radius: 4px;
    background: linear-gradient(180deg, #E7A9BE, #AFCBE8);
}
.stitle::after { content: ""; flex: 1; height: 1px; background: var(--hairline); }
.stitle { min-height: 30px; line-height: 1.2; }
.stitle > span:not(.sb) { min-width: 0; }
/* Circular icon badge in front of each section title, same look as the metric cards */
.stitle .sb {
    width: 30px; height: 30px; flex: none; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--c) 70%, white);
    border: 1.5px solid color-mix(in srgb, var(--c) 82%, #332B2D);
}
.stitle .sb svg {
    width: 16px; height: 16px; flex: none; stroke: #332B2D; fill: none;
    stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round;
}

/* ---------- Cards ---------- */
.kpi {
    min-height: 108px; padding: 16px 17px 14px; margin: 0 0 10px; box-sizing: border-box; min-width: 0;
    background: var(--surface); border: 1px solid var(--hairline); border-radius: var(--radius);
    box-shadow: var(--shadow); transition: transform .15s ease, box-shadow .15s ease;
}
.kpi:hover { transform: translateY(-1px); box-shadow: 0 2px 4px rgba(60,40,52,.05), 0 8px 20px rgba(60,40,52,.05); }
.kpi .bar { width: 26px; height: 4px; border-radius: 8px; margin-bottom: 12px; }
.kpi .v { font-size: 1.75rem; font-weight: 700; letter-spacing: -.04em; line-height: 1.12; color: #332B2D; white-space: nowrap; }
.kpi .l { font-size: .78rem; color: #766C6A; margin-top: 6px; line-height: 1.35; overflow-wrap: normal; word-break: normal; }
.kpi-m { min-height: 150px; }

/* Metric cards with a circular icon badge */
.kpi-ic { display: flex; align-items: center; gap: 12px; padding: 14px 14px; }
.kpi-ic .v { font-size: clamp(1.25rem, 1.7vw, 1.6rem); }
.kpi .badge {
    width: 42px; height: 42px; flex: none; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--c) 70%, white);
    border: 1.5px solid color-mix(in srgb, var(--c) 82%, #332B2D);
}
.kpi .badge svg {
    width: 21px; height: 21px; stroke: #332B2D; fill: none;
    stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round;
}
.kpi .body { min-width: 0; flex: 1 1 auto; }

/* Cards that sit side by side share one height */
[data-testid="stHorizontalBlock"] { align-items: stretch; }
[data-testid="stColumn"] > [data-testid="stVerticalBlock"] { height: 100%; }
[data-testid="stElementContainer"]:has(.kpi, .chip) { height: 100%; }
[data-testid="stElementContainer"]:has(.kpi, .chip) > *,
[data-testid="stElementContainer"]:has(.kpi, .chip) [data-testid="stMarkdownContainer"] { height: 100%; }
.kpi, .chip { height: 100%; margin-bottom: 0; }

.chip {
    min-height: 100px; padding: 13px 14px 14px; margin: 0 0 10px;
    background: var(--surface); border: 1px solid var(--hairline);
    border-left: 3px solid var(--c); border-radius: 12px; box-shadow: var(--shadow);
}
.chip .k { font-size: .78rem; font-weight: 600; color: #8A7881; }
.chip .t { font-size: 1rem; font-weight: 680; margin: 6px 0 3px; color: #40363A; }
.chip .s { font-size: .79rem; color: #766C6A; line-height: 1.4; }

/* Marker-pen highlight in each segment's own pastel */
.hl {
    background: linear-gradient(transparent 56%, var(--c) 56%);
    padding: 0 3px; border-radius: 2px; font-weight: 700; color: #332B2D;
}

/* Key insights: icon circle + short role phrase, two loose columns */
.kf-wrap { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 22px 56px; margin: 6px 0 4px; max-width: 860px; }
.kf { display: flex; align-items: flex-start; gap: 14px; }
.kf .ic {
    width: 42px; height: 42px; flex: none; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: color-mix(in srgb, var(--c) 38%, white);
}
.kf .ic svg { width: 21px; height: 21px; stroke: #4A3E43; fill: none; stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round; }
.kf .n { font-size: 1.12rem; font-weight: 700; letter-spacing: -.02em; line-height: 1.25; color: #332B2D; }
.kf .w { margin-top: 2px; font-size: .9rem; font-weight: 600; color: #51464A; }
.kf .d { font-size: .82rem; color: #766C6A; margin-top: 2px; line-height: 1.45; }
@media (max-width: 800px) { .kf-wrap { grid-template-columns: 1fr; } }

/* Key takeaways: circular icon badge, same look as the metric cards */
.kf-tk { max-width: none; gap: 24px 56px; }
.kf-tk .ic {
    background: color-mix(in srgb, var(--c) 70%, white);
    border: 1.5px solid color-mix(in srgb, var(--c) 82%, #332B2D);
}
.kf-tk .ic svg { stroke: #332B2D; }
.kf-tk .n { font-size: 1.05rem; }
.kf-tk .w { font-size: .92rem; }

/* Overview findings: left accent border, no fill */
.fd-wrap { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px 40px; margin: 6px 0 6px; }
.fd { border-left: 3px solid var(--c); padding: 2px 0 2px 14px; min-width: 0; }
.fd .k { font-size: .78rem; font-weight: 700; color: #8A7881; }
.fd .t { font-size: .88rem; color: #51464A; line-height: 1.5; margin-top: 3px; overflow-wrap: anywhere; }
.fd .t b { color: #332B2D; font-weight: 650; }
@media (max-width: 800px) { .fd-wrap { grid-template-columns: 1fr; } }

/* Personas: a roster with size and mini meters, no boxes or dividers */
.roster { display: flex; flex-direction: column; gap: 24px; margin: 6px 0 4px; }
.pr {
    display: grid; grid-template-columns: minmax(220px, 1.6fr) 190px minmax(250px, 2.2fr);
    gap: 14px 26px; align-items: center;
}
.pr .nm { font-size: 1.06rem; color: #40363A; }
.pr .ds { font-size: .83rem; color: #766C6A; margin-top: 5px; line-height: 1.45; }
.pr .sz b { display: block; font-size: 1.65rem; font-weight: 700; letter-spacing: -.035em; line-height: 1.05; color: #332B2D; }
.pr .sz span { display: block; font-size: .76rem; color: #766C6A; white-space: nowrap; }
.pr .mts { display: grid; grid-template-columns: 70px 80px 1fr; gap: 20px; align-items: end; }
.st1 span { display: block; font-size: .76rem; color: #766C6A; margin-bottom: 3px; }
.st1 b { font-size: 1.02rem; font-weight: 650; color: #40363A; white-space: nowrap; }
.mt .mh { display: flex; justify-content: space-between; font-size: .76rem; color: #766C6A; margin-bottom: 5px; }
.mt .mh b { color: #40363A; font-weight: 650; }
.mt .tr { height: 7px; border-radius: 99px; background: #E8E0E5; overflow: hidden; }
.mt .tr i { display: block; height: 100%; border-radius: 99px; }
@media (max-width: 800px) {
    .rd { grid-template-columns: 1fr; gap: 2px; }
    .pr { grid-template-columns: 1fr; }
}

/* Persona cards keep a distinct color per cluster (left accent only) */
.pc {
    padding: 16px 17px 17px 18px; background: var(--surface);
    border: 1px solid var(--hairline); border-left: 5px solid var(--c);
    border-radius: 14px; margin: 0 0 14px; box-shadow: var(--shadow);
}
.pc .n { font-size: 1.08rem; font-weight: 700; color: #40363A; display: flex; align-items: center; gap: 8px; }
.pc .n::before {
    content: ""; width: 10px; height: 10px; border-radius: 50%; background: var(--c);
    box-shadow: 0 0 0 3px color-mix(in srgb, var(--c) 28%, white);
}
.pc .m { font-size: .75rem; color: #766C6A; margin-top: 4px; padding-left: 18px; }
.pc .st {
    display: flex; flex-wrap: wrap; gap: 26px; margin: 12px 0 9px;
}
.pc .st b { display: block; font-size: 1.22rem; font-weight: 700; color: #66515A; line-height: 1.15; }
.pc .st span { font-size: .76rem; color: #766C6A; }
.pc .d { font-size: .85rem; line-height: 1.55; color: #51464A; }

/* Feature engineering: compact comparison tables */
.fe { margin: 2px 0 6px; --cols: minmax(170px, 1.2fr) minmax(220px, 2fr) minmax(120px, 1fr) 96px; }
.fe-h, .fe-r {
    display: grid; grid-template-columns: var(--cols);
    gap: 6px 22px; align-items: center; padding: 11px 4px;
}
.fe-h { font-size: .78rem; font-weight: 600; color: #8A7881; padding-bottom: 8px; border-bottom: 1px solid #E6DEE3; }
.fe-r { font-size: .9rem; color: #51464A; border-bottom: 1px solid #F2EDF0; }
.fe-r:last-child { border-bottom: 0; }
.fe-r .k { display: flex; align-items: center; gap: 10px; font-weight: 650; color: #40363A; }
.fe-r .k span {
    min-width: 30px; height: 22px; padding: 0 6px; border-radius: 6px; font-size: .7rem; font-weight: 750;
    display: inline-flex; align-items: center; justify-content: center; color: #51464A;
    background: color-mix(in srgb, var(--c) 40%, white);
}
.fe-r .k i { width: 9px; height: 9px; border-radius: 50%; background: var(--c); flex: none; }
.fe-r .sm { font-size: .84rem; color: #766C6A; line-height: 1.45; }
.fe-r .us { text-align: right; font-size: .82rem; font-weight: 650; color: #66515A; }
.fe-h .dm, .fe-r .dm { text-align: right; }
.fe-r .dm { font-size: 1.15rem; font-weight: 700; color: #332B2D; }
@media (max-width: 800px) {
    .fe-h { display: none; }
    .fe-r { grid-template-columns: 1fr 1fr; }
}

/* Small interpretation line inside a metric card */
.kpi .h { font-size: .74rem; color: #8A7881; margin-top: 4px; line-height: 1.35; }

/* Workflow strip on the overview page */
.path { display: flex; flex-wrap: wrap; gap: 14px 44px; margin: 2px 0 8px; }
.path .gl { font-size: .78rem; color: #8A7881; margin-bottom: 6px; }
.path .pi { display: flex; flex-wrap: wrap; gap: 6px 20px; }
.path .pi span { font-size: .9rem; font-weight: 600; color: #40363A; }
.path .pi b { margin-right: 7px; color: var(--accent); font-weight: 700; }

/* Map summary rows */
.mapsum { display: flex; flex-direction: column; gap: 15px; margin: 4px 0 6px; }
.mr { display: grid; grid-template-columns: 62px minmax(180px, 1.5fr) minmax(210px, 1.3fr); gap: 6px 22px; align-items: center; }
.mr .cid { display: flex; align-items: center; gap: 8px; font-size: .9rem; font-weight: 700; color: #40363A; }
.mr .cid i { width: 10px; height: 10px; border-radius: 50%; background: var(--c); flex: none; }
.mr .tx b { display: block; font-size: .98rem; font-weight: 650; color: #332B2D; }
.mr .tx span { font-size: .82rem; color: #766C6A; }
.mr .ps { font-size: .9rem; font-weight: 600; color: #40363A; }
.mr .ps span { display: block; font-size: .8rem; font-weight: 400; color: #766C6A; }
@media (max-width: 800px) {
    .mr { grid-template-columns: 1fr; }
}

/* Sidebar glossary */
[data-testid="stSidebar"] [data-testid="stExpander"] {
    background: #FFFFFF; border: 1px solid #EBE3E8; border-radius: 12px;
}
[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: .88rem; font-weight: 600; }
[data-testid="stSidebar"] [data-testid="stExpander"] [data-testid="stMarkdownContainer"] p {
    font-size: .8rem; line-height: 1.5; color: #51464A; margin-bottom: .55rem;
}

/* Takeaway callout */
.take {
    background: transparent; border: 0; border-left: 4px solid #C87596;
    border-radius: 0; box-shadow: none;
    color: #51464A; padding: 6px 0 6px 15px; margin: 14px 0 10px;
    font-size: .9rem; line-height: 1.55;
}
.take b { font-weight: 680; color: #493944; }

/* Gender row: three cards that always share one height */
.gr {
    display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.7fr) minmax(0, 1.6fr);
    gap: 20px; align-items: stretch; margin: 4px 0 8px;
}
.gc {
    display: flex; align-items: center; justify-content: center; min-width: 0; box-sizing: border-box;
    padding: 10px 12px; background: var(--surface); border: 1px solid var(--hairline);
    border-radius: 14px; box-shadow: var(--shadow);
}
.gc img { display: block; max-width: 100%; height: auto; }
.gc.gt { padding: 12px 18px; align-items: stretch; justify-content: stretch; }
.gc.gt .fe { display: flex; flex-direction: column; width: 100%; margin: 0; }
.gc.gt .fe-r { flex: 1; }
@media (max-width: 800px) { .gr { grid-template-columns: 1fr; } }

/* ---------- Charts as cards ---------- */
[data-testid="stPlotlyChart"], [data-testid="stPyplot"] { border-radius: 12px; }
[data-testid="stImage"] img {
    background: #FFFFFF; border: 1px solid var(--hairline); border-radius: 14px;
    box-shadow: var(--shadow); padding: 10px 12px; box-sizing: border-box; max-width: 100%;
}
.comp-legend {
    font-size: .74rem; line-height: 1.5; color: #766C6A; min-height: 96px;
    padding: 9px 10px; border-top: 1px solid #EEE7EA;
}
.comp-legend span { display: inline-block; margin: 1px 8px 2px 0; white-space: nowrap; }

/* ---------- Controls ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 10px; border: 1px solid #DED3D8; color: #493944;
    background: #FFFFFF; font-weight: 620; padding: .5rem 1rem;
    box-shadow: 0 1px 2px rgba(60, 40, 52, .04);
    transition: border-color .15s ease, background .15s ease, transform .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: #C87596; color: #493944; background: #FFFAFC; transform: translateY(-1px);
}
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"] > div { border-radius: 10px !important; }
[data-testid="stSlider"] [data-baseweb="slider"] { padding-top: .25rem; }
[data-testid="stSlider"] label p, [data-testid="stSelectbox"] label p,
[data-testid="stMultiSelect"] label p { font-size: .82rem; font-weight: 600; color: #51464A; }
[data-testid="stMultiSelect"] [data-baseweb="tag"] { border-radius: 7px; }
[data-testid="stCaptionContainer"] { color: #8A7881; }
[data-testid="stAlert"] { border-radius: 12px; }

@media (max-width: 800px) {
    [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
    [data-testid="stMainBlockContainer"] h1 { font-size: 1.7rem; }
    .kpi { min-height: 96px; padding: 12px; }
    .kpi .v { font-size: 1.45rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# UI HELPERS
# =============================================================================
def title_case(text):
    """Apply readable Title Case while preserving common technical names."""
    value = str(text).title()
    replacements = {
        "Eda": "EDA", "Dbscan": "DBSCAN", "K-Means": "K-Means",
        "Csv": "CSV", "Kde": "KDE", "Eps": "eps",
        "Min_Samples": "min_samples", "Vs": "vs",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    # Short connecting words stay lowercase inside a heading.
    value = re.sub(r"(?<=\S) (And|Or|By|To|Of|In|For|With|Per) ",
                   lambda m: f" {m.group(1).lower()} ", value)
    return value


def header(step, title, sub=None):
    # Main heading only: no kicker or breadcrumb above it, and no subtitle.
    # step and sub remain in the signature so existing page calls stay unchanged.
    st.title(title_case(title))


SECTION_SVG = {
    "pie": '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5V12h8.5"/>',
    "pin": '<path d="M12 21s6-5.5 6-10a6 6 0 0 0-12 0c0 4.5 6 10 6 10z"/><circle cx="12" cy="11" r="2"/>',
    "bulb": '<path d="M9 18h6M10 21h4"/><path d="M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z"/>',
    "person": '<circle cx="12" cy="8" r="3.5"/><path d="M5 20c0-4 3-6 7-6s7 2 7 6"/>',
    "bars": '<path d="M5 20v-8M12 20V5M19 20v-11"/>',
    "flow": '<circle cx="5" cy="12" r="2"/><circle cx="19" cy="12" r="2"/><path d="M7 12h10M14 9l3 3-3 3"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.4"/>',
    "group": '<circle cx="9" cy="8" r="3"/><path d="M3 19c0-3.3 2.7-5.5 6-5.5s6 2.2 6 5.5"/>'
             '<path d="M16 5.3a3 3 0 0 1 0 5.4M18 14c2 .7 3 2.4 3 5"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2.5"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "scatter": '<path d="M4 4v16h16"/><circle cx="9" cy="14" r="1.5"/><circle cx="14" cy="10" r="1.5"/>'
               '<circle cx="18" cy="15" r="1.5"/>',
    "sliders": '<path d="M4 8h10M18 8h2M4 16h2M10 16h10"/><circle cx="16" cy="8" r="2"/><circle cx="8" cy="16" r="2"/>',
    "tiles": '<rect x="4" y="4" width="7" height="7" rx="1.5"/><rect x="13" y="4" width="7" height="7" rx="1.5"/>'
             '<rect x="4" y="13" width="7" height="7" rx="1.5"/><rect x="13" y="13" width="7" height="7" rx="1.5"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3.5"/>',
    "curve": '<path d="M4 4v16h16"/><path d="M6 17c4 0 6-1 8-4s3-6 5-7"/>',
    "grid": '<path d="M4 4h16v16H4zM4 10h16M4 15h16M10 4v16M15 4v16"/>',
    "cog": '<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1'
           'M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/>',
    "gauge": '<path d="M4 16a8 8 0 0 1 16 0"/><path d="M12 16l4-5"/>',
    "layers": '<path d="M12 4l8 4-8 4-8-4z"/><path d="M4 12l8 4 8-4M4 16l8 4 8-4"/>',
    "trophy": '<path d="M8 4h8v5a4 4 0 0 1-8 0z"/><path d="M8 6H5a3 3 0 0 0 3 4M16 6h3a3 3 0 0 1-3 4M12 13v4M9 20h6"/>',
    "ok": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/>',
    "dot": '<circle cx="12" cy="12" r="3"/>',
}
# Section title -> (icon, pastel). Colors rotate through blue, pink and green.
SECTION_ICONS = {
    "Segments": ("pie", BLUE), "Map summary": ("pin", PINK), "Key insights": ("bulb", GREEN),
    "Customer personas": ("person", BLUE), "Profile comparison": ("bars", PINK),
    "Workflow": ("flow", BLUE), "Key takeaways": ("check", GREEN),
    "Distributions": ("bars", BLUE), "Outliers": ("alert", PINK), "Gender": ("group", GREEN),
    "Age groups": ("calendar", PINK), "Relationships": ("scatter", GREEN),
    "Standardization": ("sliders", BLUE), "Groups for profiling": ("tiles", PINK),
    "Final model": ("target", GREEN), "Neighbor distance (k-distance)": ("curve", BLUE),
    "Silhouette by eps × min_samples": ("grid", PINK), "Model": ("cog", GREEN),
    "Parameters": ("sliders", PINK), "Scores": ("gauge", BLUE), "Segmentation by model": ("layers", PINK),
    "Winner per metric": ("trophy", GREEN), "Recommendation": ("ok", BLUE),
}


def stitle(text):
    icon, color = SECTION_ICONS.get(text, ("dot", BLUE))
    badge = f'<span class="sb" style="--c:{color}"><svg viewBox="0 0 24 24">{SECTION_SVG[icon]}</svg></span>'
    st.markdown(f'<div class="stitle">{badge}<span>{title_case(text)}</span></div>', unsafe_allow_html=True)


def takeaway(text):
    st.markdown(f'<div class="take">{text}</div>', unsafe_allow_html=True)


KPI_ICONS = {
    "users": '<circle cx="9" cy="8" r="3"/><path d="M3 19c0-3.3 2.7-5.5 6-5.5s6 2.2 6 5.5"/>'
             '<path d="M16 5.3a3 3 0 0 1 0 5.4M18 14c2 .7 3 2.4 3 5"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2.5"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "cash": '<rect x="2.5" y="6.5" width="19" height="11" rx="2.5"/><circle cx="12" cy="12" r="2.5"/>',
    "bag": '<path d="M6 8h12l1 12H5L6 8z"/><path d="M9 8V7a3 3 0 0 1 6 0v1"/>',
    "female": '<circle cx="12" cy="9" r="5"/><path d="M12 14v7M9 18h6"/>',
}


def kpi(col, label, value, color=ACCENT, icon=None, hint=None):
    extra = f'<div class="h">{hint}</div>' if hint else ""
    if icon:
        # Icon sits in a circular badge so the metric reads at a glance.
        col.markdown(
            f'<div class="kpi kpi-ic" style="--c:{color}">'
            f'<div class="badge"><svg viewBox="0 0 24 24">{KPI_ICONS[icon]}</svg></div>'
            f'<div class="body"><div class="v">{value}</div><div class="l"><span>{label}</span></div>{extra}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        col.markdown(
            f'<div class="kpi kpi-m"><div class="bar" style="background:{color}"></div>'
            f'<div class="v">{value}</div><div class="l"><span>{label}</span></div>{extra}</div>',
            unsafe_allow_html=True,
        )


def chip(col, key, title, sub, color):
    col.markdown(
        f'<div class="chip" style="--c:{color}"><div class="k">{key}</div>'
        f'<div class="t">{title}</div><div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def side_label(text):
    st.sidebar.markdown(f'<div class="eyebrow">{text}</div>', unsafe_allow_html=True)


def show(fig):
    # Keep plots at their authored dimensions instead of stretching across the page.
    # Rendered as an image so it does not depend on st.pyplot's width arguments, which vary by version.
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    px = Image.open(io.BytesIO(buf.getvalue())).size[0]
    st.image(buf.getvalue(), width=max(1, px // 2))
    plt.close(fig)


def fig_img(fig):
    """Figure as an <img> tag at its authored size, for cards laid out in an HTML grid."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches=None)
    width = int(fig.get_figwidth() * 100)
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="width:{width}px">'


def show_fixed(fig):
    """Render at the exact authored size (no tight crop) so side-by-side cards share one height."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches=None)
    st.image(buf.getvalue(), width=int(fig.get_figwidth() * 100))
    plt.close(fig)


# =============================================================================
# PERSONA
# =============================================================================
PERSONA = {
    ("High", "High"): ("VIP Shopper", "Income is high and spending is high. Premium rewards and early access can keep them engaged.",
                     ""),
    ("High", "Mid"): ("Affluent Moderate", "Income is high and spending is moderate. Curated bundles could encourage more visits.",
                    ""),
    ("High", "Low"): ("Careful Saver", "Income is high but spending is low. Personalized offers could bring them in more often.",
                    ""),
    ("Mid", "High"): ("Trendy Spender", "Income is moderate and spending is high. Seasonal deals and cashback may suit them.",
                    ""),
    ("Mid", "Mid"): ("Everyday Shopper", "Income is moderate and spending is moderate. Regular offers and reward points can maintain engagement.",
                   ""),
    ("Mid", "Low"): ("Selective Buyer", "Income is moderate and spending is low. Targeted vouchers may raise purchase frequency.",
                   ""),
    ("Low", "High"): ("Enthusiastic Shopper", "Income is low but spending is high. Affordable deals and flash sales are a good fit.",
                    ""),
    ("Low", "Mid"): ("Budget Regular", "Income is low and spending is moderate. Budget-friendly bundles are a good fit.",
                   ""),
    ("Low", "Low"): ("Frugal Shopper", "Income is low and spending is low. Small vouchers and clearance offers may encourage visits.",
                   ""),
}


# One fixed color per persona, so the same persona looks the same on every page and model.
PERSONA_COLOR = {
    "VIP Shopper": ROSE, "Careful Saver": BLUE, "Enthusiastic Shopper": "#F2BED0",
    "Frugal Shopper": "#6F9ACB", "Everyday Shopper": GREEN, "Affluent Moderate": BLUE_L,
    "Trendy Spender": GREEN_D, "Selective Buyer": PINK_DD, "Budget Regular": "#4F7FB0",
}


def mix(c1, c2, t):
    """Blend hex color c1 toward c2 by fraction t."""
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(a, b))


# Heatmap palettes built from the same pastel family as every other chart.
CORR_CMAP = LinearSegmentedColormap.from_list("rose_mono", ["#FFFFFF", PINK, mix(ROSE, INK, .38)])
SEQ_CMAP = LinearSegmentedColormap.from_list("pastel_seq", ["#FFFFFF", mix(BLUE, INK, .06)])


def level_income(x):
    return "Low" if x < 40 else ("Mid" if x < 70 else "High")


def level_spend(x):
    return "Low" if x < 40 else ("Mid" if x < 60 else "High")


def build_info(df, col):
    """Name, color, and short description for each cluster."""
    info, base = {}, {}
    for cid in sorted(df[col].unique()):
        sub = df[df[col] == cid]
        age, inc, sp = sub["Age"].mean(), sub["Income"].mean(), sub["Spending"].mean()

        if cid == -1:
            info[cid] = dict(name="Noise / Outlier", color=GRAY, n=len(sub), age=age,
                             inc=inc, sp=sp, desc="These customers do not fit any dense cluster. They are treated as outliers and worth reviewing separately.",
                             tip="")
            continue
        base[cid] = (*PERSONA[(level_income(inc), level_spend(sp))], age, inc, sp, len(sub))

    counts = {}
    for v in base.values():
        counts[v[0]] = counts.get(v[0], 0) + 1

    seen, taken = {}, set()
    for cid, (name, desc, tip, age, inc, sp, n) in base.items():
        k = seen.get(name, 0)
        seen[name] = k + 1
        # A repeated persona keeps its color family, a little darker each time, and is told apart by age.
        color = PERSONA_COLOR[name] if k == 0 else mix(PERSONA_COLOR[name], INK, .16 * k)
        shown = name if counts[name] == 1 else f"{name} (avg age {age:.0f})"
        if shown in taken:
            shown = f"{shown} #{k + 1}"
        taken.add(shown)
        info[cid] = dict(name=shown, color=color, n=n, age=age, inc=inc, sp=sp, desc=desc, tip=tip)
    return info


def label(cid, info):
    return f"C{cid} {info[cid]['name']}" if cid != -1 else "Noise"


# =============================================================================
# DATA
# =============================================================================
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)
    df = df.rename(columns={"Annual Income (k$)": "Income", "Spending Score (1-100)": "Spending", "Genre": "Gender"})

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
def kmeans_grid(_scenarios, k_min, k_max, data_key):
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
def dbscan_grid(_X, data_key):
    rows = []
    for eps in np.round(np.arange(0.1, 1.01, 0.05), 2):
        for ms in range(3, 13):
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
                   c=info[cid]["color"], marker="x" if noise else "o", alpha=.85,
                   linewidth=1.1 if noise else .6,
                   **({} if noise else dict(edgecolor=mix(info[cid]["color"], INK, .3))),
                   label=label(cid, info))
        if centroid and not noise:
            ax.scatter(sub["Income"].mean(), sub["Spending"].mean(), c=INK, marker="X",
                       s=78, edgecolor="white", linewidth=1.2, zorder=5)
    if centroid:
        ax.scatter([], [], c=INK, marker="X", s=60, edgecolor="white", label="Segment center")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1–100)")
    if legend:
        ax.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1))


def sil_hint(v):
    # Rough rule of thumb, not a strict cut-off.
    if v >= 0.7:
        return "Strong: segments are clearly separated"
    if v >= 0.5:
        return "Reasonable: segments are fairly distinct"
    if v >= 0.25:
        return "Weak: segments overlap somewhat"
    return "Poor: segments barely differ"


def dbi_hint(v):
    if v < 1:
        return "Segments are compact and well apart"
    if v < 1.5:
        return "Moderate separation"
    return "Segments overlap noticeably"


def metric_row(m):
    a, b, c = st.columns(3)
    kpi(a, "Silhouette · higher is better", f"{m['Silhouette']:.3f}", BLUE, hint=sil_hint(m["Silhouette"]))
    kpi(b, "Davies-Bouldin · lower is better", f"{m['DBI']:.3f}", PINK, hint=dbi_hint(m["DBI"]))
    kpi(c, "Calinski-Harabasz · higher is better", f"{m['CH']:.0f}", GREEN,
        hint="Useful for comparing settings, not on its own")


MAP_POS = {
    ("High", "High"): "Upper right", ("High", "Mid"): "Right, middle", ("High", "Low"): "Lower right",
    ("Mid", "High"): "Top, middle", ("Mid", "Mid"): "Center of the map", ("Mid", "Low"): "Bottom, middle",
    ("Low", "High"): "Upper left", ("Low", "Mid"): "Left, middle", ("Low", "Low"): "Lower left",
}

PERSONA_TAG = {
    "VIP Shopper": "Highest-value customers",
    "Affluent Moderate": "Room to grow their spending",
    "Careful Saver": "High income, spending untapped",
    "Trendy Spender": "Spend beyond their income",
    "Everyday Shopper": "The steady middle",
    "Selective Buyer": "Moderate income, low spending",
    "Enthusiastic Shopper": "Big spenders on a smaller income",
    "Budget Regular": "Regular and price-aware",
    "Frugal Shopper": "Smallest budgets and spending",
}


def map_summary(info, total):
    """Plain-language reading of where each segment sits on the Income vs Spending map."""
    stitle("Map summary")
    rows = []
    for i in sorted(k for k in info if k != -1):
        d = info[i]
        il, sl = level_income(d["inc"]), level_spend(d["sp"])
        rows.append(
            f'<div class="mr" style="--c:{d["color"]}"><div class="cid"><i></i>C{i}</div>'
            f'<div class="tx"><b>{d["name"]}</b><span>{PERSONA_TAG[PERSONA[(il, sl)][0]]}</span></div>'
            f'<div class="ps">{MAP_POS[(il, sl)]}'
            f'<span>Income ${d["inc"]:.0f}k · Spending {d["sp"]:.0f}/100</span></div></div>'
        )
    st.markdown('<div class="mapsum">' + "".join(rows) + '</div>', unsafe_allow_html=True)


TK_ICONS = {
    "bars": '<path d="M5 20v-8M12 20V5M19 20v-11"/>',
    "alert": '<circle cx="12" cy="12" r="9"/><path d="M12 7.5v5.5M12 16.5v.4"/>',
    "scatter": '<path d="M4 4v16h16"/><circle cx="9" cy="14" r="1.5"/><circle cx="14" cy="10" r="1.5"/>'
               '<circle cx="18" cy="15" r="1.5"/>',
    "group": '<circle cx="9" cy="8" r="3"/><path d="M3 19c0-3.3 2.7-5.5 6-5.5s6 2.2 6 5.5"/>'
             '<path d="M16 5.3a3 3 0 0 1 0 5.4M18 14c2 .7 3 2.4 3 5"/>',
    "calendar": '<rect x="3" y="5" width="18" height="16" rx="2.5"/><path d="M3 10h18M8 3v4M16 3v4"/>',
    "pie": '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5V12h8.5"/>',
}


def eda_takeaways(df, m_ov, k):
    """Short key takeaways for the overview: a title, a one-line answer and the key metric, all computed from the data."""
    corr = df[FITUR].corr()
    r_is, r_as, r_ai = corr.loc["Income", "Spending"], corr.loc["Age", "Spending"], corr.loc["Age", "Income"]

    skew = {f: df[f].skew() for f in FITUR}
    lop = [f.lower() for f in FITUR if abs(skew[f]) >= .5]
    dist_h = "Variables look balanced" if not lop else f"Lopsided: {', '.join(lop)}"
    dist_d = "Skew: " + ", ".join(f"{f.lower()} {skew[f]:.2f}" for f in FITUR) + " (balanced is -0.5 to 0.5)"

    out = {}
    for f in FITUR:
        q1, q3 = df[f].quantile([.25, .75])
        iqr = q3 - q1
        n = int(((df[f] < q1 - 1.5 * iqr) | (df[f] > q3 + 1.5 * iqr)).sum())
        if n:
            out[f.lower()] = n
    out_h = "No unusual values" if not out else "Few unusual values, kept"
    out_d = "Checked with the 1.5× IQR rule" if not out else ", ".join(f"{f} ({n})" for f, n in out.items()) + " · look like real customers"

    top_r = max([("Income", "Spending", r_is), ("Age", "Spending", r_as), ("Age", "Income", r_ai)], key=lambda t: abs(t[2]))
    rel_h = ("No strong correlation between variables" if abs(top_r[2]) < .7
             else f"{top_r[0]} and {top_r[1].lower()} are strongly related")
    rel_d = f"Income-Spending r = {r_is:.2f}, Age-Spending r = {r_as:.2f}, yet clear groups still form"

    male, female = df[df["Gender"] == "Male"], df[df["Gender"] == "Female"]
    sig = [f.lower() for f in FITUR if mannwhitneyu(male[f], female[f], alternative="two-sided").pvalue < .05]
    gen_h = "No meaningful gender gap" if not sig else f"Gender differs in {', '.join(sig)}"
    gen_d = f"{(df['Gender'] == 'Female').mean():.0%} female · Mann-Whitney test, 5% level"

    ag = df.groupby("Age_group", observed=True)["Spending"].mean()
    esc = lambda v: str(v).replace(">", "&gt;")
    age_h = f"Ages {esc(ag.idxmax())} spend the most"
    age_d = f"{ag.max():.0f}/100 vs {ag.min():.0f}/100 for ages {esc(ag.idxmin())}"

    s = m_ov["Silhouette"]
    seg_h = f"{k} segments from income and spending"
    seg_d = f"K-Means silhouette {s:.2f} · {sil_hint(s)}. Step 3 tests other k."

    return [("bars", "Distribution", dist_h, dist_d, BLUE),
            ("alert", "Outliers", out_h, out_d, PINK),
            ("scatter", "Relationships", rel_h, rel_d, GREEN),
            ("group", "Gender", gen_h, gen_d, BLUE_D),
            ("calendar", "Age groups", age_h, age_d, ROSE),
            ("pie", "Segmentation", seg_h, seg_d, GREEN_D)]


def takeaways_block(items):
    st.markdown(
        '<div class="kf-wrap kf-tk">' + "".join(
            f'<div class="kf" style="--c:{c}"><div class="ic"><svg viewBox="0 0 24 24">{TK_ICONS[ic]}</svg></div>'
            f'<div><div class="n">{t}</div><div class="w">{h}</div><div class="d">{d}</div></div></div>'
            for ic, t, h, d, c in items
        ) + '</div>',
        unsafe_allow_html=True,
    )


def cluster_report(df, col, centroid=False, after_segments=None, compact=False, note=True):
    info = build_info(df, col)
    ids = sorted(info)
    valid = [i for i in ids if i != -1]
    total = len(df)

    # ---- Map + composition ----
    stitle("Segments")
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        fig.subplots_adjust(left=.09, right=.60, top=.89, bottom=.17)
        draw_scatter(ax, df, col, info, centroid)
        ax.set_title("Income vs Spending")
        show_fixed(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.4, 3.6))
        fig.subplots_adjust(left=.06, right=.94, top=.89, bottom=.04)
        ax.pie([info[i]["n"] for i in ids], colors=[info[i]["color"] for i in ids],
               labels=["Noise" if i == -1 else f"C{i}" for i in ids], autopct="%1.0f%%", pctdistance=.78,
               wedgeprops=dict(width=.42, edgecolor="white", linewidth=2),
               textprops=dict(fontsize=9, color=INK, weight="bold"))
        ax.text(0, 0, f"{total}", ha="center", va="center", fontsize=24, weight="bold", color=INK)
        ax.text(0, -.2, "customers", ha="center", va="center", fontsize=9, color=MUTED)
        ax.set_title("Composition")
        show_fixed(fig)

    if -1 in ids:
        takeaway("Gray × marks are customers outside any segment.")
    if after_segments is not None:
        after_segments(info, total)

    # ---- Key insights ----
    if valid and not compact:
        big = max(valid, key=lambda i: info[i]["n"])
        top = max(valid, key=lambda i: info[i]["sp"])
        young = min(valid, key=lambda i: info[i]["age"])

        inc_all = [info[j]["inc"] for j in valid]
        sp_all = [info[j]["sp"] for j in valid]
        z = lambda k: ((info[k]["inc"] - np.mean(inc_all)) / (np.std(inc_all) + 1e-9)
                       - (info[k]["sp"] - np.mean(sp_all)) / (np.std(sp_all) + 1e-9))
        gap = max(valid, key=z)

        stitle("Key insights")
        ICONS = {
            "group": '<circle cx="9" cy="8" r="3"/><path d="M3 19c0-3.3 2.7-5.5 6-5.5s6 2.2 6 5.5"/>'
                     '<path d="M16 5.3a3 3 0 0 1 0 5.4M18 14c2 .7 3 2.4 3 5"/>',
            "bag": '<path d="M6 8h12l1 12H5L6 8z"/><path d="M9 8V7a3 3 0 0 1 6 0v1"/>',
            "wallet": '<path d="M4 7.5A2.5 2.5 0 0 1 6.5 5H18v3"/><rect x="3" y="8" width="18" height="12" rx="2.5"/>'
                      '<circle cx="16.5" cy="14" r="1.2"/>',
            "person": '<circle cx="12" cy="8" r="3.5"/><path d="M5 20c0-4 3-6 7-6s7 2 7 6"/>',
        }
        facts = [
            ("group", "Largest segment", big,
             f"{info[big]['n']} customers, {info[big]['n'] / total:.0%} of the base"),
            ("bag", "Highest spending", top,
             f"Average spending score {info[top]['sp']:.0f}/100"),
        ]
        if z(gap) > 1:
            facts.append(("wallet", "Untapped potential", gap,
                          f"Income ${info[gap]['inc']:.0f}k, but spending score only {info[gap]['sp']:.0f}/100"))
        facts.append(("person", "Youngest group", young, f"Average age {info[young]['age']:.0f} years"))
        st.markdown(
            '<div class="kf-wrap">' + "".join(
                f'<div class="kf" style="--c:{info[cid]["color"]}">'
                f'<div class="ic"><svg viewBox="0 0 24 24">{ICONS[ic]}</svg></div>'
                f'<div><div class="n">{phrase}</div><div class="w">{info[cid]["name"]}</div>'
                f'<div class="d">{txt}</div></div></div>'
                for ic, phrase, cid, txt in facts
            ) + '</div>',
            unsafe_allow_html=True,
        )

    # ---- Persona roster ----
    stitle("Customer personas")
    def stat(name, text):
        return f'<div class="st1"><span>{name}</span><b>{text}</b></div>'

    def meter(name, value, text, color):
        pct = max(0, min(100, value))
        return (f'<div class="mt"><div class="mh"><span>{name}</span><b>{text}</b></div>'
                f'<div class="tr"><i style="width:{pct:.0f}%;background:{color}"></i></div></div>')

    rows = []
    for i in ids:
        d = info[i]
        tag = "Noise" if i == -1 else f"C{i}"
        pre = "" if i == -1 else f"C{i} · "
        rows.append(
            f'<div class="pr" style="--c:{d["color"]}">'
            f'<div class="who"><div class="nm"><span class="hl">{pre}{d["name"]}</span></div>'
            f'<div class="ds">{d["desc"]}</div></div>'
            f'<div class="sz"><b>{d["n"] / total:.0%}</b><span>{d["n"]} customers · {tag}</span></div>'
            f'<div class="mts">'
            + stat("Age", f'{d["age"]:.0f} years')
            + stat("Income", f'${d["inc"]:.0f}k')
            + meter("Spending", d["sp"], f'{d["sp"]:.0f}/100', d["color"])
            + '</div></div>'
        )
    st.markdown('<div class="roster">' + "".join(rows) + '</div>', unsafe_allow_html=True)
    if compact:
        st.caption("Names follow each segment's average income and spending. The notes are starting suggestions.")
    if not compact and note:
        rule = ("Persona names come from each segment's average income and spending score. "
                "Income is Low below 40k, Mid from 40k to 69k, High from 70k. "
                "Spending is Low below 40, Mid from 40 to 59, High from 60.")
        if any("(avg age" in info[i]["name"] for i in ids):
            rule += " Segments that share a persona are told apart by average age."
        takeaway(rule)

    if not valid or compact:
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
        fig.subplots_adjust(left=.1, right=.97, top=.88, bottom=.2)
        show_fixed(fig)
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
        fig.subplots_adjust(left=.1, right=.97, top=.88, bottom=.2)
        show_fixed(fig)

    return info


GLOSSARY = """
**Spending score**: a 1 to 100 score in the dataset. Higher means the customer spends more at the mall.

**Skew**: how lopsided a distribution is. Between -0.5 and 0.5 is roughly balanced.

**Outlier / IQR**: a value far outside the usual range, beyond 1.5 times the interquartile range (IQR, the spread of the middle half of customers).

**Correlation (r)**: how closely two measures move together, from -1 to 1. Near 0 means little linear link.

**p-value / Mann-Whitney**: a test of whether two groups differ. A p-value below 0.05 suggests a real difference, not chance.

**Feature / dimension**: a piece of customer information the model uses. Dimensions are the number of columns it sees.

**Standardized**: values rescaled to a comparable range so no feature dominates.

**One-hot encoded**: each category turned into its own 0/1 column.

**K-Means (k)**: splits customers into k groups around center points. You choose k.

**Segment (cluster)**: a group of customers with similar income, spending and sometimes age.

**Persona**: a plain name for a segment, based on its average income and spending score.

**Segment center**: the average position of a segment, shown as a black X on the map.

**Inertia and elbow**: inertia shows how tightly customers sit around their segment center (lower is tighter). The elbow is where adding segments stops helping much.

**Silhouette**: how clearly segments are separated, from -1 to 1. Roughly, above 0.5 is reasonably distinct and below 0.25 is weak.

**Davies-Bouldin**: lower is better. Below about 1 usually means compact, well-separated segments.

**Calinski-Harabasz**: higher is better. It has no fixed scale, so use it to compare options.

**Hierarchical**: merges the most similar customers step by step into a tree (dendrogram). Cutting the tree gives the groups.

**Dendrogram / Ward**: the tree of merges used by Hierarchical clustering. Ward merges the groups that increase spread the least.

**DBSCAN**: finds crowded areas. eps is how close two customers must be to count as neighbors. min_samples is how many customers make a crowd.

**Noise**: customers DBSCAN leaves outside every segment, also called outliers.
"""


# =============================================================================
# SIDEBAR + DATA
# =============================================================================
st.sidebar.markdown(
    '<div class="brand"><div class="logo">📊</div>'
    '<div><div class="sb">Customer analytics</div>'
    '<div class="nm">Mall Segmentation</div></div></div>',
    unsafe_allow_html=True,
)

side_label("Dataset")
upload = st.sidebar.file_uploader("Upload Mall_Customers.csv", type="csv", label_visibility="collapsed")
sumber = upload if upload is not None else "Mall_Customers.csv"

try:
    df = load_data(sumber)
except FileNotFoundError:
    st.error("`Mall_Customers.csv` not found. Upload it in the sidebar, or add it to the repository root next to `app.py` before deploying.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load the dataset: {e}")
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

st.sidebar.markdown(
    f'<div class="meta"><span>{len(df):,} rows</span><span>{df.shape[1]} columns</span></div>',
    unsafe_allow_html=True,
)

scenarios = build_scenarios(df)
X4 = scenarios["S4"]
# Part of the cache key, so the grids recompute when a different CSV is uploaded.
data_key = str(int(pd.util.hash_pandas_object(df[["Age", "Income", "Spending", "Gender"]], index=True).sum()))

side_label("Navigate")
halaman = st.sidebar.radio(
    "Page",
    ["Overview", "1. Data & EDA", "2. Feature Engineering", "3. K-Means",
     "4. Hierarchical", "5. DBSCAN", "6. Model Comparison"],
    label_visibility="collapsed",
)

# =============================================================================
# 0. OVERVIEW
# =============================================================================
if halaman == "Overview":
    header("Overview", "Overview")

    stitle("Workflow")
    flow = [("Understand the data", [("1", "Data & EDA"), ("2", "Feature Engineering")]),
            ("Try three methods", [("3", "K-Means"), ("4", "Hierarchical"), ("5", "DBSCAN")]),
            ("Compare", [("6", "Model Comparison")])]
    st.markdown(
        '<div class="path">' + "".join(
            f'<div><div class="gl">{g}</div><div class="pi">'
            + "".join(f"<span><b>{n}</b>{t}</span>" for n, t in items) + "</div></div>"
            for g, items in flow
        ) + "</div>",
        unsafe_allow_html=True,
    )

    d_ov = df.copy()
    d_ov["Cluster"] = KMeans(n_clusters=5, n_init=10, random_state=42).fit_predict(X4)
    m_ov = metrik(X4, d_ov["Cluster"])

    stitle("Key takeaways")
    takeaways_block(eda_takeaways(df, m_ov, 5))

    metric_row(m_ov)
    cluster_report(d_ov, "Cluster", centroid=True, compact=True)

# =============================================================================
# 1. EDA
# =============================================================================
elif halaman.startswith("1."):
    header("Step 1", "Data & EDA")

    c = st.columns(5)
    kpi(c[0], "Customers", len(df), BLUE, "users")
    kpi(c[1], "Avg age", f"{df['Age'].mean():.0f}", PINK, "calendar")
    kpi(c[2], "Avg income", f"${df['Income'].mean():.0f}k", GREEN, "cash")
    kpi(c[3], "Avg spending score", f"{df['Spending'].mean():.0f}/100", BLUE_D, "bag")
    kpi(c[4], "Female", f"{(df['Gender'] == 'Female').mean():.0%}", ROSE, "female")

    miss, dup = int(df.isna().sum().sum()), int(df.duplicated().sum())
    takeaway("Data is <b>clean</b>: no missing values or duplicates." if miss == 0 and dup == 0
             else f"Found <b>{miss}</b> missing values and <b>{dup}</b> duplicates.")

    # Distributions
    stitle("Distributions")
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.9))
    for ax, k in zip(axes, FITUR):
        sns.histplot(df[k], kde=True, color=C_FITUR[k], edgecolor="white", ax=ax)
        ax.set_title(f"{k} · skew {df[k].skew():.2f}")
        ax.set_xlabel("")
    plt.tight_layout()
    show(fig)

    takeaway("<b>Skew</b> shows how lopsided a spread is. Between −0.5 and 0.5 is roughly balanced; a larger positive number means "
             "a few very high values stretch one side.")

    # Outliers
    stitle("Outliers")
    fig, axes = plt.subplots(1, 3, figsize=(12, 2.1))
    notes = []
    for ax, k in zip(axes, FITUR):
        sns.boxplot(x=df[k], color=C_FITUR[k], ax=ax, fliersize=4, linecolor=INK, linewidth=1)
        q1, q3 = df[k].quantile([.25, .75])
        iqr = q3 - q1
        n_out = int(((df[k] < q1 - 1.5 * iqr) | (df[k] > q3 + 1.5 * iqr)).sum())
        ax.set_title(f"{k} · {n_out} outliers")
        ax.set_xlabel("")
        if n_out:
            notes.append(f"{k} ({n_out})")
    plt.tight_layout()
    show(fig)
    if not notes:
        takeaway("<b>No outliers</b>: no point lies beyond the whiskers (1.5× the interquartile range).")
    else:
        takeaway(f"Outliers are points beyond the whiskers (1.5× the interquartile range). Found in <b>{', '.join(notes)}</b>; "
                 "they look like real customers, so they are kept.")

    # Gender
    stitle("Gender")
    # Donut, bar chart and table sit in one grid row, so the three cards always share one height.
    fig, ax = plt.subplots(figsize=(2.4, 2.7))
    fig.subplots_adjust(left=.05, right=.95, top=.82, bottom=.16)
    cnt = df["Gender"].value_counts()
    ax.pie(cnt, colors=[GENDER_PALETTE.get(g, GRAY) for g in cnt.index],
           autopct="%1.0f%%", wedgeprops=dict(width=.42, edgecolor="white", linewidth=2),
           textprops=dict(weight="bold"), pctdistance=.78)
    ax.legend(cnt.index, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.12))
    fig.text(.04, .95, "Gender split", ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
    donut = fig_img(fig)

    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    fig.subplots_adjust(left=.1, right=.97, top=.88, bottom=.12)
    gm = df.groupby("Gender")[FITUR].mean().T
    gm.plot.bar(ax=ax, color=[GENDER_PALETTE.get(g, GRAY) for g in gm.columns], rot=0, width=.7)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f", padding=2, fontsize=8.5, fontweight="bold")
    ax.set_title("Average by gender")
    ax.set_xlabel("")
    ax.legend(title="")
    bars = fig_img(fig)

    male, female = df[df["Gender"] == "Male"], df[df["Gender"] == "Female"]
    pv = {k: mannwhitneyu(male[k], female[k], alternative="two-sided").pvalue for k in FITUR}
    v_rows = "".join(
        f'<div class="fe-r" style="--c:{C_FITUR[k]}"><div class="k"><i></i>{k}</div>'
        f'<div class="sm">{"No significant difference" if pv[k] > .05 else "Significant difference"}</div></div>'
        for k in FITUR
    )
    table = ('<div class="fe" style="--cols: minmax(90px, 1fr) 2fr"><div class="fe-h"><div>Measure</div>'
             '<div>Female vs male</div></div>' + v_rows + '</div>')
    st.markdown(f'<div class="gr"><div class="gc">{donut}</div><div class="gc">{bars}</div>'
                f'<div class="gc gt">{table}</div></div>', unsafe_allow_html=True)
    if all(p > .05 for p in pv.values()):
        takeaway("<b>No significant gender difference</b> (Mann-Whitney test, 5% level), "
                 "so gender is a weak segmentation basis.")
    else:
        takeaway("Significant means the difference is unlikely to be chance (Mann-Whitney test, 5% level).")

    # Age group
    stitle("Age groups")
    ag = df.groupby("Age_group", observed=True)[["Income", "Spending"]].mean()
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    ag.plot.bar(ax=ax, color=[C_FITUR["Income"], C_FITUR["Spending"]], rot=0, width=.7)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f", padding=2, fontweight="bold")
    ax.set_xlabel("")
    ax.legend(title="")
    show(fig)
    top_age, low_age = ag["Spending"].idxmax(), ag["Spending"].idxmin()
    takeaway(f"Age <b>{top_age}</b> has the highest spending score (<b>{ag.loc[top_age, 'Spending']:.0f}/100</b>); "
             f"<b>{low_age}</b> has the lowest (<b>{ag.loc[low_age, 'Spending']:.0f}/100</b>).")

    # Relationships
    stitle("Relationships")
    h1, h2 = st.columns([2, 3])
    with h1:
        fig, ax = plt.subplots(figsize=(3.4, 2.9))
        fig.subplots_adjust(left=.24, right=.97, top=.88, bottom=.14)
        corr_m = df[FITUR].corr()
        # Shade by strength (absolute value); the printed number keeps its sign.
        sns.heatmap(corr_m.abs(), annot=corr_m.round(2), fmt="", cmap=CORR_CMAP, vmin=0, vmax=1,
                    ax=ax, cbar=False, annot_kws=dict(weight="bold"), linewidths=2, linecolor="white")
        for t_ in ax.texts:
            t_.set_color("#FFFFFF" if abs(float(t_.get_text())) >= .6 else INK)
        ax.set_title("Correlation strength")
        show_fixed(fig)
    with h2:
        fig, ax = plt.subplots(figsize=(4.8, 2.9))
        fig.subplots_adjust(left=.12, right=.97, top=.95, bottom=.17)
        sns.scatterplot(data=df, x="Income", y="Spending", hue="Gender", palette=GENDER_PALETTE,
                        s=38, edgecolor="white", ax=ax)
        ax.legend(title="")
        show_fixed(fig)
    r_is = df[FITUR].corr().loc["Income", "Spending"]
    takeaway(f"Income–Spending correlation is only <b>{r_is:.2f}</b>, yet the points form clear groups. "
             "A good fit for clustering.")

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
elif halaman.startswith("2."):
    header("Step 2", "Feature Engineering")

    sc = [
        ("S1", "Basic", "Age, Income, Spending", "Standardized"),
        ("S2", "Basic + Gender", "Age, Income, Spending, Gender", "Standardized"),
        ("S3", "Customer Profile", "Age / Income / Spending groups + Gender", "One-hot encoded"),
        ("S4", "Income + Spending", "Income, Spending", "Standardized"),
    ]
    fe_rows = "".join(
        f'<div class="fe-r" style="--c:{SCENARIO_PALETTE[code]}">'
        f'<div class="k"><span>{code}</span>{nama}</div><div>{fitur}</div><div>{ket}</div>'
        f'<div class="dm">{scenarios[code].shape[1]}</div></div>'
        for code, nama, fitur, ket in sc
    )
    st.markdown(
        '<div class="fe"><div class="fe-h"><div>Scenario</div><div>Features</div>'
        '<div>Processing</div><div class="dm">Dimensions</div></div>' + fe_rows + '</div>',
        unsafe_allow_html=True,
    )

    takeaway("<b>Standardized</b> means each feature is rescaled to a comparable range so none dominates the distance calculation. "
             "<b>One-hot encoded</b> turns each category (such as Low, Mid, High) into its own 0/1 column, "
             "which is why S3 has more <b>dimensions</b>: the number of columns the model sees. "
             "S4 feeds the Overview and Steps 4 to 6; Step 3 compares all four.")

    stitle("Standardization")
    raw = df[FITUR]
    X1 = scenarios["S1"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.5))
    for k in FITUR:
        sns.kdeplot(raw[k], ax=axes[0], color=C_FITUR[k], fill=True, alpha=.2, linewidth=2, label=k)
        sns.kdeplot(X1[k], ax=axes[1], color=C_FITUR[k], fill=True, alpha=.2, linewidth=2, label=k)
    axes[0].set_title("Before · different scales")
    axes[1].set_title("After · comparable scales")
    for ax in axes:
        ax.legend()
        ax.set_xlabel("")
    plt.tight_layout()
    show(fig)
    takeaway("Distance-based algorithms need <b>comparable scales</b>.")

    stitle("Groups for profiling")
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 2.4))
    palettes = {"Age_group": [C_FITUR["Age"]] * 4, "Income_group": [C_FITUR["Income"]] * 3,
                "Spending_group": [C_FITUR["Spending"]] * 3}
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
    header("Step 3", "K-Means")

    pk, _ = st.columns([2, 3])
    k_min, k_max = pk.slider("Range of k to test", 2, 12, (2, 10),
                             help="The charts show how each segment count scores so you can pick a good one.")
    hasil = kmeans_grid(scenarios, k_min, k_max, data_key)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig, ax = plt.subplots(figsize=(4.4, 2.8))
        fig.subplots_adjust(left=.14, right=.97, top=.88, bottom=.19)
        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(d_["k"], d_["Inertia"] / d_["Inertia"].iloc[0], marker="o", lw=2,
                    color=SCENARIO_PALETTE[n_], label=n_)
        ax.set_title("Elbow · relative inertia")
        ax.set_xlabel("k")
        ax.legend()
        show_fixed(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(4.4, 2.8))
        fig.subplots_adjust(left=.14, right=.97, top=.88, bottom=.19)
        for n_, d_ in hasil.groupby("Skenario"):
            ax.plot(d_["k"], d_["Silhouette"], marker="o", lw=2, color=SCENARIO_PALETTE[n_], label=n_)
        ax.set_title("Silhouette score")
        ax.set_xlabel("k")
        ax.legend()
        show_fixed(fig)

    takeaway("<b>Elbow:</b> inertia shows how tightly customers sit around their segment center "
             "(drawn relative to the first k so scenarios can be compared). "
             "Look for the bend where adding segments stops helping much. "
             "<b>Silhouette:</b> higher means segments are more clearly separated.")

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
    note = (" Additional features reduce separation here." if win == "S4" else "") + \
        " Scores from different feature sets are not strictly comparable."
    takeaway(f"Best: <b>{win}</b> with k = <b>{int(best.loc[win, 'k'])}</b> "
             f"(silhouette <b>{best.loc[win, 'Silhouette']:.3f}</b>)." + note)

    stitle("Final model")
    c1, c2 = st.columns(2)
    skn = c1.selectbox("Feature scenario", list(scenarios.keys()), index=3, format_func=lambda c_: SC_NAMES[c_],
                    help="Which customer information the model uses. S4 uses only income and spending. See Feature Engineering for all four.")
    k_final = c2.slider("Number of segments (k)", 2, 12, 5,
                       help="How many customer groups K-Means should create.")

    Xp = scenarios[skn]
    d_km = df.copy()
    d_km["Cluster"] = KMeans(n_clusters=k_final, n_init=10, random_state=42).fit_predict(Xp)

    metric_row(metrik(Xp, d_km["Cluster"]))
    cluster_report(d_km, "Cluster", centroid=True)

    st.download_button("Download results (CSV)", d_km.to_csv(index=False).encode("utf-8"),
                       "kmeans_results.csv", "text/csv")

# =============================================================================
# 4. HIERARCHICAL
# =============================================================================
elif halaman.startswith("4."):
    header("Step 4", "Hierarchical")

    ph, _ = st.columns([2, 3])
    n_cl = ph.slider("Number of segments", 2, 10, 5)

    Z = linkage(X4, method="ward")
    # Cut height that yields exactly n_cl groups: midway between the two merges that bracket it.
    garis = (Z[-n_cl, 2] + Z[-(n_cl - 1), 2]) / 2
    fig, ax = plt.subplots(figsize=(8.2, 3.0))
    set_link_color_palette(DENDRO_PALETTE)
    dendrogram(Z, truncate_mode="lastp", p=20, leaf_rotation=90, ax=ax, color_threshold=garis,
               above_threshold_color=GRAY)
    ax.axhline(garis, color=PINK_D, ls="--", lw=1.2)
    ax.set_title("Dendrogram")
    ax.set_ylabel("Distance")
    show(fig)

    d_hc = df.copy()
    d_hc["Cluster_H"] = AgglomerativeClustering(n_clusters=n_cl, linkage="ward").fit_predict(X4)

    metric_row(metrik(X4, d_hc["Cluster_H"]))
    cluster_report(d_hc, "Cluster_H", note=False)

    st.download_button("Download results (CSV)", d_hc.to_csv(index=False).encode("utf-8"),
                       "hierarchical_results.csv", "text/csv")

# =============================================================================
# 5. DBSCAN
# =============================================================================
elif halaman.startswith("5."):
    header("Step 5", "DBSCAN")

    stitle("Neighbor distance (k-distance)")
    ms_list = st.multiselect("Minimum customers per group (min_samples)", list(range(3, 13)), [4, 5, 7],
                          help="How many customers must sit close together to count as a crowd. Each choice draws one curve.")
    if ms_list:
        fig, axes = plt.subplots(1, len(ms_list), figsize=(2.8 * len(ms_list), 2.3), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, ms in zip(axes, ms_list):
            dist, _ = NearestNeighbors(n_neighbors=ms).fit(X4).kneighbors(X4)
            ax.plot(np.sort(dist[:, -1]), color=BLUE, lw=2)
            ax.set_title(f"min_samples = {ms}")
            ax.set_xlabel("Points")
        axes[0].set_ylabel("Distance to nearest neighbors")
        plt.tight_layout()
        show(fig)
        takeaway("Each curve shows how far every customer is from their nearest neighbors, sorted. "
                 "A sharp bend is a good starting point for <b>eps</b>, the largest distance at which two customers still count as neighbors.")

    stitle("Silhouette by eps × min_samples")
    grid = dbscan_grid(X4, data_key).pivot(index="min_samples", columns="eps", values="Silhouette")
    fig, ax = plt.subplots(figsize=(11, 3.6))
    sns.heatmap(grid, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False,
                linewidths=2, linecolor="white", annot_kws=dict(fontsize=7))
    show(fig)

    takeaway("Each cell is the silhouette score for one eps and min_samples pair. Darker is better, "
             "and blank cells mean that setting did not find a usable clustering.")
    if grid.notna().any().any():
        r, e = np.unravel_index(np.nanargmax(grid.values), grid.shape)
        takeaway(f"Best: eps <b>{grid.columns[e]}</b>, min_samples <b>{grid.index[r]}</b> "
                 f"(silhouette <b>{grid.values[r, e]:.3f}</b>).")
    else:
        st.warning("No combination produced 2 or more clusters.")

    stitle("Model")
    c1, c2 = st.columns(2)
    eps = c1.slider("Neighbor distance (eps)", 0.1, 1.0, 0.3, 0.05,
                  help="The largest distance at which two customers still count as neighbors. Larger values merge groups and leave fewer customers unassigned.")
    ms = c2.slider("Minimum customers per group (min_samples)", 3, 12, 7,
                  help="How many customers must sit close together to form a group. Larger values give fewer groups and more unassigned customers.")

    d_db = df.copy()
    d_db["Cluster_DB"] = DBSCAN(eps=eps, min_samples=ms).fit_predict(X4)
    mask = d_db["Cluster_DB"] != -1
    n_cl = d_db.loc[mask, "Cluster_DB"].nunique()

    a, b, c = st.columns(3)
    kpi(a, "Clusters", n_cl, BLUE, hint="Dense groups found")
    kpi(b, "Noise", f"{(~mask).sum()} · {(~mask).mean():.0%}", PINK, hint="Customers not placed in any segment")
    if n_cl >= 2 and mask.sum() > 1:
        sil_db = silhouette_score(X4[mask], d_db.loc[mask, "Cluster_DB"])
        kpi(c, "Silhouette (without noise)", f"{sil_db:.3f}", GREEN, hint=sil_hint(sil_db))
    else:
        kpi(c, "Silhouette", "–", GRAY)
        st.warning("Fewer than 2 clusters. Adjust eps or min_samples.")

    cluster_report(d_db, "Cluster_DB")

    st.download_button("Download results (CSV)", d_db.to_csv(index=False).encode("utf-8"),
                       "dbscan_results.csv", "text/csv")

    if (~mask).mean() > .2:
        takeaway("Over <b>20% of customers</b> are left unassigned. The silhouette score ignores them, "
                 "so it may look better than the full picture.")

# =============================================================================
# 6. MODEL COMPARISON
# =============================================================================
else:
    header("Step 6", "Model Comparison")

    stitle("Parameters")
    p1, p2, p3 = st.columns(3)
    k = p1.slider("Segments for K-Means & Hierarchical (k)", 2, 10, 5,
                  help="The number of groups used by both K-Means and Hierarchical.")
    eps = p2.slider("DBSCAN neighbor distance (eps)", 0.1, 1.0, 0.3, 0.05,
                    help="The largest distance at which two customers still count as neighbors.")
    ms = p3.slider("DBSCAN minimum customers (min_samples)", 3, 12, 7,
                   help="How many customers must sit close together to form a group.")

    d = df.copy()
    d["K-Means"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X4)
    d["Hierarchical"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X4)
    d["DBSCAN"] = DBSCAN(eps=eps, min_samples=ms).fit_predict(X4)

    res = {"K-Means": metrik(X4, d["K-Means"]), "Hierarchical": metrik(X4, d["Hierarchical"])}
    mask = d["DBSCAN"] != -1
    if d.loc[mask, "DBSCAN"].nunique() >= 2 and mask.sum() > 1:
        res["DBSCAN"] = metrik(X4[mask], d.loc[mask, "DBSCAN"])
    noise_pct = (~mask).mean() * 100

    stitle("Scores")
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.0))
    fig.subplots_adjust(left=.05, right=.98, top=.76, bottom=.13, wspace=.3)
    for ax, (key, judul, arah) in zip(axes, [("Silhouette", "Silhouette", "higher is better"),
                                              ("DBI", "Davies-Bouldin", "lower is better"),
                                              ("CH", "Calinski-Harabasz", "higher is better")]):
        vals = [res[m][key] for m in res]
        bars = ax.bar([m + "*" if m == "DBSCAN" else m for m in res], vals,
                      color=[MODEL_PALETTE[m] for m in res], width=.52)
        for b_, m_ in zip(bars, res):
            if m_ == "DBSCAN":
                b_.set_hatch("//")
                b_.set_edgecolor("white")
        ax.tick_params(axis="x", labelsize=8)
        ax.bar_label(bars, fmt="%.2f" if key != "CH" else "%.0f", padding=2, fontweight="bold")
        # Title and hint are offset in points, so the gap between them is the same in every panel.
        ax.set_title(judul, fontsize=9.5, pad=22)
        ax.annotate(arah, xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7.5, color=MUTED)
        ax.set_ylim(0, max(vals) * 1.2 if max(vals) > 0 else 1)
    show(fig)
    if "DBSCAN" in res:
        st.caption(f"*DBSCAN scores exclude the {noise_pct:.0f}% of customers flagged as noise.")

    stitle("Segmentation by model")
    cols = st.columns(3, gap="medium")
    for col, m in zip(cols, ["K-Means", "Hierarchical", "DBSCAN"]):
        with col:
            info = build_info(d, m)
            fig, ax = plt.subplots(figsize=(3.15, 2.55))
            draw_scatter(ax, d, m, info, legend=False)
            ax.set_title(m, pad=8)
            ax.tick_params(labelsize=8)
            fig.subplots_adjust(left=.17, right=.97, top=.86, bottom=.2)
            show_fixed(fig)
            legend_items = "".join(
                f'<span><b style="color:{info[cid]["color"]}">●</b> {info[cid]["name"]} ({info[cid]["n"]})</span>'
                for cid in sorted(info)
            )
            col.markdown(f'<div class="comp-legend">{legend_items}</div>', unsafe_allow_html=True)

    if res:
        stitle("Winner per metric")
        best_sil = max(res, key=lambda m: res[m]["Silhouette"])
        best_dbi = min(res, key=lambda m: res[m]["DBI"])
        best_ch = max(res, key=lambda m: res[m]["CH"])
        cols = st.columns(3)
        chip(cols[0], "Silhouette", best_sil, f"{res[best_sil]['Silhouette']:.3f}", MODEL_PALETTE[best_sil])
        chip(cols[1], "Davies-Bouldin", best_dbi, f"{res[best_dbi]['DBI']:.3f}", MODEL_PALETTE[best_dbi])
        chip(cols[2], "Calinski-Harabasz", best_ch, f"{res[best_ch]['CH']:.0f}", MODEL_PALETTE[best_ch])

    full = ["K-Means", "Hierarchical"]
    wins = {m_: 0 for m_ in full}
    for key_, pick in [("Silhouette", max), ("DBI", min), ("CH", max)]:
        wins[pick(full, key=lambda m_: res[m_][key_])] += 1
    rec = max(full, key=lambda m_: wins[m_])
    other = [m_ for m_ in full if m_ != rec][0]
    msg = (f"Choose <b>{rec}</b> at k = <b>{k}</b>: it leads {other} on <b>{wins[rec]} of 3</b> metrics "
           "and places every customer in a segment.")
    if "DBSCAN" not in res:
        msg += " DBSCAN found fewer than 2 clusters with these settings."
    elif noise_pct > 0:
        msg += (f" DBSCAN leaves <b>{int((~mask).sum())}</b> customers ({noise_pct:.0f}%) unassigned and its "
                "scores exclude them, so it is not compared directly.")
    stitle("Recommendation")
    takeaway(msg)

# =============================================================================
# FOOTER
# =============================================================================
side_label("Help")
with st.sidebar.expander("Glossary"):
    st.markdown(GLOSSARY)

st.sidebar.markdown('<div class="eyebrow">About</div>', unsafe_allow_html=True)
st.sidebar.caption("DMV Final Project B · Kayla · Tazkira · Rameyza")
