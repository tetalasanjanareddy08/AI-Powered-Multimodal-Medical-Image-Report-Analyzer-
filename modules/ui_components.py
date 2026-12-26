import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

def apply_custom_css():
    """
    Applies custom CSS for a modern clinical analytics interface.
    """
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, sans-serif;
        }

        /* Clean clinical app background & guaranteed dark readable text */
        .stAppViewContainer,
        [data-testid="stAppViewContainer"] {
            background-color: #f4f7f9;
            color: #0f172a;
        }

        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e2e8f0;
            color: #0f172a;
        }

        /* Ensure all standard text, labels, markdown, and alerts remain high-contrast */
        .stAppViewContainer p,
        .stAppViewContainer li,
        .stAppViewContainer label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] span,
        [data-testid="stWidgetLabel"] p,
        [data-testid="stAlert"] p,
        .stMarkdown p,
        .stMarkdown h1,
        .stMarkdown h2,
        .stMarkdown h3,
        .stMarkdown h4 {
            color: #0f172a;
        }

        /* Keep white text inside dark/colored buttons, active tabs, and triage cards */
        .triage-card,
        .triage-card p,
        .triage-card h3,
        .stTabs [data-baseweb="tab"][aria-selected="true"],
        .stTabs [data-baseweb="tab"][aria-selected="true"] p,
        .stButton > button[kind="primary"],
        .stButton > button[kind="primary"] p,
        .stButton > button[data-testid="stBaseButton-primary"],
        .stButton > button[data-testid="stBaseButton-primary"] p {
            color: #ffffff;
        }

        /* Header - clean white clinical card with teal accent */
.main-header {
            background: #ffffff;
            border-left: 5px solid #0d9488;
            padding: 22px 26px;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
            margin-bottom: 20px;
        }

.main-header h1 {
            font-size: 24px;
            font-weight: 700;
            margin: 0 0 4px 0;
            letter-spacing: -0.3px;
            color: #0f172a;
        }

.main-header p {
            font-size: 13px;
            color: #64748b;
            margin: 0;
        }

        /* Primary buttons - clinical teal */
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"] {
            background-color: #0d9488;
            border: none;
            border-radius: 8px;
            font-weight: 600;
        }
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover {
            background-color: #0f766e;
        }

        /* Metric cards */
.metric-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px;
            box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
            margin-bottom: 12px;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

.metric-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        }

        /* Section headings */
        h3 {
            color: #0f172a;
            font-weight: 700;
        }
        h4, h5 {
            color: #334155;
            font-weight: 600;
        }

        /* Expanders */
.streamlit-expanderHeader {
            font-weight: 600;
        }

        /* Disclaimer Banner */
.disclaimer-box {
            background: rgba(239, 68, 68, 0.08);
            border-left: 4px solid #ef4444;
            padding: 12px 16px;
            border-radius: 0 8px 8px 0;
            margin-bottom: 20px;
            font-size: 13px;
            color: #b91c1c;
        }

        /* Tab Polish - clean pill tabs */
.stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            background: #ffffff;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #e2e8f0;
        }

.stTabs [data-baseweb="tab"] {
            padding: 8px 16px;
            border-radius: 7px;
            font-weight: 600;
            color: #475569;
        }

.stTabs [data-baseweb="tab"][aria-selected="true"] {
            background-color: #0d9488;
            color: #ffffff;
        }

        /* Status Badges */
.badge-normal {
            background-color: #dcfce7;
            color: #15803d;
            padding: 3px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 12px;
        }

.badge-high {
            background-color: #fef3c7;
            color: #b45309;
            padding: 3px 8px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 12px;
        }

.badge-critical {
            background-color: #fee2e2;
            color: #b91c1c;
            padding: 3px 8px;
            border-radius: 6px;
            font-weight: 700;
            font-size: 12px;
        }

        /* Triage Banner */
.triage-card {
            padding: 18px;
            border-radius: 12px;
            color: white;
            font-weight: bold;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.1);
            margin-bottom: 20px;
        }

        /* Hide default Streamlit chrome, sidebar, and broken collapse/reopen controls */
        #MainMenu, footer, header[data-testid="stHeader"],
        [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] {
            display: none !important;
        }

        /* Tight, intentional layout spacing - eliminate random whitespace */
        .block-container {
            padding: 1rem 2rem 2rem 2rem !important;
            max-width: 1320px;
        }

        /* Persistent Top Bar (identical across all pages) */
        .top-bar {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-left: 5px solid #0d9488;
            padding: 14px 20px;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
            margin-bottom: 10px;
        }
        .top-bar h1 {
            font-size: 20px;
            font-weight: 700;
            margin: 0 0 2px 0;
            color: #0f172a;
            letter-spacing: -0.3px;
        }
        .top-bar p {
            font-size: 12.5px;
            color: #64748b;
            margin: 0;
        }

        /* Dashboard KPI & Quick Action Cards */
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 12px;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.4px;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 20px;
            font-weight: 700;
            color: #0f172a;
        }
        .kpi-sub {
            font-size: 12px;
            color: #64748b;
            margin-top: 2px;
        }
        .dash-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
            margin-bottom: 8px;
        }
        .dash-card h4 {
            margin: 0 0 6px 0;
            font-size: 15px;
            font-weight: 700;
            color: #0f172a;
        }
        .dash-card p {
            margin: 0;
            font-size: 13px;
            color: #475569;
            line-height: 1.45;
        }

        /* Inputs: clean white fields with dark text & teal focus */
        .stTextInput input, .stTextArea textarea,
        .stNumberInput input, .stSelectbox div[data-baseweb="select"],
        .stFileUploader section {
            border-radius: 8px;
            border: 1px solid #cbd5e1;
            background: #ffffff;
            color: #0f172a;
        }
        .stTextInput input::placeholder, .stTextArea textarea::placeholder {
            color: #94a3b8;
            opacity: 1;
        }
        .stTextInput input:focus, .stTextArea textarea:focus {
            border-color: #0d9488;
            box-shadow: 0 0 0 2px rgba(13, 148, 136, 0.15);
        }

        /* Expanders as clean cards */
        .streamlit-expanderHeader {
            font-weight: 600;
            color: #0f172a;
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
        }
        .streamlit-expanderContent {
            border: 1px solid #e2e8f0;
            border-top: none;
            border-radius: 0 0 8px 8px;
            background: #fbfdfe;
        }

        /* Metric widgets */
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 18px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }
        [data-testid="stMetricLabel"] p {
            color: #64748b;
            font-size: 13px;
        }
        [data-testid="stMetricValue"] {
            color: #0f172a;
        }

        /* Dataframes & tables */
        .stDataFrame, [data-testid="stDataFrame"] {
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            overflow: hidden;
        }
        [data-testid="stTable"] table {
            border-radius: 10px;
            overflow: hidden;
        }

        /* Progress bars in teal */
        .stProgress > div > div > div > div {
            background-color: #0d9488;
        }

        /* Captions & secondary text */
        [data-testid="stCaptionContainer"] p {
            color: #64748b;
            font-size: 13px;
        }

        /* Buttons secondary */
        .stButton > button {
            border-radius: 8px;
            font-weight: 600;
        }
        .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
            border: 1px solid #0d9488;
            color: #0d9488;
            background: #ffffff;
        }
        .stDownloadButton > button:hover {
            background: #f0fdfa;
        }

        /* Chat messages */
        [data-testid="stChatMessage"] {
            border-radius: 10px;
        }

        /* Radio / checkbox tidy */
        .stRadio label, .stCheckbox label {
            font-weight: 500;
        }

        /* Sliders */
        .stSlider [role="slider"] {
            accent-color: #0d9488;
        }

        hr {
            border-color: #e2e8f0;
            margin: 1.5rem 0;
        }
    </style>
    """, unsafe_allow_html=True)

def render_disclaimer_banner():
    """Renders prominent disclaimer notice."""
    st.markdown("""
    <div class="disclaimer-box">
        <strong> NOT MEDICAL ADVICE — RESEARCH & EDUCATIONAL PROTOTYPE ONLY</strong><br>
        This tool uses artificial intelligence and algorithmic models for multimodal analysis demonstration. 
        It does not constitute medical diagnosis, clinical guidance, or diagnostic advice. Use synthetic/de-identified data only.
    </div>
    """, unsafe_allow_html=True)

def plot_radar_risk_chart(metrics: dict, title: str = "Multimodal Clinical Risk Matrix"):
    """Plots a radar chart for multi-dimensional clinical risk visualization."""
    categories = list(metrics.keys())
    values = list(metrics.values())
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    values += values[:1]
    
    fig, ax = plt.subplots(figsize=(4.5, 4.5), subplot_kw=dict(polar=True))
    plt.xticks(angles[:-1], categories, color="#475569", size=9)
    ax.set_rlabel_position(0)
    plt.yticks([25, 50, 75, 100], ["25%", "50%", "75%", "100%"], color="#94a3b8", size=8)
    plt.ylim(0, 100)
    
    ax.plot(angles, values, color="#0284c7", linewidth=2, linestyle='solid')
    ax.fill(angles, values, color="#38bdf8", alpha=0.35)
    ax.set_title(title, size=11, color="#0f172a", y=1.08, fontweight="bold")
    
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")
    return fig
