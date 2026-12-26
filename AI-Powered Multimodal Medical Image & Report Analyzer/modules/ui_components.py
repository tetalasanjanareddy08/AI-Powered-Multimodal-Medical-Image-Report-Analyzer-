import streamlit as st
import matplotlib.pyplot as plt
import numpy as np

def apply_custom_css():
    """
    Applies custom CSS for a modern clinical analytics interface.
    """
    st.markdown("""
    <style>
        /* Modern Font & Layout Styling */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* Glassmorphism Header */
        .main-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0284c7 100%);
            padding: 24px;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 24px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.2), 0 8px 10px -6px rgba(0, 0, 0, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.1);
        }

        .main-header h1 {
            font-size: 26px;
            font-weight: 700;
            margin: 0 0 6px 0;
            letter-spacing: -0.5px;
            color: #f8fafc;
        }

        .main-header p {
            font-size: 14px;
            color: #94a3b8;
            margin: 0;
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

        /* Metric Cards */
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

        /* Tab Polish */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }

        .stTabs [data-baseweb="tab"] {
            padding: 10px 18px;
            border-radius: 8px 8px 0 0;
            font-weight: 600;
        }
    </style>
    """, unsafe_allow_html=True)

def render_disclaimer_banner():
    """Renders prominent disclaimer notice."""
    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ NOT MEDICAL ADVICE — RESEARCH & EDUCATIONAL PROTOTYPE ONLY</strong><br>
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
