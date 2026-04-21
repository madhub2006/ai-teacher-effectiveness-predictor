"""
╔══════════════════════════════════════════════════════╗
║   AI-Based Teacher Effectiveness Predictor           ║
║   Production-ready Streamlit App                     ║
║   Author: ML Project Team                            ║
╚══════════════════════════════════════════════════════╝
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import io
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Teacher Effectiveness Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — Refined dark-academic aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@400;700;900&family=DM+Sans:wght@300;400;500;600&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:   #0d1117;
    --bg-card:      #161b22;
    --bg-elevated:  #1c2128;
    --accent-gold:  #d4a843;
    --accent-teal:  #3dd6c0;
    --accent-coral: #ff6b6b;
    --accent-violet:#a78bfa;
    --text-primary: #e6edf3;
    --text-muted:   #8b949e;
    --border:       #30363d;
    --success:      #3fb950;
    --warning:      #d29922;
    --danger:       #f85149;
    --radius:       12px;
    --shadow:       0 8px 32px rgba(0,0,0,.45);
}

/* ── App background ── */
.stApp { background: var(--bg-primary); }
.main .block-container {
    padding: 1.5rem 2rem 3rem;
    max-width: 1280px;
}

/* ── Hide default Streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--bg-card) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Typography ── */
h1, h2, h3 { font-family: 'Playfair Display', serif !important; }
p, li, label, span, div {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--text-primary);
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #1a2332 0%, #0d1117 50%, #1a1f2e 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 3rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(212,168,67,.15) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-banner::after {
    content: '';
    position: absolute;
    bottom: -40px; left: -40px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(61,214,192,.1) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-title {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.8rem;
    font-weight: 900;
    background: linear-gradient(135deg, #d4a843, #f0d080, #3dd6c0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: .4rem;
    line-height: 1.2;
}
.hero-sub {
    color: var(--text-muted) !important;
    font-size: 1.05rem;
    font-weight: 300;
}

/* ── Metric cards ── */
.metric-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.4rem 1.6rem;
    text-align: center;
    transition: transform .2s, border-color .2s;
    box-shadow: var(--shadow);
}
.metric-card:hover { transform: translateY(-3px); border-color: var(--accent-gold); }
.metric-value {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.4rem;
    font-weight: 700;
    color: var(--accent-gold) !important;
}
.metric-label {
    color: var(--text-muted) !important;
    font-size: .85rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    margin-top: .3rem;
}

/* ── Section header ── */
.section-header {
    display: flex;
    align-items: center;
    gap: .7rem;
    margin-bottom: 1.2rem;
    padding-bottom: .6rem;
    border-bottom: 1px solid var(--border);
}
.section-header h2 {
    font-size: 1.5rem;
    margin: 0;
    color: var(--text-primary) !important;
}

/* ── Prediction result card ── */
.result-card {
    background: linear-gradient(135deg, var(--bg-elevated), var(--bg-card));
    border-radius: 16px;
    padding: 2.5rem;
    text-align: center;
    border: 2px solid var(--accent-gold);
    box-shadow: 0 0 40px rgba(212,168,67,.15);
    margin: 1rem 0;
}
.result-score {
    font-family: 'Playfair Display', serif !important;
    font-size: 5rem;
    font-weight: 900;
    line-height: 1;
    color: var(--accent-gold) !important;
}
.result-label-excellent { color: #3fb950 !important; font-size: 1.6rem; font-weight: 700; }
.result-label-good      { color: #3dd6c0 !important; font-size: 1.6rem; font-weight: 700; }
.result-label-needs     { color: #f85149 !important; font-size: 1.6rem; font-weight: 700; }

/* ── Info / warning / success boxes ── */
.info-box {
    background: rgba(61,214,192,.08);
    border-left: 4px solid var(--accent-teal);
    border-radius: 0 8px 8px 0;
    padding: .9rem 1.2rem;
    margin: .8rem 0;
    color: var(--text-primary) !important;
}
.warn-box {
    background: rgba(248,81,73,.08);
    border-left: 4px solid var(--accent-coral);
    border-radius: 0 8px 8px 0;
    padding: .9rem 1.2rem;
    margin: .8rem 0;
    color: var(--text-primary) !important;
}
.success-box {
    background: rgba(63,185,80,.08);
    border-left: 4px solid var(--success);
    border-radius: 0 8px 8px 0;
    padding: .9rem 1.2rem;
    margin: .8rem 0;
    color: var(--text-primary) !important;
}

/* ── Compare table ── */
.compare-table {
    width: 100%;
    border-collapse: collapse;
    margin-top: .5rem;
}
.compare-table th {
    background: var(--bg-elevated);
    color: var(--accent-gold) !important;
    padding: .7rem 1rem;
    text-align: left;
    font-size: .85rem;
    text-transform: uppercase;
    letter-spacing: .08em;
    border-bottom: 2px solid var(--border);
}
.compare-table td {
    padding: .65rem 1rem;
    border-bottom: 1px solid var(--border);
    color: var(--text-primary) !important;
    font-size: .95rem;
}
.compare-table tr:hover td { background: var(--bg-elevated); }

/* ── Sliders & inputs ── */
[data-testid="stSlider"] > div > div { background: var(--border) !important; }
.stSlider [data-baseweb="slider"] [role="slider"] { background: var(--accent-gold) !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #d4a843, #c49030) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: .04em !important;
    padding: .55rem 1.4rem !important;
    transition: all .2s !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(212,168,67,.35) !important;
}

/* ── Footer ── */
.footer {
    text-align: center;
    padding: 2rem 0 1rem;
    color: var(--text-muted) !important;
    font-size: .85rem;
    border-top: 1px solid var(--border);
    margin-top: 3rem;
}

/* ── Sidebar nav item ── */
.nav-selected {
    background: rgba(212,168,67,.12);
    border-left: 3px solid var(--accent-gold);
    border-radius: 0 8px 8px 0;
    padding: .4rem .8rem;
    color: var(--accent-gold) !important;
    font-weight: 600;
}

/* ── Streamlit override ── */
[data-testid="stMetric"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
}
[data-testid="stMetricValue"] { color: var(--accent-gold) !important; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════

def load_model():
    """Load trained model from disk (with graceful fallback)."""
    try:
        model = joblib.load("model/best_model.pkl")
        return model, None
    except FileNotFoundError:
        return None, "Model file not found at model/best_model.pkl"
    except Exception as e:
        return None, str(e)


def load_scaler():
    """Load fitted scaler from disk (with graceful fallback)."""
    try:
        scaler = joblib.load("model/scaler.pkl")
        return scaler, None
    except FileNotFoundError:
        return None, "Scaler file not found at model/scaler.pkl"
    except Exception as e:
        return None, str(e)


def compute_features(ai_knowledge: float, gpa: float, year: int) -> np.ndarray:
    """
    Convert raw user inputs into the 5 engineered features
    expected by the trained model.

    Feature map
    -----------
    Attendance  = ai_knowledge × 10
    Feedback    = gpa / 2
    Results     = gpa × 10
    Experience  = year
    Method      = ai_knowledge / 2
    """
    attendance  = ai_knowledge * 10
    feedback    = gpa / 2
    results     = gpa * 10
    experience  = float(year)
    method      = ai_knowledge / 2
    return np.array([[attendance, feedback, results, experience, method]])


def predict_effectiveness(model, scaler, features: np.ndarray):
    """Scale features and return raw prediction score."""
    scaled = scaler.transform(features)
    prediction = model.predict(scaled)
    return float(prediction[0])


def score_to_label(score: float):
    """Map numeric score to human-readable effectiveness label."""
    if score >= 75:
        return "🌟 Excellent",   "result-label-excellent", "#3fb950"
    elif score >= 50:
        return "👍 Good",        "result-label-good",       "#3dd6c0"
    else:
        return "⚠️ Needs Improvement", "result-label-needs", "#f85149"


def teacher_to_dataframe(name: str, ai_knowledge: float, gpa: float, year: int,
                          score: float, label: str) -> pd.DataFrame:
    """Assemble a single-row summary DataFrame for CSV export."""
    feats = compute_features(ai_knowledge, gpa, year)[0]
    return pd.DataFrame([{
        "Teacher Name":   name,
        "AI Knowledge":   ai_knowledge,
        "GPA":            gpa,
        "Year of Study":  year,
        "Attendance":     feats[0],
        "Feedback Score": feats[1],
        "Results Score":  feats[2],
        "Experience":     feats[3],
        "Method Score":   feats[4],
        "Predicted Score":round(score, 2),
        "Effectiveness":  label,
    }])


def build_input_bar_chart(ai_knowledge: float, gpa: float, year: int,
                           label: str = "Teacher") -> plt.Figure:
    """Create a styled horizontal bar chart of the 5 computed features."""
    feats = compute_features(ai_knowledge, gpa, year)[0]
    feat_names  = ["Attendance", "Feedback", "Results", "Experience", "Method"]
    feat_values = feats.tolist()
    max_vals    = [100, 5, 100, 5, 5]
    pcts        = [v / m * 100 for v, m in zip(feat_values, max_vals)]

    colors = ["#d4a843", "#3dd6c0", "#a78bfa", "#3fb950", "#ff6b6b"]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#161b22")
    ax.set_facecolor("#161b22")

    bars = ax.barh(feat_names, pcts, color=colors, height=0.55,
                   edgecolor="none")
    for bar, val in zip(bars, feat_values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}", va="center", color="#e6edf3",
                fontsize=9, fontfamily="sans-serif")

    ax.set_xlim(0, 110)
    ax.set_xlabel("% of Maximum", color="#8b949e", fontsize=9)
    ax.set_title(f"Feature Profile — {label}", color="#d4a843",
                 fontsize=12, fontweight="bold", pad=12)
    ax.tick_params(colors="#8b949e")
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#30363d")
    ax.xaxis.label.set_color("#8b949e")
    for tick in ax.get_xticklabels():
        tick.set_color("#8b949e")
    for tick in ax.get_yticklabels():
        tick.set_color("#e6edf3")

    plt.tight_layout()
    return fig


# ═══════════════════════════════════════════
# SIDEBAR NAVIGATION
# ═══════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 1rem 0 1.5rem;'>
        <div style='font-size:2.8rem;'>🎓</div>
        <div style='font-family:Playfair Display,serif; font-size:1.1rem;
                    font-weight:700; color:#d4a843;'>
            Teacher Predictor
        </div>
        <div style='font-size:.78rem; color:#8b949e; margin-top:.2rem;'>
            AI-Powered Effectiveness Analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        ["🏠 Home", "🔮 Predict", "📊 Analytics", "⚖️ Compare", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.divider()

    # Model status indicator
    model, model_err   = load_model()
    scaler, scaler_err = load_scaler()

    st.markdown("**System Status**")
    if model_err:
        st.error(f"❌ Model: {model_err}")
    else:
        st.success("✅ Model loaded")
    if scaler_err:
        st.error(f"❌ Scaler: {scaler_err}")
    else:
        st.success("✅ Scaler loaded")

    st.divider()
    st.markdown(
        "<div style='color:#8b949e; font-size:.78rem;'>"
        "v1.0 · Streamlit Community Cloud"
        "</div>",
        unsafe_allow_html=True
    )


# ═══════════════════════════════════════════
# PAGE: HOME
# ═══════════════════════════════════════════

if page == "🏠 Home":
    st.markdown("""
    <div class="hero-banner">
        <div class="hero-title">AI-Based Teacher<br>Effectiveness Predictor</div>
        <div class="hero-sub">
            Harness machine learning to evaluate and improve teaching quality —
            one prediction at a time.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    kpis = [
        ("🎯", "5", "Engineered Features"),
        ("🤖", "ML", "Powered Predictions"),
        ("⚡", "<1s", "Prediction Speed"),
        ("📤", "CSV", "Export Ready"),
    ]
    for col, (icon, value, label) in zip([col1, col2, col3, col4], kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:1.6rem;">{icon}</div>
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # How it works
    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        st.markdown("""
        <div class="section-header">
            <h2>🔬 How It Works</h2>
        </div>
        """, unsafe_allow_html=True)

        steps = [
            ("1️⃣", "Input Parameters",
             "Enter the teacher's AI Knowledge score, GPA, and Year of Study."),
            ("2️⃣", "Feature Engineering",
             "Raw inputs are automatically converted into 5 model features: "
             "Attendance, Feedback, Results, Experience, and Method."),
            ("3️⃣", "ML Prediction",
             "A trained scikit-learn model (with StandardScaler) produces a "
             "0–100 effectiveness score."),
            ("4️⃣", "Interpretation",
             "The score maps to Excellent (≥75), Good (≥50), or Needs Improvement (<50)."),
        ]
        for icon, title, desc in steps:
            st.markdown(f"""
            <div class="info-box">
                <strong>{icon} {title}</strong><br>
                <span style="font-size:.9rem; color:#8b949e;">{desc}</span>
            </div>
            """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="section-header">
            <h2>📐 Feature Map</h2>
        </div>
        """, unsafe_allow_html=True)

        feature_map = {
            "Attendance":  "AI Knowledge × 10",
            "Feedback":    "GPA ÷ 2",
            "Results":     "GPA × 10",
            "Experience":  "Year of Study",
            "Method":      "AI Knowledge ÷ 2",
        }
        df_fm = pd.DataFrame(
            list(feature_map.items()),
            columns=["Feature", "Formula"]
        )
        st.dataframe(df_fm, use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="success-box">
            💡 <strong>Tip:</strong> Navigate to the
            <em>Predict</em> page to run your first prediction!
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
# PAGE: PREDICT
# ═══════════════════════════════════════════

elif page == "🔮 Predict":
    st.markdown("""
    <div class="section-header">
        <h2>🔮 Predict Teacher Effectiveness</h2>
    </div>
    """, unsafe_allow_html=True)

    if model_err or scaler_err:
        st.markdown("""
        <div class="warn-box">
            ⚠️ <strong>Model not available.</strong> Please ensure
            <code>model/best_model.pkl</code> and
            <code>model/scaler.pkl</code> exist. Run
            <code>python generate_model.py</code> to create demo files.
        </div>
        """, unsafe_allow_html=True)

    left, right = st.columns([1, 1.1])

    with left:
        st.markdown("#### 👤 Teacher Information")
        teacher_name = st.text_input("Teacher Name", value="Teacher A",
                                     placeholder="Enter name…")

        st.markdown("#### 🎛️ Input Parameters")
        ai_knowledge = st.slider(
            "🤖 AI Knowledge Score", min_value=0.0, max_value=10.0,
            value=7.0, step=0.1,
            help="Teacher's proficiency in AI/tech tools (0 = none, 10 = expert)"
        )
        gpa = st.slider(
            "📚 GPA Score", min_value=0.0, max_value=10.0,
            value=8.0, step=0.1,
            help="Academic GPA on a 10-point scale"
        )
        year = st.select_slider(
            "📅 Year of Study",
            options=[1, 2, 3, 4, 5],
            value=3,
            help="Current year of professional study / experience level"
        )

        col_pred, col_reset = st.columns(2)
        with col_pred:
            predict_btn = st.button("🔮 Predict", use_container_width=True)
        with col_reset:
            reset_btn = st.button("🔄 Reset", use_container_width=True)

        if reset_btn:
            st.rerun()

    with right:
        st.markdown("#### 📊 Computed Features (Preview)")
        feats = compute_features(ai_knowledge, gpa, year)[0]
        feat_df = pd.DataFrame({
            "Feature":   ["Attendance", "Feedback", "Results", "Experience", "Method"],
            "Value":     [f"{feats[0]:.1f}", f"{feats[1]:.2f}",
                          f"{feats[2]:.1f}", f"{feats[3]:.0f}", f"{feats[4]:.2f}"],
            "Formula":   ["AI × 10", "GPA / 2", "GPA × 10", "Year", "AI / 2"],
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

        # Live feature bar chart
        fig = build_input_bar_chart(ai_knowledge, gpa, year, teacher_name)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ── Prediction trigger ──
    if predict_btn:
        if model_err:
            st.error("❌ Cannot predict — model file missing.")
        elif scaler_err:
            st.error("❌ Cannot predict — scaler file missing.")
        else:
            with st.spinner("⚙️  Running ML prediction…"):
                time.sleep(0.6)   # UX delay for realism
                try:
                    features = compute_features(ai_knowledge, gpa, year)
                    score    = predict_effectiveness(model, scaler, features)
                    score    = max(0.0, min(100.0, score))   # clamp to [0,100]
                    label, css_class, color = score_to_label(score)

                    st.markdown("---")
                    st.markdown("### 🏆 Prediction Result")

                    r1, r2, r3 = st.columns([1, 1.4, 1])
                    with r2:
                        st.markdown(f"""
                        <div class="result-card">
                            <div style="color:#8b949e; font-size:.85rem;
                                        text-transform:uppercase; letter-spacing:.1em;">
                                Effectiveness Score
                            </div>
                            <div class="result-score">{score:.1f}</div>
                            <div style="color:#8b949e; font-size:.8rem; margin:-.3rem 0 .6rem;">
                                out of 100
                            </div>
                            <div class="{css_class}">{label}</div>
                            <div style="color:#8b949e; margin-top:.8rem; font-size:.88rem;">
                                {teacher_name}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Score band description
                    st.markdown("<br>", unsafe_allow_html=True)
                    if score >= 75:
                        st.markdown("""
                        <div class="success-box">
                            🌟 <strong>Excellent!</strong>  This teacher demonstrates
                            outstanding effectiveness. Their AI knowledge, academic
                            performance, and experience level are all strong indicators
                            of superior teaching quality.
                        </div>
                        """, unsafe_allow_html=True)
                    elif score >= 50:
                        st.markdown("""
                        <div class="info-box">
                            👍 <strong>Good Performance.</strong>  This teacher shows
                            solid effectiveness with room for further growth — particularly
                            in AI integration and methodology.
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="warn-box">
                            ⚠️ <strong>Needs Improvement.</strong>  This teacher would
                            benefit from targeted development in AI knowledge, academic
                            upskilling, and pedagogical methods.
                        </div>
                        """, unsafe_allow_html=True)

                    # CSV download
                    st.markdown("<br>", unsafe_allow_html=True)
                    df_export = teacher_to_dataframe(
                        teacher_name, ai_knowledge, gpa, year,
                        score, label
                    )
                    csv_bytes = df_export.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="⬇️  Download Prediction as CSV",
                        data=csv_bytes,
                        file_name=f"prediction_{teacher_name.replace(' ','_')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                except Exception as e:
                    st.error(f"❌ Prediction error: {e}")


# ═══════════════════════════════════════════
# PAGE: ANALYTICS
# ═══════════════════════════════════════════

elif page == "📊 Analytics":
    st.markdown("""
    <div class="section-header">
        <h2>📊 Model Analytics</h2>
    </div>
    """, unsafe_allow_html=True)

    chart_dir = Path("charts")

    tab1, tab2, tab3 = st.tabs(
        ["📈 Actual vs Predicted", "🏅 Feature Importance", "🧮 Score Distribution"]
    )

    # ── Tab 1: Actual vs Predicted ──
    with tab1:
        avp_path = chart_dir / "actual_vs_predicted.png"
        if avp_path.exists():
            st.image(str(avp_path), caption="Actual vs Predicted Scores",
                     use_container_width=True)
        else:
            st.markdown("""
            <div class="warn-box">
                📂 <strong>Chart not found.</strong>
                Expected at <code>charts/actual_vs_predicted.png</code>.
                Run <code>python generate_model.py</code> to generate it.
            </div>
            """, unsafe_allow_html=True)

            # Generate an illustrative placeholder chart
            st.markdown("**Illustrative Demo (placeholder)**")
            np.random.seed(42)
            actual    = np.random.uniform(40, 95, 80)
            predicted = actual + np.random.normal(0, 5, 80)
            fig, ax   = plt.subplots(figsize=(7, 5))
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#1c2128")
            ax.scatter(actual, predicted, color="#d4a843", alpha=0.7,
                       edgecolors="#30363d", s=60, zorder=3)
            lims = [min(actual.min(), predicted.min()) - 2,
                    max(actual.max(), predicted.max()) + 2]
            ax.plot(lims, lims, "--", color="#8b949e", lw=1.5,
                    label="Perfect Prediction", zorder=2)
            ax.set_xlabel("Actual Score", color="#8b949e")
            ax.set_ylabel("Predicted Score", color="#8b949e")
            ax.set_title("Actual vs Predicted (Demo)", color="#d4a843",
                         fontsize=13, fontweight="bold")
            ax.tick_params(colors="#8b949e")
            ax.spines[["top", "right"]].set_visible(False)
            for sp in ["left", "bottom"]:
                ax.spines[sp].set_color("#30363d")
            ax.legend(facecolor="#1c2128", edgecolor="#30363d",
                      labelcolor="#8b949e")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # ── Tab 2: Feature Importance ──
    with tab2:
        fi_path = chart_dir / "feature_importance.png"
        if fi_path.exists():
            st.image(str(fi_path), caption="Feature Importance",
                     use_container_width=True)
        else:
            st.markdown("""
            <div class="warn-box">
                📂 <strong>Chart not found.</strong>
                Expected at <code>charts/feature_importance.png</code>.
            </div>
            """, unsafe_allow_html=True)

            # Placeholder importance chart
            st.markdown("**Illustrative Demo (placeholder)**")
            features   = ["Attendance", "Results", "Feedback", "Experience", "Method"]
            importance = [0.31, 0.27, 0.19, 0.14, 0.09]
            colors     = ["#d4a843", "#3dd6c0", "#a78bfa", "#3fb950", "#ff6b6b"]
            fig, ax    = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor("#161b22")
            ax.set_facecolor("#1c2128")
            bars = ax.barh(features, importance, color=colors, edgecolor="none", height=0.55)
            for bar, val in zip(bars, importance):
                ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                        f"{val:.2f}", va="center", color="#e6edf3", fontsize=9)
            ax.set_xlabel("Importance", color="#8b949e")
            ax.set_title("Feature Importance (Demo)", color="#d4a843",
                         fontsize=13, fontweight="bold")
            ax.tick_params(colors="#8b949e")
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.spines["left"].set_color("#30363d")
            for tick in ax.get_yticklabels():
                tick.set_color("#e6edf3")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # ── Tab 3: Score Distribution ──
    with tab3:
        st.markdown("**Distribution of Effectiveness Labels**")
        np.random.seed(7)
        scores = np.random.beta(2.5, 1.5, 200) * 100
        labels = ["🌟 Excellent" if s >= 75 else ("👍 Good" if s >= 50 else "⚠️ Needs Improvement")
                  for s in scores]
        label_counts = pd.Series(labels).value_counts()

        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.patch.set_facecolor("#161b22")
        bar_colors = {"🌟 Excellent": "#3fb950",
                      "👍 Good":      "#3dd6c0",
                      "⚠️ Needs Improvement": "#f85149"}

        # Bar chart
        ax1 = axes[0]
        ax1.set_facecolor("#1c2128")
        c   = [bar_colors.get(l, "#d4a843") for l in label_counts.index]
        ax1.bar(label_counts.index, label_counts.values, color=c, edgecolor="none", width=0.5)
        ax1.set_title("Count by Category", color="#d4a843", fontweight="bold")
        ax1.tick_params(colors="#8b949e")
        ax1.spines[["top","right"]].set_visible(False)
        for sp in ["left","bottom"]:
            ax1.spines[sp].set_color("#30363d")
        for tick in ax1.get_xticklabels():
            tick.set_color("#e6edf3"); tick.set_fontsize(8)

        # Histogram
        ax2 = axes[1]
        ax2.set_facecolor("#1c2128")
        ax2.hist(scores, bins=20, color="#d4a843", edgecolor="#0d1117", alpha=0.85)
        ax2.set_title("Score Distribution", color="#d4a843", fontweight="bold")
        ax2.set_xlabel("Score", color="#8b949e")
        ax2.set_ylabel("Count", color="#8b949e")
        ax2.tick_params(colors="#8b949e")
        ax2.spines[["top","right"]].set_visible(False)
        for sp in ["left","bottom"]:
            ax2.spines[sp].set_color("#30363d")

        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ═══════════════════════════════════════════
# PAGE: COMPARE
# ═══════════════════════════════════════════

elif page == "⚖️ Compare":
    st.markdown("""
    <div class="section-header">
        <h2>⚖️ Compare Two Teachers Side-by-Side</h2>
    </div>
    """, unsafe_allow_html=True)

    if model_err or scaler_err:
        st.markdown("""
        <div class="warn-box">
            ⚠️ Model/Scaler not loaded — comparison unavailable.
        </div>
        """, unsafe_allow_html=True)
    else:
        col_a, col_sep, col_b = st.columns([1, 0.05, 1])

        with col_a:
            st.markdown("#### 👤 Teacher A")
            name_a  = st.text_input("Name", value="Teacher A", key="name_a")
            aik_a   = st.slider("🤖 AI Knowledge", 0.0, 10.0, 6.0, 0.1, key="ai_a")
            gpa_a   = st.slider("📚 GPA", 0.0, 10.0, 7.5, 0.1, key="gpa_a")
            year_a  = st.select_slider("📅 Year", [1,2,3,4,5], 2, key="yr_a")

        with col_sep:
            st.markdown("<div style='border-left:1px solid #30363d; height:260px; margin-top:2rem;'></div>",
                        unsafe_allow_html=True)

        with col_b:
            st.markdown("#### 👤 Teacher B")
            name_b  = st.text_input("Name", value="Teacher B", key="name_b")
            aik_b   = st.slider("🤖 AI Knowledge", 0.0, 10.0, 8.0, 0.1, key="ai_b")
            gpa_b   = st.slider("📚 GPA", 0.0, 10.0, 9.0, 0.1, key="gpa_b")
            year_b  = st.select_slider("📅 Year", [1,2,3,4,5], 4, key="yr_b")

        compare_btn = st.button("⚖️ Compare Now", use_container_width=True)

        if compare_btn:
            with st.spinner("Comparing teachers…"):
                time.sleep(0.5)
                try:
                    feats_a  = compute_features(aik_a, gpa_a, year_a)
                    score_a  = max(0.0, min(100.0,
                                   predict_effectiveness(model, scaler, feats_a)))
                    label_a, _, color_a = score_to_label(score_a)

                    feats_b  = compute_features(aik_b, gpa_b, year_b)
                    score_b  = max(0.0, min(100.0,
                                   predict_effectiveness(model, scaler, feats_b)))
                    label_b, _, color_b = score_to_label(score_b)

                    st.markdown("---")
                    st.markdown("### 🏆 Comparison Results")

                    rc1, rc2 = st.columns(2)
                    for col, name, score, label, color in [
                        (rc1, name_a, score_a, label_a, color_a),
                        (rc2, name_b, score_b, label_b, color_b),
                    ]:
                        with col:
                            st.markdown(f"""
                            <div class="result-card" style="border-color:{color};
                                 box-shadow:0 0 30px {color}22;">
                                <div class="result-score" style="color:{color};">
                                    {score:.1f}
                                </div>
                                <div style="color:{color}; font-size:1.3rem;
                                            font-weight:700;">{label}</div>
                                <div style="color:#8b949e; margin-top:.5rem;">
                                    {name}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)

                    # Radar-style feature comparison chart
                    st.markdown("#### 📊 Feature Comparison")
                    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
                    fig.patch.set_facecolor("#161b22")
                    for ax, name, aik, gpa, yr, clr in [
                        (axes[0], name_a, aik_a, gpa_a, year_a, "#d4a843"),
                        (axes[1], name_b, aik_b, gpa_b, year_b, "#3dd6c0"),
                    ]:
                        feats = compute_features(aik, gpa, yr)[0]
                        fn    = ["Attendance","Feedback","Results","Experience","Method"]
                        maxv  = [100, 5, 100, 5, 5]
                        pcts  = [v/m*100 for v, m in zip(feats, maxv)]
                        ax.set_facecolor("#1c2128")
                        ax.barh(fn, pcts, color=clr, height=0.55,
                                edgecolor="none", alpha=0.85)
                        ax.set_xlim(0, 110)
                        ax.set_title(name, color=clr, fontweight="bold")
                        ax.tick_params(colors="#8b949e")
                        ax.spines[["top","right","bottom"]].set_visible(False)
                        ax.spines["left"].set_color("#30363d")
                        for t in ax.get_yticklabels():
                            t.set_color("#e6edf3")
                    plt.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    # Summary table
                    st.markdown("#### 📋 Side-by-Side Summary")
                    df_cmp = pd.DataFrame({
                        "Metric": ["Score", "Label", "AI Knowledge",
                                   "GPA", "Year", "Attendance",
                                   "Feedback", "Results"],
                        name_a:  [f"{score_a:.1f}", label_a, aik_a, gpa_a,
                                   year_a,
                                   f"{feats_a[0][0]:.1f}",
                                   f"{feats_a[0][1]:.2f}",
                                   f"{feats_a[0][2]:.1f}"],
                        name_b:  [f"{score_b:.1f}", label_b, aik_b, gpa_b,
                                   year_b,
                                   f"{feats_b[0][0]:.1f}",
                                   f"{feats_b[0][1]:.2f}",
                                   f"{feats_b[0][2]:.1f}"],
                    })
                    st.dataframe(df_cmp, use_container_width=True, hide_index=True)

                    # Winner banner
                    if score_a > score_b:
                        winner = name_a
                        diff   = score_a - score_b
                    elif score_b > score_a:
                        winner = name_b
                        diff   = score_b - score_a
                    else:
                        winner = None

                    if winner:
                        st.markdown(f"""
                        <div class="success-box">
                            🏆 <strong>{winner}</strong> leads by
                            <strong>{diff:.1f} points</strong>!
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="info-box">
                            🤝 It's a tie! Both teachers are equally effective.
                        </div>
                        """, unsafe_allow_html=True)

                    # Download combined CSV
                    df_dl = pd.concat([
                        teacher_to_dataframe(name_a, aik_a, gpa_a,
                                             year_a, score_a, label_a),
                        teacher_to_dataframe(name_b, aik_b, gpa_b,
                                             year_b, score_b, label_b),
                    ], ignore_index=True)
                    st.download_button(
                        "⬇️  Download Comparison CSV",
                        data=df_dl.to_csv(index=False).encode("utf-8"),
                        file_name="teacher_comparison.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )

                except Exception as e:
                    st.error(f"❌ Comparison error: {e}")


# ═══════════════════════════════════════════
# PAGE: ABOUT
# ═══════════════════════════════════════════

elif page == "ℹ️ About":
    st.markdown("""
    <div class="section-header">
        <h2>ℹ️ About This Project</h2>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 0.8])
    with c1:
        st.markdown("""
        <div class="info-box">
        <h4 style="margin:0 0 .5rem;">🎓 Project Overview</h4>
        The <strong>AI-Based Teacher Effectiveness Predictor</strong> applies
        supervised machine learning to evaluate teacher performance based on
        key academic and professional indicators. The model was trained on
        institutional data encompassing attendance patterns, student feedback,
        exam results, years of experience, and teaching methodology scores.
        </div>

        <div class="info-box" style="margin-top:.8rem;">
        <h4 style="margin:0 0 .5rem;">🛠️ Tech Stack</h4>
        <ul style="margin:0; padding-left:1.2rem; color:#8b949e;">
            <li>Python 3.10+</li>
            <li>Streamlit — web interface</li>
            <li>scikit-learn — ML model &amp; scaler</li>
            <li>joblib — model serialization</li>
            <li>Pandas / NumPy — data handling</li>
            <li>Matplotlib — visualization</li>
        </ul>
        </div>

        <div class="info-box" style="margin-top:.8rem;">
        <h4 style="margin:0 0 .5rem;">📁 Project Structure</h4>
        <pre style="color:#3dd6c0; font-size:.82rem; margin:0;">
Teacher-ML-Project/
├── app.py
├── requirements.txt
├── README.md
├── generate_model.py
├── model/
│   ├── best_model.pkl
│   └── scaler.pkl
└── charts/
    ├── actual_vs_predicted.png
    └── feature_importance.png</pre>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-box">
        <h4 style="margin:0 0 .5rem;">🚀 Deployment</h4>
        <ol style="margin:0; padding-left:1.2rem; color:#8b949e; font-size:.92rem;">
            <li>Push repo to GitHub</li>
            <li>Visit share.streamlit.io</li>
            <li>Connect GitHub repo</li>
            <li>Set main file: <code>app.py</code></li>
            <li>Deploy! 🎉</li>
        </ol>
        </div>

        <div class="info-box" style="margin-top:.8rem;">
        <h4 style="margin:0 0 .5rem;">🏷️ Score Labels</h4>
        <table style="width:100%; font-size:.9rem; color:#e6edf3;">
            <tr>
                <td>🌟 Excellent</td>
                <td style="color:#3fb950;">Score ≥ 75</td>
            </tr>
            <tr>
                <td>👍 Good</td>
                <td style="color:#3dd6c0;">50 ≤ Score &lt; 75</td>
            </tr>
            <tr>
                <td>⚠️ Needs Improvement</td>
                <td style="color:#f85149;">Score &lt; 50</td>
            </tr>
        </table>
        </div>

        <div class="info-box" style="margin-top:.8rem;">
        <h4 style="margin:0 0 .5rem;">📬 Contact</h4>
        <span style="color:#8b949e; font-size:.88rem;">
            Built with ❤️ using Streamlit &amp; scikit-learn.<br>
            Contributions welcome via GitHub Pull Requests.
        </span>
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
# FOOTER (all pages)
# ═══════════════════════════════════════════

st.markdown("""
<div class="footer">
    🎓 <strong>AI-Based Teacher Effectiveness Predictor</strong> &nbsp;|&nbsp;
    Built with Streamlit &amp; scikit-learn &nbsp;|&nbsp;
    <a href="https://streamlit.io" style="color:#d4a843; text-decoration:none;">
        Streamlit Community Cloud
    </a>
    &nbsp;|&nbsp; v1.0
</div>
""", unsafe_allow_html=True)
