from datetime import datetime, timedelta
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Fraud Risk Checker", page_icon="🛡️", layout="wide")

DEFAULT_CSV_PATH = "sample_transactions.csv"
MODEL_PATH = "fraud_model.json"
REFERENCE_START = datetime(2024, 1, 1, 0, 0)  # Base reference for time calculation

# ----------------------------- Helper Functions ----------------------------- #
def format_time(minutes_elapsed):
    """Converts raw minutes into a formatted date like 'April 11th, 12:19 pm'"""
    try:
        dt = REFERENCE_START + timedelta(minutes=float(minutes_elapsed))
        day = dt.day
        # Determine the correct ordinal suffix
        suffix = "th" if 11 <= day % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        hour_12 = dt.strftime("%I").lstrip("0") or "12"
        am_pm = dt.strftime("%p").lower()
        return f"{dt.strftime('%B')} {day}{suffix}, {hour_12}:{dt.strftime('%M')} {am_pm}"
    except:
        return "Invalid Time"

# ----------------------------- Styling ----------------------------- #
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #1a1230 0%, #0b0c14 45%, #06070c 100%);
        color: #f2f0f7;
    }

    h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

    .hero {
        padding: 2rem;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(124,58,237,0.15), rgba(30,27,75,0.4));
        border: 1px solid rgba(255,255,255,0.08);
        margin-bottom: 2rem;
        backdrop-filter: blur(8px);
    }
    .hero h1 { margin: 0; color: #ffffff; font-size: 2.2rem; font-weight: 700; }
    .hero p { margin: 0.5rem 0 0 0; color: #a5b4fc; font-size: 1.05rem; }

    .risk-box {
        padding: 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        background: rgba(255, 255, 255, 0.03);
        margin-top: 1rem;
        backdrop-filter: blur(10px);
    }
    .risk-box.high { border-left: 5px solid #ef4444; background: rgba(239, 68, 68, 0.05); }
    .risk-box.moderate { border-left: 5px solid #f97316; background: rgba(249, 115, 22, 0.05); }
    .risk-box.low { border-left: 5px solid #22c55e; background: rgba(34, 197, 94, 0.05); }

    .risk-title { font-size: 1.3rem; font-weight: 600; margin-bottom: 0.25rem; }
    .risk-sub { font-size: 0.95rem; color: #94a3b8; }
    
    /* Sleek Custom Progress Bar Tracker */
    .prob-track {
        background: rgba(255,255,255,0.1);
        border-radius: 999px;
        height: 8px;
        margin: 1.2rem 0 0.8rem 0;
        overflow: hidden;
    }
    .prob-fill { height: 100%; border-radius: 999px; transition: width 0.5s ease-in-out; }

    /* Fix for Streamlit Metric Truncation */
    [data-testid="stMetricValue"] > div {
        font-size: 1.45rem !important; 
    }

    div[data-testid="stButton"] button {
        background: linear-gradient(90deg, #6366f1 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.6rem 2rem !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
        width: 100%;
        margin-top: 1rem;
    }
    div[data-testid="stButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(99, 102, 241, 0.4);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- App Header ----------------------------- #
st.markdown(
    """
    <div class="hero">
        <h1>🛡️ Real-Time Fraud Risk Analyzer</h1>
        <p>Evaluate live individual transaction profiles against structural anomalies and risk vectors.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Data & Model Loading ----------------------------- #
@st.cache_data
def load_default_data():
    try:
        return pd.read_csv(DEFAULT_CSV_PATH)
    except Exception:
        return pd.DataFrame()

@st.cache_resource
def load_xgb_model():
    try:
        bst = xgb.Booster()
        bst.load_model(MODEL_PATH)
        return bst
    except Exception:
        return None

df = load_default_data()
model = load_xgb_model()

# ----------------------------- Sidebar Layout ----------------------------- #
with st.sidebar:
    st.header("⚙️ Configuration")
    
    uploaded_file = st.file_uploader("Upload custom transaction ledger (.csv)", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("Custom data loaded successfully!")
        except Exception as e:
            st.sidebar.error(f"Error reading file: {e}")

    st.markdown("---")
    st.subheader("Risk Sensitivity Cutoffs")
    # Updated default values and range
    high_cutoff = st.slider("High Risk Threshold", 0.0, 1.0, 0.91, step=0.01)
    moderate_cutoff = st.slider("Moderate Risk Threshold", 0.0, 1.0, 0.10, step=0.01)

# ----------------------------- Main App Workspace ----------------------------- #
if df.empty:
    st.warning("⚠️ No dataset available. Please upload a valid CSV file in the sidebar config panel.")
else:
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.subheader("🔍 Select Transaction")
        
        # Create user-friendly labels for the dropdown
        df["display_label"] = df.apply(
            lambda r: f"Index {r.name} | Amount: ${r.get('Amount', 0):,.2f} | Time: {format_time(r.get('Time', 0))}", axis=1
        )
        
        selected_label = st.selectbox(
            "Choose a target profile to evaluate:",
            options=df["display_label"].tolist(),
            label_visibility="collapsed"
        )
        
        selected_idx = df[df["display_label"] == selected_label].index[0]
        row = df.loc[selected_idx]

        st.markdown("### 📊 Live Transaction Profile")
        
        # Display nicely formatted metrics with adjusted spacing to prevent truncation
        m_col1, m_col2 = st.columns([1, 1.5])
        with m_col1:
            st.metric(label="Transaction Amount", value=f"${row.get('Amount', 0.0):,.2f}")
        with m_col2:
            st.metric(label="Date & Time", value=format_time(row.get('Time', 0)))
        
        run_analysis = st.button("Analyze Risk Vector", use_container_width=True)

    with col2:
        st.subheader("⚡ Risk Evaluation Summary")
        
        if run_analysis:
            if model is None:
                st.error("Model engine missing. Please verify that 'fraud_model.json' rests in the active root directory.")
            else:
                # Prepare data for prediction
                drop_cols = ["display_label"]
                feature_row = row.drop(labels=[c for c in drop_cols if c in row.index])
                features_df = pd.DataFrame([feature_row])
                dmatrix = xgb.DMatrix(features_df)
                prob = float(model.predict(dmatrix)[0])

                if prob >= high_cutoff:
                    tier, css_class, color, icon = "High Risk Level", "high", "#ef4444", "🔴"
                    blurb = "This specific architectural fingerprint closely aligns with confirmed fraud flags."
                elif prob >= moderate_cutoff:
                    tier, css_class, color, icon = "Moderate Risk Level", "moderate", "#f97316", "🟠"
                    blurb = "Minor vector anomalies identified. Deserves immediate operational oversight."
                else:
                    tier, css_class, color, icon = "Low Risk Level", "low", "#22c55e", "🟢"
                    blurb = "Normal transaction pattern. Minimal anomaly indicators present."

                # HTML Info Box with Reverted Horizontal Bar
                st.markdown(
                    f"""
                    <div class="risk-box {css_class}">
                        <div class="risk-title">{icon} {tier}</div>
                        <div class="risk-sub">{blurb}</div>
                        <div class="prob-track">
                            <div class="prob-fill" style="width:{min(prob,1.0)*100:.1f}%; background:{color};"></div>
                        </div>
                        <div class="risk-sub" style="margin-top:0.5rem; color:#ffffff;">
                            Calculated Probability Vector: <b style="color:{color}; font-size:1.15rem;">{prob:.2%}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        else:
            st.info("👈 Configure thresholds or change selection parameters and click 'Analyze Risk Vector' to view performance analysis.")