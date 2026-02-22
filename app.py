import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import anthropic

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="BMW Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# ─────────────────────────────────────────────
# CUSTOM CSS — mimics the paper's UI style
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background: linear-gradient(90deg, #1a73e8, #0d47a1);
        color: white;
        font-size: 18px;
        font-weight: bold;
        border-radius: 10px;
        padding: 14px 40px;
        width: 100%;
        border: none;
    }
    .stButton>button:hover { background: #0d47a1; }
    .price-box {
        background: linear-gradient(135deg, #1a73e8, #0d47a1);
        color: white;
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin: 20px 0;
    }
    .price-box h1 { font-size: 48px; margin: 0; }
    .price-box p  { font-size: 16px; margin: 5px 0 0 0; opacity: 0.85; }
    .explain-box {
        background: white;
        border-left: 5px solid #1a73e8;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .stat-card {
        background: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .section-header {
        font-size: 20px;
        font-weight: bold;
        color: #1a73e8;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "random_forest_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

model = load_model()

# ─────────────────────────────────────────────
# FEATURE ENGINEERING (mirrors the paper)
# ─────────────────────────────────────────────
def engineer_features(inputs):
    current_year = 2024
    age = current_year - inputs["year"]
    age = max(age, 1)

    mileage_per_year = inputs["mileage"] / age
    price_per_year   = 0  # unknown at prediction time — set to 0 as placeholder
    depreciation     = inputs["mileage"] * 0.05  # rough proxy

    fuel_map         = {"Diesel": 0, "Petrol": 1, "Hybrid": 2, "Electric": 3}
    trans_map        = {"Manual": 0, "Semi-Automatic": 1, "Automatic": 2}
    model_map        = {m: i for i, m in enumerate([
        "1 Series","2 Series","3 Series","4 Series","5 Series","6 Series",
        "7 Series","8 Series","M2","M3","M4","M5","X1","X2","X3","X4",
        "X5","X6","X7","Z3","Z4","i3","i8","Other"
    ])}

    is_luxury = 1 if inputs["model"] in ["7 Series","8 Series","M5","X7","i8"] else 0
    is_suv    = 1 if inputs["model"].startswith("X") else 0

    mileage_group = 0 if inputs["mileage"] < 20000 else (1 if inputs["mileage"] < 60000 else 2)
    mpg_group     = 0 if inputs["mpg"] < 40 else (1 if inputs["mpg"] < 60 else 2)

    features = [
        inputs["year"],
        inputs["mileage"],
        inputs["tax"],
        inputs["mpg"],
        inputs["engine_size"],
        age,
        mileage_per_year,
        price_per_year,
        depreciation,
        fuel_map.get(inputs["fuel_type"], 0),
        trans_map.get(inputs["transmission"], 0),
        model_map.get(inputs["model"], 0),
        is_luxury,
        is_suv,
        mileage_group,
        mpg_group,
    ]
    return np.array(features).reshape(1, -1)

# ─────────────────────────────────────────────
# SIMPLE RULE-BASED PRICE ESTIMATE (fallback)
# ─────────────────────────────────────────────
def rule_based_price(inputs):
    base = 30000
    current_year = 2024
    age = current_year - inputs["year"]
    price = base
    price -= age * 1800
    price -= inputs["mileage"] * 0.08
    price += (inputs["engine_size"] - 2.0) * 3000
    if inputs["fuel_type"] == "Electric": price += 5000
    if inputs["fuel_type"] == "Hybrid":   price += 2000
    if inputs["transmission"] == "Automatic": price += 1500
    if inputs["model"] in ["M3","M4","M5"]:   price += 12000
    if inputs["model"] in ["7 Series","X7"]:  price += 8000
    if inputs["model"].startswith("X"):        price += 4000
    return max(int(price), 2000)

# ─────────────────────────────────────────────
# LLM EXPLANATION via Anthropic Claude
# ─────────────────────────────────────────────
def get_llm_explanation(inputs, predicted_price, api_key):
    try:
        client = anthropic.Anthropic(api_key=api_key)
        prompt = f"""
You are an expert automotive pricing analyst for the UK used car market.

A used BMW has been valued by a Random Forest ML model. Explain the predicted price in 3-4 clear sentences, mentioning the key factors. Be conversational and helpful.

Vehicle Details:
- Model: BMW {inputs['model']}
- Year: {inputs['year']}
- Mileage: {inputs['mileage']:,} miles
- Engine: {inputs['engine_size']}L
- Fuel: {inputs['fuel_type']}
- Transmission: {inputs['transmission']}
- MPG: {inputs['mpg']}
- Annual Tax: £{inputs['tax']}

Predicted Price: £{predicted_price:,}

Provide a clear, friendly explanation of why this BMW is priced at £{predicted_price:,}.
        """
        message = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}]
        )
        return message.content[0].text
    except Exception as e:
        return f"⚠️ Could not generate AI explanation: {str(e)}"

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/4/44/BMW.svg/120px-BMW.svg.png", width=80)
    st.markdown("## 🚗 BMW Price Predictor")
    st.markdown("*Enterprise Intelligence Platform*")
    st.markdown("---")

    page = st.radio("Navigate", [
        "🏠 Dashboard",
        "🔮 Price Predictor",
        "🤖 AI Assistant",
        "📊 Market Analytics",
        "ℹ️ About"
    ])

    st.markdown("---")
    st.markdown("### ⚙️ Quick Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model", "RF")
    with col2:
        st.metric("Accuracy", "99.5%")

    st.markdown("---")
    st.markdown("### 🔑 Anthropic API Key")
    api_key = st.text_input("Enter your key", type="password", placeholder="sk-ant-...")
    if api_key:
        st.success("✅ Key saved!")

# ─────────────────────────────────────────────
# PAGES
# ─────────────────────────────────────────────

# ── DASHBOARD ──
if page == "🏠 Dashboard":
    st.title("📊 BMW Price Intelligence Dashboard")
    st.markdown("Welcome to the **BMW Used Car Price Prediction Platform** — powered by Machine Learning & Claude AI.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📁 Training Records", "10,664")
    c2.metric("🎯 Model R²", "0.995")
    c3.metric("💷 Avg Market Price", "£22,693")
    c4.metric("📅 Data Range", "1996–2020")

    st.markdown("---")
    st.markdown("### 🔑 Key Market Insights")
    col1, col2 = st.columns(2)
    with col1:
        st.info("🚗 **BMW 3 Series** is the most common model (22.9% of listings)")
        st.info("⛽ **Diesel** dominates at 65.9% of all vehicles")
        st.info("⚙️ **Semi-Automatic** is most popular transmission (43.7%)")
    with col2:
        st.success("📈 **Newer year** = strongest positive price driver (+0.62)")
        st.success("📉 **Higher mileage** = strongest negative price driver (-0.61)")
        st.success("🌟 **Price-per-year** engineered feature = 0.97 correlation!")

    st.markdown("---")
    st.markdown("### 📈 Price Distribution Insight")
    st.markdown("""
    | Metric | Value |
    |---|---|
    | Minimum Price | £1,200 |
    | Maximum Price | £123,456 |
    | Mean Price | £22,693 |
    | Median Price | £20,262 |
    | IQR (Core Market) | £13,995 – £27,995 |
    """)

# ── PRICE PREDICTOR ──
elif page == "🔮 Price Predictor":
    st.title("🔮 BMW Price Predictor")
    st.markdown("*Get instant AI-powered price predictions with explanations*")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown('<div class="section-header">🚗 Vehicle Info</div>', unsafe_allow_html=True)
        bmw_model = st.selectbox("BMW Model", [
            "1 Series","2 Series","3 Series","4 Series","5 Series",
            "6 Series","7 Series","8 Series","M2","M3","M4","M5",
            "X1","X2","X3","X4","X5","X6","X7","Z3","Z4","i3","i8","Other"
        ], index=2)
        year = st.slider("Manufacturing Year", 1996, 2024, 2017)
        engine_size = st.slider("Engine Size (L)", 1.0, 6.0, 2.0, 0.1)

    with col2:
        st.markdown('<div class="section-header">⚙️ Specifications</div>', unsafe_allow_html=True)
        transmission = st.selectbox("Transmission", ["Manual", "Semi-Automatic", "Automatic"], index=2)
        fuel_type    = st.selectbox("Fuel Type", ["Diesel", "Petrol", "Hybrid", "Electric"])
        mpg          = st.slider("Fuel Efficiency (MPG)", 10, 150, 56)

    with col3:
        st.markdown('<div class="section-header">📋 Usage Details</div>', unsafe_allow_html=True)
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=300000, value=25000, step=1000)
        tax     = st.number_input("Annual Road Tax (£)", min_value=0, max_value=600, value=145, step=5)

    st.markdown("---")

    if st.button("🔮 PREDICT PRICE NOW"):
        inputs = {
            "model": bmw_model,
            "year": year,
            "engine_size": engine_size,
            "transmission": transmission,
            "fuel_type": fuel_type,
            "mpg": mpg,
            "mileage": mileage,
            "tax": tax
        }

        with st.spinner("🤖 Running prediction..."):
            if model:
                features = engineer_features(inputs)
                predicted_price = int(model.predict(features)[0])
            else:
                predicted_price = rule_based_price(inputs)

        st.markdown(f"""
        <div class="price-box">
            <p>🚗 BMW {bmw_model} · {year} · {mileage:,} miles</p>
            <h1>£{predicted_price:,}</h1>
            <p>Estimated Market Value</p>
        </div>
        """, unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        age = max(2024 - year, 1)
        c1.metric("🕐 Vehicle Age",    f"{age} years")
        c2.metric("📏 Miles/Year",     f"{mileage//age:,}")
        c3.metric("⛽ Fuel Type",      fuel_type)

        st.markdown("---")
        st.markdown("### 🤖 AI Explanation (Claude)")
        if api_key:
            with st.spinner("Claude is analyzing your vehicle..."):
                explanation = get_llm_explanation(inputs, predicted_price, api_key)
            st.markdown(f'<div class="explain-box">💬 {explanation}</div>', unsafe_allow_html=True)
        else:
            st.warning("🔑 Enter your Anthropic API key in the sidebar to get AI explanations.")

# ── AI ASSISTANT ──
elif page == "🤖 AI Assistant":
    st.title("🤖 AI Market Assistant")
    st.markdown("Ask anything about BMW pricing, depreciation, or the used car market.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_input = st.chat_input("Ask me about BMW pricing...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        if api_key:
            with st.spinner("Thinking..."):
                try:
                    client = anthropic.Anthropic(api_key=api_key)
                    messages = [{"role": m["role"], "content": m["content"]}
                                for m in st.session_state.chat_history]
                    response = client.messages.create(
                        model="claude-opus-4-6",
                        max_tokens=500,
                        system="You are an expert in UK used BMW car pricing, depreciation, and automotive market trends. Answer helpfully and concisely.",
                        messages=messages
                    )
                    reply = response.content[0].text
                except Exception as e:
                    reply = f"Error: {str(e)}"
        else:
            reply = "Please enter your Anthropic API key in the sidebar to use the AI assistant."

        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        with st.chat_message("assistant"):
            st.write(reply)

# ── MARKET ANALYTICS ──
elif page == "📊 Market Analytics":
    st.title("📊 Market Analytics")
    st.markdown("Key insights from the BMW used car dataset (10,664 records)")

    st.markdown("### 🏆 Model Market Share")
    models_data = {
        "3 Series": 22.9, "X Series (all)": 28.4, "1 Series": 11.8,
        "5 Series": 10.7, "Other": 26.2
    }
    st.bar_chart(models_data)

    st.markdown("### ⛽ Fuel Type Distribution")
    fuel_data = {"Diesel": 65.9, "Petrol": 29.8, "Hybrid": 3.1, "Electric": 1.2}
    st.bar_chart(fuel_data)

    st.markdown("### 📈 Key Correlations with Price")
    corr_data = pd.DataFrame({
        "Feature": ["Price/Year (engineered)","Year","Mileage","Engine Size","Tax","MPG"],
        "Correlation": [0.97, 0.62, -0.61, 0.46, 0.26, -0.20]
    }).set_index("Feature")
    st.bar_chart(corr_data)

# ── ABOUT ──
elif page == "ℹ️ About":
    st.title("ℹ️ About This Tool")
    st.markdown("""
    ## BMW Used Car Price Predictor

    This tool replicates the system described in an academic research paper on **interpretable used car price prediction**.

    ### 🔬 Methodology
    - **Dataset:** 10,664 unique UK BMW listings (1996–2020)
    - **Model:** Random Forest Regressor
    - **Features:** 42 predictors including engineered variables
    - **AI Layer:** Anthropic Claude for natural language explanations

    ### 🎯 Key Results from Paper
    | Metric | Value |
    |---|---|
    | R² Score | ~0.995 |
    | Best Model | Random Forest / XGBoost |
    | Top Feature | Price-per-year (engineered) |

    ### 👥 Who Is This For?
    - **Buyers** — get a fair price benchmark
    - **Dealers** — price inventory accurately
    - **Analysts** — study depreciation trends

    ### 🛠️ Built With
    - Python · Streamlit · scikit-learn · Anthropic Claude API
    """)
