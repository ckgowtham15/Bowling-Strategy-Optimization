import streamlit as st
import pickle
import pandas as pd
import os

from src.load_data import load_data
from src.features import prepare_features
from src.train_model import train_model
from src.delivery_logic import get_bowler_type, recommend_delivery

st.set_page_config(page_title="Bowling Strategy Optimizer", layout="centered")

st.title("🏏 Bowling Strategy Optimization System")

DATA_PATH = "data/csk_vs_rcb_feature_engineered.xlsx"
MODEL_PATH = "models/wicket_model.pkl"

# ---------------- LOAD / TRAIN MODEL ----------------
@st.cache_resource
def load_or_train_model():
    df = load_data(DATA_PATH)
    X, y = prepare_features(df)
    os.makedirs("models", exist_ok=True)
    train_model(X, y, MODEL_PATH)
    return pickle.load(open(MODEL_PATH, "rb"))

model = load_or_train_model()

# ---------------- USER INPUT ----------------
st.subheader("📋 Match Situation Input")

phase = st.selectbox("Match Phase", ["Powerplay", "Middle", "Death"])
phase_code = {"Powerplay": 1, "Middle": 2, "Death": 3}[phase]

over_num = st.slider("Over Number", 1, 20, 18)
ball_num = st.slider("Ball Number", 1, 6, 2)

bowler_type_input = st.selectbox("Bowler Type", ["FAST", "SPIN"])
fast_delivery = 1 if bowler_type_input == "FAST" else 0
spin_delivery = 1 if bowler_type_input == "SPIN" else 0

batsman_strike_rate = st.slider("Batsman Strike Rate", 50, 250, 160)
last5_runs = st.slider("Runs in Last 5 Balls", 0, 30, 18)
last5_wickets = st.slider("Wickets in Last 5 Balls", 0, 5, 1)

# Encoded placeholders (same as before)
match_context = {
    'phase_code': phase_code,
    'over_num': over_num,
    'ball_num': ball_num,
    'bowler_enc': 10,
    'batsman_enc': 20,
    'venue_enc': 3,
    'batsman_strike_rate': batsman_strike_rate,
    'last5_runs': last5_runs,
    'last5_wickets': last5_wickets,
    'sum_last3_runs': last5_runs // 2,
    'wickets_last3': last5_wickets // 2,
    'fast_delivery': fast_delivery,
    'spin_delivery': spin_delivery
}

# ---------------- BUTTON ----------------
st.markdown("---")
generate = st.button("🎯 Generate Bowling Strategy")

# ---------------- PREDICT ONLY ON CLICK ----------------
if generate:
    model_features = model.feature_names_in_
    predict_df = pd.DataFrame(0, columns=model_features, index=[0])

    for key, value in match_context.items():
        if key in predict_df.columns:
            predict_df.at[0, key] = value

    wicket_prob = model.predict_proba(predict_df)[0][1]

    bowler_type = get_bowler_type(match_context)
    delivery, backup = recommend_delivery(bowler_type, phase, wicket_prob)

    # ✅ EXACT SAME FORMAT AS BEFORE
    output_text = f"""
======= BOWLING STRATEGY RECOMMENDATION =======
Bowler Type        : {bowler_type}
Wicket Probability : {wicket_prob:.2f}
Recommended Ball   : {delivery}
Alternate Option   : {backup}
==============================================
"""

    st.text(output_text)