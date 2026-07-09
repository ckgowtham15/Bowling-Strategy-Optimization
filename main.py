import pickle
import pandas as pd

from src.load_data import load_data
from src.features import prepare_features
from src.train_model import train_model
from src.delivery_logic import get_bowler_type, recommend_delivery

DATA_PATH = "data/csk_vs_rcb_feature_engineered.xlsx"
MODEL_PATH = "models/wicket_model.pkl"

# ---------------- LOAD & TRAIN ----------------
df = load_data(DATA_PATH)
X, y = prepare_features(df)

auc = train_model(X, y, MODEL_PATH)
print("\nModel ROC-AUC Score:", round(auc, 3))

# ---------------- MATCH CONTEXT ----------------
match_context = {
    'phase_code': 3,
    'over_num': 18,
    'ball_num': 2,
    'bowler_enc': 12,
    'batsman_enc': 45,
    'venue_enc': 3,
    'batsman_strike_rate': 165,
    'last5_runs': 18,
    'last5_wickets': 1,
    'sum_last3_runs': 10,
    'wickets_last3': 1,
    'fast_delivery': 1,
    'spin_delivery': 0
}

# ---------------- LOAD MODEL ----------------
model = pickle.load(open(MODEL_PATH, "rb"))

# ✅ Align prediction features with trained model
model_features = model.feature_names_in_
predict_df = pd.DataFrame(0, columns=model_features, index=[0])

for key, value in match_context.items():
    if key in predict_df.columns:
        predict_df.at[0, key] = value

wicket_prob = model.predict_proba(predict_df)[0][1]

# ---------------- STRATEGY ----------------
bowler_type = get_bowler_type(match_context)
recommendation, backup = recommend_delivery(
    bowler_type,
    phase="Death",
    wicket_prob=wicket_prob
)

# ---------------- OUTPUT ----------------
print("\n======= BOWLING STRATEGY RECOMMENDATION =======")
print("Bowler Type        :", bowler_type)
print("Wicket Probability :", round(wicket_prob, 2))
print("Recommended Ball   :", recommendation)
print("Alternate Option   :", backup)
print("==============================================")