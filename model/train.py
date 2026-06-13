"""
Run from project root: conda run -n worldcup_project python model/train.py
Outputs: artifacts/model.pkl, artifacts/elo.pkl, artifacts/form_history.pkl
"""
import sys, os
# Ensure project root is on the path so `model` package resolves
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
import pickle
import pandas as pd
import numpy as np
from collections import defaultdict
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score
import joblib

from model.elo import get_elo, update_elo, get_k_factor, save_elo

# -- 1. Load data
print("Loading data...")
results  = pd.read_csv("data/results.csv")
rankings = pd.read_csv("data/rankings.csv")

results["date"] = pd.to_datetime(results["date"])

# -- 2. Name normalization
SAFE_MAPPING = {
    "Dahomey": "Benin",
    "Upper Volta": "Burkina Faso",
    "Swaziland": "Eswatini",
    "Burma": "Myanmar",
    "Nyasaland": "Malawi",
    "Malaya": "Malaysia",
    "Ceylon": "Sri Lanka",
    "Dutch East Indies": "Indonesia",
}

NAME_FIX = {
    "Czech Republic": "Czechia",
    "Ivory Coast": "Côte d'Ivoire",
    "South Korea": "Korea Republic",
    "North Korea": "Korea DPR",
    "United States": "USA",
    "Iran": "IR Iran",
    "Turkey": "Türkiye",
    "Curacao": "Curaçao",
}

for col in ["home_team", "away_team"]:
    results[col] = results[col].replace(SAFE_MAPPING).replace(NAME_FIX)

rankings["country_full"] = rankings["country_full"].replace(NAME_FIX)

# -- 3. Get latest ranking per team
rankings["rank_date"] = pd.to_datetime(rankings["rank_date"])
rank_latest = (
    rankings.sort_values("rank_date")
    .groupby("country_full")
    .tail(1)
    [["country_full", "rank", "total_points"]]
)

# -- 4. Filter to FIFA teams + 1990+
fifa_teams = set(rank_latest["country_full"])
data = results[
    (results["date"] >= "1990-01-01") &
    (results["date"] < "2026-01-01") &
    results["home_team"].isin(fifa_teams) &
    results["away_team"].isin(fifa_teams)
].copy()

data = data.dropna(subset=["home_score", "away_score"])
data["home_score"] = data["home_score"].astype(int)
data["away_score"] = data["away_score"].astype(int)

# -- 5. Merge ranking features
data = data.merge(rank_latest, left_on="home_team", right_on="country_full", how="left") \
           .rename(columns={"rank": "home_rank", "total_points": "home_points"}) \
           .drop(columns=["country_full"])

data = data.merge(rank_latest, left_on="away_team", right_on="country_full", how="left") \
           .rename(columns={"rank": "away_rank", "total_points": "away_points"}) \
           .drop(columns=["country_full"])

data = data.dropna(subset=["home_rank", "away_rank"])

# -- 6. Feature engineering
data["home_adv"]    = (~data["neutral"]).astype(int)
data["rank_diff"]   = data["away_rank"] - data["home_rank"]
data["points_diff"] = data["home_points"] - data["away_points"]
data["rank_adv"]    = (data["home_rank"] < data["away_rank"]).astype(int)

def get_result(row):
    if row["home_score"] > row["away_score"]: return "H"
    elif row["home_score"] < row["away_score"]: return "A"
    return "D"

data["result"] = data.apply(get_result, axis=1)

# -- 7. Build Elo ratings (replay all historical matches)
print("Building Elo ratings from historical data...")
elo_ratings = {}
df_sorted = data.sort_values("date").reset_index(drop=True)

home_elos, away_elos, k_used = [], [], []
for _, row in df_sorted.iterrows():
    home_elos.append(get_elo(elo_ratings, row["home_team"]))
    away_elos.append(get_elo(elo_ratings, row["away_team"]))
    k_used.append(get_k_factor(row["tournament"]))
    update_elo(elo_ratings, row["home_team"], row["away_team"],
               int(row["home_score"]), int(row["away_score"]), row["tournament"])

df_sorted["home_elo"] = home_elos
df_sorted["away_elo"] = away_elos
df_sorted["elo_diff"] = df_sorted["home_elo"] - df_sorted["away_elo"]
df_sorted["k_factor"] = k_used

# -- 8. Form features (last 5 matches)
print("Computing form features...")
history = defaultdict(list)
home_form_list, away_form_list = [], []

for _, row in df_sorted.iterrows():
    home, away = row["home_team"], row["away_team"]
    h5 = history[home][-5:]; a5 = history[away][-5:]
    home_form_list.append(sum(h5)/len(h5) if h5 else 1.5)
    away_form_list.append(sum(a5)/len(a5) if a5 else 1.5)
    if row["result"] == "H": hp, ap = 3, 0
    elif row["result"] == "A": hp, ap = 0, 3
    else: hp, ap = 1, 1
    history[home].append(hp)
    history[away].append(ap)

df_sorted["home_form"] = home_form_list
df_sorted["away_form"] = away_form_list
df_sorted["form_diff"] = df_sorted["home_form"] - df_sorted["away_form"]

# -- 9. Train model (SVM + TimeSeriesSplit)
FEATURES = ["elo_diff", "home_adv", "rank_adv", "points_diff", "k_factor", "form_diff"]

le = LabelEncoder()
X = df_sorted[FEATURES]
y = le.fit_transform(df_sorted["result"])

print(f"Training on {len(X)} matches. Label map: {dict(zip(le.classes_, le.transform(le.classes_)))}")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", CalibratedClassifierCV(SVC(class_weight="balanced", kernel="rbf")))
])

tscv = TimeSeriesSplit(n_splits=5)
print("\nTimeSeriesSplit evaluation:")
for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
    model.fit(X.iloc[train_idx], y[train_idx])
    y_pred = model.predict(X.iloc[test_idx])
    acc = accuracy_score(y[test_idx], y_pred)
    f1  = f1_score(y[test_idx], y_pred, average="macro")
    print(f"  Fold {fold+1}: Accuracy={acc:.3f}, F1-macro={f1:.3f}")

print("\nFitting final model on all data...")
model.fit(X, y)

# -- 10. Save artifacts
os.makedirs("artifacts", exist_ok=True)
joblib.dump({"model": model, "label_encoder": le, "features": FEATURES}, "artifacts/model.pkl")
save_elo(elo_ratings, "artifacts/elo.pkl")

with open("artifacts/form_history.pkl", "wb") as f:
    pickle.dump(dict(history), f)

print("\nSaved: artifacts/model.pkl, artifacts/elo.pkl, artifacts/form_history.pkl")
print(f"Elo ratings computed for {len(elo_ratings)} teams.")
