import numpy as np
import pandas as pd
import joblib
import pickle
from model.elo import get_elo, get_k_factor

def load_model(path="artifacts/model.pkl"):
    return joblib.load(path)

def load_form_history(path="artifacts/form_history.pkl"):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except FileNotFoundError:
        return {}

def get_form(history: dict, team: str) -> float:
    last5 = history.get(team, [])[-5:]
    return sum(last5) / len(last5) if last5 else 1.5

def get_rank_info(team: str, rank_lookup: dict) -> tuple:
    return rank_lookup.get(team, (100, 1200))

def predict_match(
    home: str,
    away: str,
    elo_ratings: dict,
    form_history: dict,
    rank_lookup: dict,
    model_bundle: dict,
    neutral: bool = True,
) -> dict:
    model    = model_bundle["model"]
    le       = model_bundle["label_encoder"]
    features = model_bundle["features"]

    elo_h = get_elo(elo_ratings, home)
    elo_a = get_elo(elo_ratings, away)
    elo_diff = elo_h - elo_a

    home_rank, home_pts = get_rank_info(home, rank_lookup)
    away_rank, away_pts = get_rank_info(away, rank_lookup)

    rank_diff   = away_rank - home_rank
    points_diff = home_pts - away_pts
    rank_adv    = int(home_rank < away_rank)
    home_adv    = int(not neutral)
    k_factor    = get_k_factor("FIFA World Cup")
    form_diff   = get_form(form_history, home) - get_form(form_history, away)

    row = {
        "elo_diff": elo_diff,
        "home_adv": home_adv,
        "rank_adv": rank_adv,
        "points_diff": points_diff,
        "k_factor": k_factor,
        "form_diff": form_diff,
    }
    X = pd.DataFrame([row])[features]
    proba = model.predict_proba(X)[0]

    classes  = list(le.classes_)
    prob_map = dict(zip(classes, proba))

    h_prob = prob_map.get("H", 0)
    d_prob = prob_map.get("D", 0)
    a_prob = prob_map.get("A", 0)

    if h_prob >= d_prob and h_prob >= a_prob:
        predicted = f"{home} win"
    elif a_prob >= h_prob and a_prob >= d_prob:
        predicted = f"{away} win"
    else:
        predicted = "Draw"

    return {
        "home_win": round(h_prob * 100, 1),
        "draw":     round(d_prob * 100, 1),
        "away_win": round(a_prob * 100, 1),
        "predicted": predicted,
        "home_elo": round(elo_h),
        "away_elo": round(elo_a),
    }
