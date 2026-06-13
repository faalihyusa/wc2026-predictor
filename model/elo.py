import pickle, os

DEFAULT_ELO = 1500

K_FACTORS = {
    "FIFA World Cup": 60,
    "FIFA World Cup qualification": 40,
    "UEFA Euro": 45,
    "UEFA Euro qualification": 35,
    "Copa America": 45,
    "Africa Cup of Nations": 40,
    "AFC Asian Cup": 40,
    "Friendly": 10,
}

def get_k_factor(tournament: str) -> int:
    for key, k in K_FACTORS.items():
        if key.lower() in tournament.lower():
            return k
    return 30

def get_elo(elo_dict: dict, team: str) -> float:
    return elo_dict.get(team, DEFAULT_ELO)

def expected_score(elo_a: float, elo_b: float) -> float:
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))

def update_elo(elo_dict: dict, home: str, away: str,
               home_score: int, away_score: int, tournament: str):
    k = get_k_factor(tournament)
    elo_h = get_elo(elo_dict, home)
    elo_a = get_elo(elo_dict, away)
    exp_h = expected_score(elo_h, elo_a)
    exp_a = 1 - exp_h

    if home_score > away_score:
        actual_h, actual_a = 1, 0
    elif home_score == away_score:
        actual_h, actual_a = 0.5, 0.5
    else:
        actual_h, actual_a = 0, 1

    elo_dict[home] = elo_h + k * (actual_h - exp_h)
    elo_dict[away] = elo_a + k * (actual_a - exp_a)

def save_elo(elo_dict: dict, path: str = "artifacts/elo.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(elo_dict, f)

def load_elo(path: str = "artifacts/elo.pkl") -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)
