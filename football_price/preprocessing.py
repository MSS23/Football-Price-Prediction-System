"""Turn the raw FIFA 21 CSV into model-ready feature tables."""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "footballData.csv"

TARGET = "value_eur"

# Columns read from the CSV. Everything else (URLs, names, tags, per-position
# ratings, release clause, wage, club and league) is unused. Wage is another
# output of EA's formulas; dropping it improved the linear models.
ID_COLUMNS = ["sofifa_id", "short_name", "long_name", "club_name"]
RAW_FEATURES = [
    "age",
    "height_cm",
    "weight_kg",
    "overall",
    "potential",
    "preferred_foot",
    "weak_foot",
    "skill_moves",
    "work_rate",
    "contract_valid_until",
    "player_positions",
    "pace",
    "shooting",
    "passing",
    "dribbling",
    "defending",
    "physic",
    "gk_speed",
    "attacking_crossing",
    "attacking_finishing",
    "attacking_heading_accuracy",
    "attacking_short_passing",
    "attacking_volleys",
    "skill_dribbling",
    "skill_curve",
    "skill_fk_accuracy",
    "skill_long_passing",
    "skill_ball_control",
    "movement_acceleration",
    "movement_sprint_speed",
    "movement_agility",
    "movement_reactions",
    "movement_balance",
    "power_shot_power",
    "power_jumping",
    "power_stamina",
    "power_strength",
    "power_long_shots",
    "mentality_aggression",
    "mentality_interceptions",
    "mentality_positioning",
    "mentality_vision",
    "mentality_penalties",
    "mentality_composure",
    "defending_standing_tackle",
    "defending_sliding_tackle",
    "goalkeeping_diving",
    "goalkeeping_handling",
    "goalkeeping_kicking",
    "goalkeeping_positioning",
    "goalkeeping_reflexes",
]

WORK_RATES = {"Low": 1, "Medium": 2, "High": 3}
POSITIONS = {
    "GK": 1, "LWB": 2, "LB": 3, "CB": 4, "RWB": 5, "RB": 6, "CDM": 7, "CM": 8,
    "LM": 9, "RM": 10, "CAM": 11, "CF": 12, "LW": 13, "RW": 14, "ST": 15,
}  # fmt: skip

# Face-stat summaries only exist for one of the two groups.
OUTFIELD_ONLY = ["pace", "shooting", "passing", "dribbling", "defending", "physic", "skill_moves"]
GOALKEEPER_ONLY = ["gk_speed"]


def load_raw(path=DATA_PATH):
    return pd.read_csv(path, usecols=ID_COLUMNS + RAW_FEATURES + [TARGET])


def clean(raw):
    """Drop unpriced or incomplete rows and encode categorical columns.

    Returns a frame indexed by sofifa_id holding the ID columns, the numeric
    features and the target.
    """
    df = raw.dropna(subset=["player_positions", TARGET, "club_name", "contract_valid_until"])
    df = df[df[TARGET] > 0].set_index("sofifa_id")

    attacking, defensive = df["work_rate"].str.split("/", expand=True).T.values
    position = df["player_positions"].str.split(",").str[0].str.strip()
    return df.drop(columns=["work_rate", "player_positions"]).assign(
        preferred_foot=df["preferred_foot"].map({"Left": 0, "Right": 1}),
        attacking_work_rate=pd.Series(attacking, index=df.index).map(WORK_RATES),
        defensive_work_rate=pd.Series(defensive, index=df.index).map(WORK_RATES),
        position=position.map(POSITIONS),
    )


def split_groups(df):
    """Split into outfield players and goalkeepers, each with only its own stats."""
    is_gk = df["position"] == POSITIONS["GK"]
    outfield = df[~is_gk].drop(columns=GOALKEEPER_ONLY).dropna()
    goalkeepers = df[is_gk].drop(columns=OUTFIELD_ONLY).dropna()
    return {"Outfield": outfield, "Goalkeeper": goalkeepers}


def features_and_target(group):
    X = group.drop(columns=[c for c in ID_COLUMNS if c in group] + [TARGET])
    return X, group[TARGET]


def load_groups(path=DATA_PATH):
    return split_groups(clean(load_raw(path)))


def player_label(row):
    return f"{row['short_name']} ({row['club_name']})"


def percentage_diff(actual, predicted):
    if actual == 0:
        raise ValueError("Actual value is zero, cannot compute percentage difference")
    return (predicted - actual) / actual * 100
