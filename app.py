import pandas as pd
import streamlit as st

from football_price.models import MODEL_NAMES, best_knn_k, build_model, out_of_fold
from football_price.preprocessing import (
    features_and_target,
    load_groups,
    percentage_diff,
    player_label,
)

st.set_page_config(page_title="Football Player Price Prediction", page_icon="⚽", layout="wide")
st.title("Football Player Price Prediction — FIFA 21")
st.caption(
    "Each price comes from a model that never saw the selected player "
    "(5-fold out-of-fold predictions). The linear models train on log(value)."
)


@st.cache_data(show_spinner="Loading and cleaning data…")
def groups():
    return load_groups()


@st.cache_data(show_spinner="Tuning KNN…")
def knn_k(group_name):
    return best_knn_k(*features_and_target(groups()[group_name]))


@st.cache_data(show_spinner="Training model…")
def evaluate(group_name, model_name, **params):
    X, y = features_and_target(groups()[group_name])
    pred, metrics = out_of_fold(build_model(model_name, **params), X, y)
    return pd.Series(pred, index=y.index), metrics


data = groups()
players = pd.concat(data.values())
player_group = {pid: name for name, g in data.items() for pid in g.index}

with st.sidebar:
    st.header("Model settings")
    rf_trees = st.slider("Random Forest: trees", 10, 300, 100, step=10)
    rf_max_features = st.selectbox(
        "Random Forest: features per split",
        (1.0, "sqrt", "log2"),
        format_func=lambda v: "all" if v == 1.0 else v,
    )
    dt_depth = st.slider("Decision Tree: max depth", 1, 50, 10)

ranked = players.sort_values("overall", ascending=False)
player_id = st.selectbox(
    "Player",
    ranked.index,
    format_func=lambda pid: player_label(players.loc[pid]),
    help="Type to search. Sorted by overall rating.",
)
player = players.loc[player_id]
group_name = player_group[player_id]
actual = player["value_eur"]

c1, c2, c3 = st.columns(3)
c1.metric("Actual value", f"€{actual:,.0f}")
c2.metric("Overall / potential", f"{player['overall']:.0f} / {player['potential']:.0f}")
c3.metric("Model group", f"{group_name} ({len(data[group_name]):,} players)")

k = knn_k(group_name)
params = {
    "Linear Regression": {},
    "KNN": {"knn_k": k},
    "Random Forest": {"rf_trees": rf_trees, "rf_max_features": rf_max_features},
    "Decision Tree": {"dt_depth": dt_depth},
    "Linear SVR": {},
}

rows = []
for name in MODEL_NAMES:
    preds, metrics = evaluate(group_name, name, **params[name])
    predicted = preds[player_id]
    rows.append(
        {
            "Model": name,
            "Predicted (€)": predicted,
            "Diff vs actual (%)": percentage_diff(actual, predicted),
            **{f"Group {m}": v for m, v in metrics.items()},
        }
    )

results = pd.DataFrame(rows).set_index("Model")
st.subheader(f"Predicted price for {player['long_name']}")
st.dataframe(
    results,
    column_config={
        "Predicted (€)": st.column_config.NumberColumn(format="euro"),
        "Diff vs actual (%)": st.column_config.NumberColumn(format="%+.1f%%"),
        "Group MAE (€)": st.column_config.NumberColumn(format="euro"),
        "Group RMSE (€)": st.column_config.NumberColumn(format="euro"),
        "Group R²": st.column_config.NumberColumn(format="%.3f"),
        "Group Median abs % error": st.column_config.NumberColumn(format="%.1f%%"),
    },
)
st.bar_chart(results["Predicted (€)"])
st.caption(f"KNN uses k = {k}, tuned by 5-fold grid search over 1–30 on the {group_name.lower()} group.")
