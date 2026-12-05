# Football Player Price Prediction

Predicts a footballer's market value (EUR) from their FIFA 21 attributes, comparing
five regression models in a Streamlit app. The research notebooks also scrape
Transfermarkt valuations and model those.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first load trains every model once (about 30 seconds). After that, switching
players is instant, because predictions are cached.

## How it works

- **Data:** `data/footballData.csv`, the FIFA 21 player dataset (18,944 players).
  Players with no value, position, club or contract are dropped. Wage and release
  clause are not used as features.
- **Groups:** goalkeepers (2,053) and outfield players (16,653) are modelled
  separately, each with only its own stats.
- **No leakage:** each player's price comes from a model that never saw that player.
  The app uses 5-fold out-of-fold predictions, with min-max scaling fitted inside
  each fold.
- **Models:** Linear Regression, KNN (k tuned by grid search), Random Forest,
  Decision Tree and Linear SVR. The two linear models fit `log(value)`, capped at the
  training maximum. Values span four orders of magnitude, and this cut Linear
  Regression's median error from 84% to 12%. Trees and KNN fit raw values. KNN uses
  only `overall`, `potential` and `age`; with every feature its distances drown in
  noise.
- **Metrics:** for the selected player's group the app shows MAE, RMSE, R² and median
  absolute % error. Out-of-fold results:

  | Model | Outfield median error | Outfield R² | Goalkeeper median error | Goalkeeper R² |
  |---|---|---|---|---|
  | Random Forest | 1.1% | 0.982 | 3.7% | 0.930 |
  | KNN | 5.5% | 0.981 | 0.0% | 0.979 |
  | Decision Tree | 4.6% | 0.966 | 6.7% | 0.892 |
  | Linear SVR | 11.8% | 0.932 | 14.3% | 0.961 |
  | Linear Regression | 12.5% | 0.928 | 17.6% | 0.937 |

- **Caveat:** FIFA's `value_eur` is close to a fixed EA formula of `overall`,
  `potential`, `age` and position. So these models mostly recover that formula, not
  real transfer prices; the Transfermarkt notebooks model real valuations.
- Players are keyed by `sofifa_id`, because more than 1,000 players share a short name.

## Layout

```
app.py                       Streamlit UI
football_price/
  preprocessing.py           load, clean, encode, split into groups
  models.py                  model definitions and out-of-fold evaluation
data/footballData.csv        FIFA 21 dataset
notebooks/                   research (Colab): FIFA models, Transfermarkt scraping and models
tests/                       pytest suite, run in CI
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
pre-commit install   # black, nbstripout, whitespace and YAML checks
```

The notebooks were written for Google Colab and read from Google Drive. They also need
packages that are not in `requirements.txt`: keras/tensorflow, shap, catboost and wandb.
