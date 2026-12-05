"""Regression models and out-of-fold evaluation.

Every player's prediction comes from a model that never saw that player:
predictions are out-of-fold over K folds, so one fit per fold prices the whole
group at once instead of refitting for each selected player.
"""

import numpy as np
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVR
from sklearn.tree import DecisionTreeRegressor

SEED = 42
FOLDS = 5


# Values span four orders of magnitude. Linear models fit log(value) far better
# (median error 84% -> 12% for linear regression); trees and KNN do slightly
# better on raw values.
LOG_TARGET = {"Linear Regression", "Linear SVR"}

# Value is close to a fixed EA formula of these three; with all ~50 features
# KNN distances drown in noise (MAE EUR 759k -> 168k on outfield players).
KNN_FEATURES = ["overall", "potential", "age"]


class LogTargetRegressor(TransformedTargetRegressor):
    """Fit on log(value), capped at the training maximum.

    exp() of a linear extrapolation explodes for star players (Linear SVR
    priced Messi at EUR 1.28bn uncapped).
    """

    def __init__(self, regressor=None):
        super().__init__(regressor=regressor, func=np.log1p, inverse_func=np.expm1)

    def fit(self, X, y, **fit_params):
        self.y_max_ = np.max(y)
        return super().fit(X, y, **fit_params)

    def predict(self, X, **predict_params):
        return np.clip(super().predict(X, **predict_params), 0, self.y_max_)


def _pipeline(name, estimator):
    # Scaling inside the pipeline is fit per fold, so test rows never leak into it.
    if name == "KNN":
        pipe = make_pipeline(ColumnTransformer([("scale", MinMaxScaler(), KNN_FEATURES)]), estimator)
    else:
        pipe = make_pipeline(MinMaxScaler(), estimator)
    if name not in LOG_TARGET:
        return pipe
    return LogTargetRegressor(pipe)


def build_model(name, rf_trees=100, rf_max_features=1.0, dt_depth=10, knn_k=10):
    estimators = {
        "Linear Regression": lambda: LinearRegression(),
        "KNN": lambda: KNeighborsRegressor(n_neighbors=knn_k, weights="distance"),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=rf_trees, max_features=rf_max_features, random_state=SEED, n_jobs=-1
        ),
        "Decision Tree": lambda: DecisionTreeRegressor(max_depth=dt_depth, random_state=SEED),
        "Linear SVR": lambda: LinearSVR(random_state=SEED, max_iter=10_000),
    }
    return _pipeline(name, estimators[name]())


MODEL_NAMES = ["Linear Regression", "KNN", "Random Forest", "Decision Tree", "Linear SVR"]


def best_knn_k(X, y, k_values=range(1, 31)):
    # shortcut: k is tuned on the whole group, then reused for the out-of-fold
    # predictions, so KNN scores are slightly optimistic; nest the search to fix.
    search = GridSearchCV(
        build_model("KNN"),
        {"kneighborsregressor__n_neighbors": list(k_values)},
        cv=KFold(FOLDS, shuffle=True, random_state=SEED),
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )
    search.fit(X, y)
    return search.best_params_["kneighborsregressor__n_neighbors"]


def out_of_fold(model, X, y):
    """Return (predictions aligned to y, metrics dict) for one model."""
    cv = KFold(FOLDS, shuffle=True, random_state=SEED)
    pred = cross_val_predict(model, X, y, cv=cv)
    metrics = {
        "MAE (€)": mean_absolute_error(y, pred),
        "RMSE (€)": float(np.sqrt(mean_squared_error(y, pred))),
        "R²": r2_score(y, pred),
        "Median abs % error": float(np.median(np.abs(pred - y) / y) * 100),
    }
    return pred, metrics
