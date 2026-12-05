import numpy as np
import pytest

from football_price.models import MODEL_NAMES, build_model, out_of_fold
from football_price.preprocessing import (
    clean,
    features_and_target,
    load_raw,
    percentage_diff,
    split_groups,
)


@pytest.fixture(scope="module")
def groups():
    return split_groups(clean(load_raw()))


def test_groups_are_numeric_complete_and_disjoint(groups):
    out, gk = groups["Outfield"], groups["Goalkeeper"]
    assert len(out) > 10_000 and len(gk) > 1_000
    assert out.index.is_unique and gk.index.is_unique
    assert not set(out.index) & set(gk.index)
    for g in (out, gk):
        X, y = features_and_target(g)
        assert X.select_dtypes(exclude="number").empty
        assert not X.isna().any().any()
        assert (y > 0).all()
    assert "pace" not in gk and "gk_speed" not in out


def test_shared_short_names_stay_separate(groups):
    # 1,000+ players share a short_name; rows are keyed by sofifa_id instead.
    out = groups["Outfield"]
    assert out["short_name"].duplicated().any()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_out_of_fold_predicts_every_player(groups, name):
    X, y = features_and_target(groups["Goalkeeper"])
    pred, metrics = out_of_fold(build_model(name, rf_trees=20), X, y)
    assert pred.shape == y.shape and np.isfinite(pred).all()
    assert all(np.isfinite(v) for v in metrics.values())


def test_percentage_diff():
    assert percentage_diff(100, 150) == 50
    with pytest.raises(ValueError):
        percentage_diff(0, 1)
