import numpy as np
import pandas as pd

from katarak.bias import load_experiment
from katarak.compare import compare_models, select_model
from katarak.metrics import bootstrap_ci


def _frame(n_per=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for src, classes in {"odir": [0, 1], "eyepacs": [0], "lowres": [1]}.items():
        for c in classes:
            for i in range(n_per):
                rows.append({"split": "train" if i % 5 else "valid", "label": c,
                             "class_name": ["normal", "cataract"][c], "source": src,
                             "group": f"{src}:{c}:{i // 2}", "dup_key": f"{src}{c}{i}",
                             "f1": rng.normal(1.5 * c), "f2": rng.normal()})
    df = pd.DataFrame(rows)
    test = df.head(10).assign(split="test", dup_key=lambda d: "t" + d["dup_key"])
    return pd.concat([df, test], ignore_index=True)


def test_compare_models_excludes_test_and_selects():
    df = _frame()
    res = compare_models(df, ["f1", "f2"], models=["logistic_regression", "random_forest"],
                         quick=True, n_boot=50)
    assert res["n"] == (df["split"] != "test").sum()
    assert res["holdout_source"] == "odir"
    for r in res["models"].values():
        assert {"B_nested_cv", "B_ci95", "D_cross_source", "final_params"} <= set(r)
        lo, hi = r["B_ci95"]["accuracy"]
        assert lo <= r["B_nested_cv"]["accuracy"] <= hi
    assert res["best_model"] in res["models"]


def test_select_model_keeps_incumbent_unless_clearly_beaten():
    m = {"random_forest": {"selection_score": 0.975}, "svm": {"selection_score": 0.980}}
    assert select_model(m, tolerance=0.01) == "random_forest"
    m["svm"]["selection_score"] = 0.990
    assert select_model(m, tolerance=0.01) == "svm"


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], 100)
    score = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 200), 0, 1)
    ci = bootstrap_ci(y, score, np.arange(200) // 2, n_boot=200)
    acc = ((score >= 0.5) == y).mean()
    assert ci["accuracy"][0] <= acc <= ci["accuracy"][1]


def test_load_experiment_never_reads_test(tmp_path):
    base = pd.DataFrame({"split": ["train"], "path": ["a.jpg"], "label": [0],
                         "class_name": ["normal"], "f1": [0.1]})
    base.to_csv(tmp_path / "features_train.csv", index=False)
    base.assign(split="test").to_csv(tmp_path / "features_test.csv", index=False)
    df, feats, _, _ = load_experiment(tmp_path)
    assert set(df["split"]) == {"train"} and feats == ["f1"]
