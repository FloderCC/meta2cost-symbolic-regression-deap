"""
Black-box regression benchmark with an exhaustive grid search.

This script is intended as a direct companion to:
    exp_stage_beam_grid_search_top10s1.py

It keeps the same dataset preparation and train/test split logic used by the
symbolic-regression script, but replaces the GP/SR run with standard black-box
regressors optimized with an exhaustive manual grid search.

No cross-validation is used. Each hyperparameter setting is fitted on the same
training set used by the SR script. The best setting is selected by the lowest
training Huber loss on the normalized target scale, which matches the SR
selection criterion more closely than CV-based model selection.

The regressors are trained on the normalized target scale, following the SR
script. Final reported metrics are computed after inverse-transforming
predictions back to the original Training Time scale:
    * R^2
    * adjusted R^2
    * sMAPE
    * MAE

For easier comparison with the SR script, it also reports train Huber loss on
the normalized target scale.
"""

import json
import logging
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


# ============================================================
# CONFIGURATION
# ============================================================

# target_var = "Training Time"
target_var = "Training FLOPs"

DATA_PATH = Path("./results/meta_dataset_with_costs.csv")

random_seed = 42

RUN_NAME = "exp_stage_bb_models_scaled"

if target_var == "Training Time":
    RUN_NAME = RUN_NAME + "_tt"
else:
    RUN_NAME = RUN_NAME + "_tf"

RESULTS_DIR = Path("results") / RUN_NAME
LOG_DIR = Path("logs") / RUN_NAME

SUMMARY_PATH = RESULTS_DIR / "summary.csv"

SELECTION_METRIC = "train_huber_loss_scaled"

SAVE_GRID_RESULTS = True
SAVE_TEST_PREDICTIONS = True

# The SR script computes train adjusted R^2 with k = number of features, but
# test adjusted R^2 with k = df_test.shape[1] - 1. Because df_test contains the
# feature columns plus "Training Time" and "Training Time Original", this means
# the SR test k is effectively number_of_features + 1. Keep this True for exact
# compatibility with the current SR script output.
MATCH_SR_TEST_ADJUSTED_R2_K = True


# ============================================================
# LOGGING
# ============================================================

LOGGER = logging.getLogger(RUN_NAME)
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


class GreenStreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            msg = self.format(record)
            self.stream.write(f"\033[92m{msg}\033[0m\n")
            self.flush()
        except Exception:
            self.handleError(record)


def configure_logging():
    LOGGER.handlers.clear()
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")

    file_handler = logging.FileHandler(LOG_DIR / f"{RUN_NAME}.txt", mode="w")
    file_handler.setFormatter(formatter)

    console_handler = GreenStreamHandler()
    console_handler.setFormatter(formatter)

    LOGGER.addHandler(file_handler)
    LOGGER.addHandler(console_handler)


# ============================================================
# HELPERS COPIED/ADAPTED FROM THE SR SCRIPT
# ============================================================

def train_test_split_regression(X, y, *extra_arrays, test_size=0.2, b="auto", random_state=42):
    if b == "auto":
        b = min(100, max(2, len(y) // 5))

    while b >= 2:
        bins = np.histogram_bin_edges(y, bins=b)[:-1]
        groups = np.digitize(y, bins)

        counts = np.bincount(groups)
        non_empty_counts = counts[counts > 0]

        if non_empty_counts.min() >= 2:
            print(f"The number of bins used for stratification: {len(bins)}")
            LOGGER.info(f"The number of bins used for stratification: {len(bins)}")
            return train_test_split(
                X,
                y,
                *extra_arrays,
                test_size=test_size,
                stratify=groups,
                random_state=random_state,
            )

        b -= 1

    print("Could not create valid stratification groups. Using random split.")
    LOGGER.warning("Could not create valid stratification groups. Using random split.")
    return train_test_split(
        X,
        y,
        *extra_arrays,
        test_size=test_size,
        random_state=random_state,
    )


def smape_score(true, pred):
    return np.mean(np.abs(pred - true) / ((np.abs(true) + np.abs(pred)) / 2))


def huber_np(delta, r):
    abs_r = np.abs(r)
    quad = np.minimum(abs_r, delta)
    lin = abs_r - quad
    return 0.5 * quad**2 + delta * lin


def adjusted_r2_score(y_true, y_pred, n_features):
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    k = n_features

    if n <= k + 1:
        return np.nan

    return 1 - (1 - r2) * ((n - 1) / (n - k - 1))


def inverse_target_transform(y_scaled_pred, target_scaler):
    """
    Convert predictions from normalized [0, 1] target space back to original
    Training Time units.
    """
    y_scaled_pred = np.asarray(y_scaled_pred, dtype=float).reshape(-1, 1)
    y_original_pred = target_scaler.inverse_transform(y_scaled_pred).ravel()

    return clip_training_time_predictions(y_original_pred)


def clip_training_time_predictions(y_pred):
    """
    Training Time cannot be negative. The SR script also clips the final inverse
    transformed predictions to zero, so we do the same here for comparability.
    """
    return np.maximum(np.asarray(y_pred, dtype=float), 0.0)


def format_duration(seconds):
    seconds = int(max(0, round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, seconds = divmod(rem, 60)

    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    if minutes > 0:
        return f"{minutes}m {seconds}s"
    return f"{seconds}s"


def json_safe(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    return value


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2)


# ============================================================
# DATA
# ============================================================

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Run this script from the project root "
            "or update DATA_PATH."
        )

    df = pd.read_csv(DATA_PATH)

    # Same filtering and columns used in the SR script.
    df = df[df["MCC"] > 0]
    df = df.drop(columns=["Seed", "Dataset", "Sample Size", "Model", "MCC"])
    if target_var == "Training Time":
        df = df.drop(columns=['Training FLOPs'])
    else:
        df = df.drop(columns=['Training Time'])

    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]

    input_scaler = MinMaxScaler(feature_range=(0, 1))
    X = pd.DataFrame(
        input_scaler.fit_transform(X),
        columns=X.columns,
        index=X.index,
    )

    y_original = y.values.astype(float)

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    y_scaled = target_scaler.fit_transform(y_original.reshape(-1, 1)).ravel()

    X_train, X_test, y_train_scaled, y_test_scaled, y_train_original, y_test_original = (
        train_test_split_regression(
            X.values,
            y_scaled,
            y_original,
            test_size=0.2,
            random_state=random_seed,
        )
    )

    LOGGER.info(f"Loaded dataset: {DATA_PATH}")
    LOGGER.info(f"Rows after filtering MCC > 0: {len(df)}")
    LOGGER.info(f"Number of features: {X.shape[1]}")
    LOGGER.info("Input features normalized with MinMaxScaler before train/test split.")
    LOGGER.info(f"Train rows: {len(X_train)}")
    LOGGER.info(f"Test rows: {len(X_test)}")

    return {
        "feature_names": X.columns.tolist(),
        "target_name": y.name,
        "target_scaler": target_scaler,
        "input_scaler": input_scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train_scaled": y_train_scaled,
        "y_test_scaled": y_test_scaled,
        "y_train_original": y_train_original,
        "y_test_original": y_test_original,
    }


# ============================================================
# MODELS AND PARAMETER GRIDS
# ============================================================

def get_models():
    return {
        "LinearRegression": LinearRegression(),
        "SVR": SVR(),
        "DecisionTreeRegressor": DecisionTreeRegressor(random_state=random_seed),
        "RandomForestRegressor": RandomForestRegressor(random_state=random_seed, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=random_seed),
        "MLPRegressor": MLPRegressor(random_state=random_seed, max_iter=1000),
    }


def get_param_grids():
    return {
        "LinearRegression": {},
        "SVR": [
        # {
        #     "kernel": ["linear"],
        #     "C": [0.1, 1, 10],
        #     "epsilon": [0.01, 0.05, 0.1],
        # },
        {
            "kernel": ["poly"],
            "degree": [2],
            "C": [0.1, 1, 10],
            "epsilon": [0.01, 0.05, 0.1],
            "gamma": ["scale", 0.01, 0.1],
            "coef0": [0.0, 1.0],
        },
        {
            "kernel": ["rbf"],
            "C": [0.1, 1, 10],
            "epsilon": [0.01, 0.05, 0.1],
            "gamma": ["scale", 0.01, 0.1],
        },
    ],
        "DecisionTreeRegressor": {
            "max_depth": [8, 16, 64, 128],
            "min_samples_split": [5, 10],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", "log2"],
        },
        "RandomForestRegressor": {
            "n_estimators": [50, 100],
            "max_depth": [8, 16, 64, 128],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2", 0.5],
            "bootstrap": [True, False],
        },
        "GradientBoostingRegressor": {
            "n_estimators": [100, 300],
            "learning_rate": [0.03, 0.1],
            "max_depth": [3, 5],
            "subsample": [1.0, 0.8],
        },
        # "MLPRegressor": {
        #     "hidden_layer_sizes": [(50,), (100,), (200,)],
        #     "activation": ["relu", "tanh"],
        #     "alpha": [0.0001, 0.001],
        # },
        "MLPRegressor": {
            "hidden_layer_sizes": [
                (50,),
                (100,),
                (200,),
                (100, 50),
                (200, 100),
                (200, 100, 50),
            ],
            "activation": ["relu", "tanh"],
            "solver": ["adam"],
            "alpha": [0.00001, 0.0001, 0.001, 0.01],
            "learning_rate_init": [0.0001, 0.001, 0.01],
            "batch_size": [32, 64, 128],
            "early_stopping": [True],
            "validation_fraction": [0.1],
            "n_iter_no_change": [20],
        }
    }


# ============================================================
# EVALUATION
# ============================================================

def compute_metrics(
    y_true_original,
    y_pred_scaled,
    X_data,
    target_scaler,
    y_true_scaled=None,
    n_features_for_adjusted_r2=None,
):
    y_pred_original = inverse_target_transform(y_pred_scaled, target_scaler)

    if n_features_for_adjusted_r2 is None:
        n_features_for_adjusted_r2 = X_data.shape[1]

    r2 = r2_score(y_true_original, y_pred_original)
    adj_r2 = adjusted_r2_score(y_true_original, y_pred_original, n_features_for_adjusted_r2)
    smape = smape_score(y_true_original, y_pred_original)
    mae = mean_absolute_error(y_true_original, y_pred_original)

    metrics = {
        "r2": r2,
        "adj_r2": adj_r2,
        "smape": smape,
        "mae": mae,
    }

    if y_true_scaled is not None:
        metrics["huber_loss_scaled"] = float(np.mean(huber_np(1.0, y_pred_scaled - y_true_scaled)))

    return metrics


def run_single_model(model_name, model, param_grid, data):
    LOGGER.info("=" * 80)
    LOGGER.info(f"Running model: {model_name}")
    LOGGER.info(f"Parameter grid: {param_grid}")

    start_time = time.perf_counter()
    fit_status = "ok"
    error_message = ""
    grid_rows = []
    best_estimator = None
    best_params = None
    best_selection_value = np.inf

    parameter_settings = list(ParameterGrid(param_grid))
    if not parameter_settings:
        parameter_settings = [{}]

    LOGGER.info(f"Total hyperparameter settings: {len(parameter_settings)}")

    for config_no, params in enumerate(parameter_settings, start=1):
        config_start_time = time.perf_counter()
        estimator = clone(model)
        estimator.set_params(**params)

        try:
            estimator.fit(data["X_train"], data["y_train_scaled"])

            y_train_pred_scaled_cfg = estimator.predict(data["X_train"])
            train_huber_loss_cfg = float(
                np.mean(huber_np(1.0, y_train_pred_scaled_cfg - data["y_train_scaled"]))
            )

            y_train_pred_original_cfg = inverse_target_transform(
                y_train_pred_scaled_cfg,
                data["target_scaler"],
            )
            train_r2_cfg = r2_score(data["y_train_original"], y_train_pred_original_cfg)

            config_status = "ok"
            config_error = ""

            if train_huber_loss_cfg < best_selection_value:
                best_selection_value = train_huber_loss_cfg
                best_estimator = estimator
                best_params = params

        except Exception as exc:
            train_huber_loss_cfg = np.nan
            train_r2_cfg = np.nan
            config_status = "failed"
            config_error = repr(exc)
            LOGGER.warning(
                f"{model_name} config {config_no}/{len(parameter_settings)} failed: "
                f"{config_error}"
            )

        config_elapsed = time.perf_counter() - config_start_time
        grid_rows.append(
            {
                "config_no": config_no,
                "status": config_status,
                "error_message": config_error,
                "params_json": json.dumps(json_safe(params), sort_keys=True),
                "train_huber_loss_scaled": train_huber_loss_cfg,
                "train_r2": train_r2_cfg,
                "elapsed_seconds": config_elapsed,
                "elapsed": format_duration(config_elapsed),
            }
        )

        LOGGER.info(
            f"{model_name} config {config_no}/{len(parameter_settings)} - "
            f"status={config_status}, "
            f"train_huber={train_huber_loss_cfg:.6f}, "
            f"train_r2={train_r2_cfg:.4f}, "
            f"elapsed={format_duration(config_elapsed)}"
        )

    elapsed = time.perf_counter() - start_time

    model_dir = RESULTS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    if SAVE_GRID_RESULTS:
        grid_results_df = pd.DataFrame(grid_rows)
        grid_results_df = grid_results_df.sort_values(
            by=["status", "train_huber_loss_scaled"],
            ascending=[True, True],
            na_position="last",
        )
        grid_results_df.to_csv(model_dir / "grid_results.csv", index=False)

    if best_estimator is None:
        fit_status = "failed"
        error_message = "All hyperparameter settings failed."

        return {
            "model": model_name,
            "fit_status": fit_status,
            "error_message": error_message,
            "elapsed_seconds": elapsed,
            "elapsed": format_duration(elapsed),
            "grid_results_csv": str(model_dir / "grid_results.csv") if SAVE_GRID_RESULTS else "",
        }

    LOGGER.info(
        f"Selected best {model_name} configuration by lowest train Huber loss: "
        f"{best_selection_value:.6f}"
    )

    y_train_pred_scaled = best_estimator.predict(data["X_train"])
    y_test_pred_scaled = best_estimator.predict(data["X_test"])

    train_metrics = compute_metrics(
        data["y_train_original"],
        y_train_pred_scaled,
        data["X_train"],
        data["target_scaler"],
        y_true_scaled=data["y_train_scaled"],
    )
    test_metrics = compute_metrics(
        data["y_test_original"],
        y_test_pred_scaled,
        data["X_test"],
        data["target_scaler"],
        y_true_scaled=data["y_test_scaled"],
        n_features_for_adjusted_r2=(
            data["X_test"].shape[1] + 1
            if MATCH_SR_TEST_ADJUSTED_R2_K
            else data["X_test"].shape[1]
        ),
    )

    save_json(
        model_dir / "best_params.json",
        {
            "model": model_name,
            "best_params": best_params,
            "selection_metric": SELECTION_METRIC,
            "best_train_huber_loss_scaled": best_selection_value,
        },
    )

    if SAVE_TEST_PREDICTIONS:
        y_test_pred_original = inverse_target_transform(
            y_test_pred_scaled,
            data["target_scaler"],
        )
        predictions_df = pd.DataFrame(
            {
                "y_true": data["y_test_original"],
                "y_pred": y_test_pred_original,
                "y_pred_scaled": y_test_pred_scaled,
            }
        )
        predictions_df.to_csv(model_dir / "test_predictions.csv", index=False)

    result = {
        "model": model_name,
        "fit_status": fit_status,
        "error_message": error_message,
        "selection_metric": SELECTION_METRIC,
        "n_grid_configs": len(parameter_settings),
        "elapsed_seconds": elapsed,
        "elapsed": format_duration(elapsed),
        "best_params_json": json.dumps(json_safe(best_params), sort_keys=True),
        "best_train_r2": train_metrics["r2"],
        "best_test_r2": test_metrics["r2"],
        "best_train_huber_loss": train_metrics["huber_loss_scaled"],
        "best_test_huber_loss": test_metrics["huber_loss_scaled"],
        "best_train_adj_r2": train_metrics["adj_r2"],
        "best_test_adj_r2": test_metrics["adj_r2"],
        "best_train_smape": train_metrics["smape"],
        "best_test_smape": test_metrics["smape"],
        "best_train_mae": train_metrics["mae"],
        "best_test_mae": test_metrics["mae"],
        "grid_results_csv": str(model_dir / "grid_results.csv") if SAVE_GRID_RESULTS else "",
        "test_predictions_csv": str(model_dir / "test_predictions.csv") if SAVE_TEST_PREDICTIONS else "",
    }

    LOGGER.info(
        f"Finished {model_name}: "
        f"best_train_huber={train_metrics['huber_loss_scaled']:.6f}, "
        f"test_r2={test_metrics['r2']:.4f}, "
        f"test_smape={test_metrics['smape']:.4f}, "
        f"test_mae={test_metrics['mae']:.4f}, "
        f"elapsed={format_duration(elapsed)}"
    )

    return result


def save_summary(results):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(results)

    if not summary_df.empty and "best_test_r2" in summary_df.columns:
        summary_df = summary_df.sort_values(
            by=["fit_status", "best_train_huber_loss", "best_test_r2"],
            ascending=[True, True, False],
            na_position="last",
        )

    summary_df.to_csv(SUMMARY_PATH, index=False)


def run_all_models():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)

    random.seed(random_seed)
    np.random.seed(random_seed)

    configure_logging()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    save_json(
        RESULTS_DIR / "experiment_metadata.json",
        {
            "data_path": str(DATA_PATH),
            "run_name": RUN_NAME,
            "random_seed": random_seed,
            "uses_cv": False,
            "selection_metric": SELECTION_METRIC,
            "match_sr_test_adjusted_r2_k": MATCH_SR_TEST_ADJUSTED_R2_K,
            "feature_names": data["feature_names"],
            "target_name": data["target_name"],
            "input_feature_scaling": "MinMaxScaler(feature_range=(0, 1)) applied to all input features before train/test split",
        },
    )

    models = get_models()
    param_grids = get_param_grids()

    results = []
    global_start = time.perf_counter()

    for model_name, model in models.items():
        result = run_single_model(
            model_name=model_name,
            model=model,
            param_grid=param_grids[model_name],
            data=data,
        )
        results.append(result)
        save_summary(results)

    total_elapsed = time.perf_counter() - global_start
    LOGGER.info("=" * 80)
    LOGGER.info(f"All models finished in {format_duration(total_elapsed)}")
    LOGGER.info(f"Summary saved to: {SUMMARY_PATH}")


def main():
    run_all_models()


if __name__ == "__main__":
    main()
