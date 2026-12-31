"""Weekly field-work demand: rolling-origin backtest and conformal intervals."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

HORIZON = 12
FOLDS = 6
LAGS = [1, 2, 3, 4]


def _calendar(weeks: pd.DatetimeIndex, t0) -> np.ndarray:
    t = ((weeks - t0).days / 7).to_numpy()
    year = 2 * np.pi * weeks.dayofyear.to_numpy() / 365.25
    return np.column_stack([t] + [f(k * year) for k in (1, 2) for f in (np.sin, np.cos)])


def seasonal_naive(y: pd.Series, horizon: int) -> np.ndarray:
    drift = y.iloc[-13:].mean() / y.iloc[-65:-52].mean()
    return y.iloc[-52:-52 + horizon].to_numpy() * drift


def moving_average(y, horizon):
    return np.full(horizon, y.iloc[-8:].mean())


def harmonic_ridge(y, horizon):
    future = pd.date_range(y.index[-1], periods=horizon + 1, freq="7D")[1:]
    model = Ridge(alpha=1.0).fit(_calendar(y.index, y.index[0]), np.log(y))
    return np.exp(model.predict(_calendar(future, y.index[0])))


def boosted_lags(y, horizon):
    """Recursive gradient boosting on calendar features and recent lags (log scale)."""
    logs = np.log(y.to_numpy())
    cal = _calendar(y.index, y.index[0])
    start = max(LAGS)
    x = np.column_stack([cal[start:]] + [logs[start - lag:-lag] for lag in LAGS])
    target = logs[start:] - logs[start - 1:-1]
    model = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=200,
                                          min_samples_leaf=10, random_state=0).fit(x, target)
    future = pd.date_range(y.index[-1], periods=horizon + 1, freq="7D")[1:]
    history = list(logs)
    for row in _calendar(future, y.index[0]):
        row = np.r_[row, [history[-lag] for lag in LAGS]]
        history.append(history[-1] + model.predict(row[None, :])[0])
    return np.exp(history[-horizon:])


MODELS = {"seasonal naive": seasonal_naive, "moving average": moving_average,
          "Fourier": harmonic_ridge, "boosting": boosted_lags}


def backtest(y: pd.Series) -> dict:
    scale = np.abs(np.diff(y.to_numpy())).mean()
    errors = {name: [] for name in MODELS}
    for fold in range(FOLDS):
        cut = len(y) - HORIZON - (FOLDS - 1 - fold) * 8
        train, actual = y.iloc[:cut], y.iloc[cut:cut + HORIZON].to_numpy()
        for name, fn in MODELS.items():
            errors[name].append((actual - fn(train, HORIZON)) / actual)
    stats = {}
    for name, fold_errors in errors.items():
        rel = np.array(fold_errors)
        absolute = np.abs(rel) * np.array([y.iloc[len(y) - HORIZON - (FOLDS - 1 - f) * 8:][:HORIZON]
                                           for f in range(FOLDS)])
        stats[name] = {"mape": float(np.abs(rel).mean()), "mase": float(absolute.mean() / scale)}
    return {"stats": stats, "errors": {n: np.array(e) for n, e in errors.items()}}


def forecast_region(y: pd.Series, horizon: int = HORIZON, level: float = 0.8) -> dict:
    """Champion by backtest MASE; interval from backtest relative residuals."""
    result = backtest(y)
    champion = min(result["stats"], key=lambda n: result["stats"][n]["mase"])
    errors = np.abs(result["errors"][champion])
    past, last = errors[:-1], errors[-1]
    coverage = float((last <= np.quantile(past, level)).mean())  # checked on the held-out last fold
    width = np.quantile(errors, level)
    point = MODELS[champion](y, horizon)
    weeks = pd.date_range(y.index[-1], periods=horizon + 1, freq="7D")[1:]
    frame = pd.DataFrame({"week": weeks, "forecast": point, "low": point * (1 - width),
                          "high": point * (1 + width)})
    return {"champion": champion, "stats": result["stats"], "coverage": coverage, "level": level,
            "forecast": frame}


def forecast_all(warehouse) -> dict:
    demand = warehouse.query("SELECT region, week, actual_hours, planned_hours, technicians FROM demand ORDER BY week")
    out = {}
    for region, group in demand.groupby("region"):
        series = group.set_index("week").actual_hours
        out[region] = forecast_region(series)
        out[region]["technicians"] = int(group.technicians.iloc[-13:].mean())
    return out
