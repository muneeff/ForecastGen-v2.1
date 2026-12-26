#!/usr/bin/env python3
"""Reproduce Phase 3 per-series statistical benchmark forecasts.

Run from the ForecastGen project root, e.g.:
  python scripts/phase3_forecast_baselines_reproduce.py --start 1 --end 342

By default reads data/processed/m3_monthly_short_cohort.json and writes to
results/statistical_baselines_phase3/. ETS selects by minimum AICc among
converged fits only; the script stops rather than selecting a non-converged
fallback if no converged fit exists.
"""
from __future__ import annotations
import argparse, json, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy, statsmodels
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.forecasting.theta import ThetaModel

HORIZON, PERIOD = 18, 12
ETS_GRID = [
    (None, False, None), ("add", False, None), ("add", True, None),
    (None, False, "add"), ("add", False, "add"), ("add", True, "add"),
]

def mase(y_true, forecast, development):
    scale = float(np.mean(np.abs(development[PERIOD:] - development[:-PERIOD])))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid seasonal MASE denominator")
    return float(np.mean(np.abs(y_true - forecast)) / scale)

def smape(y_true, forecast):
    den = np.abs(y_true) + np.abs(forecast)
    values = np.divide(2 * np.abs(y_true - forecast), den,
                       out=np.zeros_like(den, dtype=float), where=den > 0)
    return float(100 * np.mean(values))

def ets_forecast(development):
    candidates = []
    for trend, damped, seasonal in ETS_GRID:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = ETSModel(
                    development, error="add", trend=trend,
                    damped_trend=damped, seasonal=seasonal,
                    seasonal_periods=PERIOD if seasonal else None,
                    initialization_method="estimated",
                ).fit(disp=False, maxiter=100, pgtol=1e-5)
            aicc = float(fit.aicc)
            converged = bool(getattr(fit, "mle_retvals", {}).get("converged", False))
            if np.isfinite(aicc) and converged:
                candidates.append((aicc, trend, damped, seasonal, fit))
        except Exception:
            continue
    if not candidates:
        raise RuntimeError("No converged finite-AICc ETS fit; no fallback was selected")
    aicc, trend, damped, seasonal, fit = min(candidates, key=lambda x: x[0])
    forecast = np.asarray(fit.forecast(HORIZON), dtype=float).reshape(-1)
    if forecast.size != HORIZON or not np.isfinite(forecast).all():
        raise RuntimeError("ETS forecast is invalid")
    metadata = {
        "aicc": aicc, "trend": trend or "None",
        "damped_trend": bool(damped), "seasonal": seasonal or "None",
        "converged_candidates": len(candidates), "selected_converged": True,
        "fallback_nonconverged": False,
    }
    return forecast, metadata

def theta_forecast(development):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ThetaModel(
            development, period=PERIOD, deseasonalize=True,
            use_test=True, method="auto",
        ).fit(use_mle=True, disp=False)
    forecast = np.asarray(fit.forecast(HORIZON), dtype=float).reshape(-1)
    if forecast.size != HORIZON or not np.isfinite(forecast).all():
        raise RuntimeError("Theta forecast is invalid")
    return forecast

def fourier_ols_forecast(development, order=2):
    n = len(development)
    def design(t):
        cols = [np.ones_like(t), (t - (n - 1)) / n]
        for k in range(1, order + 1):
            cols.extend([np.sin(2*np.pi*k*t/PERIOD), np.cos(2*np.pi*k*t/PERIOD)])
        return np.column_stack(cols)
    t_train = np.arange(n, dtype=float)
    t_future = np.arange(n, n + HORIZON, dtype=float)
    beta = np.linalg.lstsq(design(t_train), development, rcond=None)[0]
    forecast = design(t_future) @ beta
    if not np.isfinite(forecast).all():
        raise RuntimeError("Fourier OLS forecast is invalid")
    return forecast

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="data/processed/m3_monthly_short_cohort.json")
    ap.add_argument("--start", type=int, required=True, help="1-based inclusive series position")
    ap.add_argument("--end", type=int, required=True, help="1-based inclusive series position")
    ap.add_argument("--out", default="results/statistical_baselines_phase3")
    args = ap.parse_args()
    cohort = json.loads(Path(args.cohort).read_text(encoding="utf-8"))
    series = cohort["series"]
    if not (1 <= args.start <= args.end <= len(series)):
        raise ValueError(f"Invalid range {args.start}-{args.end}; cohort has {len(series)} series")
    print(f"statsmodels={statsmodels.__version__}; scipy={scipy.__version__}")
    rows, specs, failures = [], [], []
    t0 = time.time()
    for index in range(args.start - 1, args.end):
        item = series[index]
        sid = str(item["series_id"])
        development = np.asarray(item["development"], dtype=float)
        target = np.asarray(item["outer_test"], dtype=float)
        if target.size != HORIZON:
            failures.append({"series_id": sid, "model": "all", "error": "Expected 18 outer observations"})
            continue
        forecasts = {
            "Naive": (np.repeat(development[-1], HORIZON), {}),
            "SeasonalNaive12": (np.asarray([
                development[-PERIOD + (h % PERIOD)] for h in range(HORIZON)
            ], dtype=float), {}),
        }
        try:
            forecast, meta = ets_forecast(development)
            forecasts["ETS_AICc"] = (forecast, meta)
            specs.append({"series_id": sid, **meta})
        except Exception as exc:
            failures.append({"series_id": sid, "model": "ETS_AICc", "error": repr(exc)})
        try:
            forecasts["Theta"] = (theta_forecast(development), {})
        except Exception as exc:
            failures.append({"series_id": sid, "model": "Theta", "error": repr(exc)})
        try:
            forecasts["Fourier_OLS_K2"] = (fourier_ols_forecast(development, 2), {"fourier_order": 2})
        except Exception as exc:
            failures.append({"series_id": sid, "model": "Fourier_OLS_K2", "error": repr(exc)})
        for method, (forecast, _) in forecasts.items():
            rows.append({
                "series_id": sid, "model": method,
                "MASE": mase(target, forecast, development),
                "sMAPE": smape(target, forecast),
                "n_train": len(development), "horizon": len(target),
            })
        if (index + 1 - args.start + 1) % 10 == 0 or index == args.end - 1:
            print(f"{index+1}/{args.end} complete | {time.time()-t0:.1f}s", flush=True)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.start:03d}_{args.end:03d}"
    pd.DataFrame(rows).to_csv(out / f"statistical_baselines_{stem}.csv", index=False)
    pd.DataFrame(specs).to_csv(out / f"ets_selected_specs_{stem}.csv", index=False)
    pd.DataFrame(failures).to_csv(out / f"statistical_baseline_failures_{stem}.csv", index=False)
    print(f"CHUNK COMPLETE | rows={len(rows)} | failures={len(failures)} | elapsed={time.time()-t0:.1f}s")
    if failures:
        raise SystemExit("Some forecasts failed; inspect failures CSV before aggregation")

if __name__ == "__main__":
    main()
