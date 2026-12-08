import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import linregress, t as student_t


FEATURES = [
    "Depth_avg",
    "Res_time",
    "Cropland_Pct",
    "Forest_Pct",
    "GHM_Index",
    "PET_mm_sum",
    "Precip_mm_sum",
    "SRAD_Wm2",
    "lst_mean_annual_c",
    "DOC_pred_mgL",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Global lake steady-state [•OH] reconstruction (2004-2024)."
    )
    parser.add_argument(
        "--env-dir",
        type=Path,
        default=Path("data/annual_lake_predictors"),
        help="Directory containing {year}_merged_by_Hylak_id.csv files.",
    )
    parser.add_argument(
        "--doc-dir",
        type=Path,
        default=Path("data/annual_doc_predictions"),
        help="Directory containing DOC_{year}_Global_Lakes.csv files.",
    )
    parser.add_argument(
        "--model-bundle",
        type=Path,
        default=Path("models/OH_XGBoost_Model_Bundle.pkl"),
        help="Path to the trained XGBoost model bundle (.pkl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write annual predictions and summary tables.",
    )
    parser.add_argument("--start-year", type=int, default=2004)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--chunk-size", type=int, default=200_000)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute annual predictions even if output CSVs already exist.",
    )
    return parser.parse_args()


def load_model_bundle(bundle_path: Path):
    bundle = joblib.load(bundle_path)
    required = {"model", "scaler_X", "scaler_y", "feature_columns"}
    missing = required - set(bundle.keys())
    if missing:
        raise KeyError(f"Model bundle missing required keys: {sorted(missing)}")

    if list(bundle["feature_columns"]) != FEATURES:
        raise ValueError(
            f"Feature mismatch. Expected {FEATURES}, got {bundle['feature_columns']}"
        )

    return (
        bundle["model"],
        bundle["scaler_X"],
        bundle["scaler_y"],
        float(bundle.get("duan_smearing_factor", 1.0)),
    )


def normalize_continent(series: pd.Series) -> pd.Series:
    out = series.astype("string").fillna("Unknown").str.strip()
    return out.replace({"": "Unknown", "nan": "Unknown", "None": "Unknown", "<NA>": "Unknown"})


def first_valid_str(series: pd.Series) -> str:
    valid = series.dropna().astype(str).str.strip()
    valid = valid[~valid.isin(["", "nan", "None", "<NA>"])]
    return valid.iloc[0] if len(valid) else "Unknown"


def load_annual_inputs(env_path: Path, doc_path: Path, year: int) -> pd.DataFrame:
    env_cols = ["Hylak_id", "Pour_lat", "Pour_long", "Continent"] + FEATURES[:9]
    env_df = pd.read_csv(
        env_path,
        usecols=env_cols,
        dtype={"Hylak_id": "string"},
        low_memory=False,
    )
    env_df = env_df.dropna(subset=["Hylak_id"]).copy()
    env_df["Hylak_id"] = env_df["Hylak_id"].astype("string")
    env_df["Continent"] = normalize_continent(env_df["Continent"])

    for col in FEATURES[:9] + ["Pour_lat", "Pour_long"]:
        env_df[col] = pd.to_numeric(env_df[col], errors="coerce")

    # Collapse duplicate lake IDs within a year by averaging numeric predictors
    if env_df.duplicated("Hylak_id").any():
        agg_rules = {col: "mean" for col in FEATURES[:9] + ["Pour_lat", "Pour_long"]}
        agg_rules["Continent"] = first_valid_str
        env_df = env_df.groupby("Hylak_id", as_index=False, sort=False).agg(agg_rules)

    doc_df = pd.read_csv(
        doc_path,
        usecols=["Hylak_id", "DOC_pred_mgL"],
        dtype={"Hylak_id": "string"},
        low_memory=False,
    )
    doc_df = doc_df.dropna(subset=["Hylak_id"]).drop_duplicates("Hylak_id", keep="first")
    doc_df["DOC_pred_mgL"] = pd.to_numeric(doc_df["DOC_pred_mgL"], errors="coerce")
    doc_df.loc[~np.isfinite(doc_df["DOC_pred_mgL"]) | (doc_df["DOC_pred_mgL"] <= 0), "DOC_pred_mgL"] = np.nan

    merged = env_df.merge(doc_df, on="Hylak_id", how="left", validate="one_to_one")
    merged["Year"] = int(year)
    return merged


def predict_oh_chunked(
    df: pd.DataFrame,
    model,
    scaler_x,
    scaler_y,
    smearing_factor: float,
    chunk_size: int,
):
    # Strictly require all 10 predictors to be finite; do not gap-fill missing climate inputs
    x_mat = df[FEATURES].to_numpy(dtype=float)
    valid_idx = np.flatnonzero(np.isfinite(x_mat).all(axis=1))

    pred_log10 = np.full(len(df), np.nan, dtype=float)
    pred_m = np.full(len(df), np.nan, dtype=float)

    for start in range(0, len(valid_idx), chunk_size):
        idx = valid_idx[start : start + chunk_size]
        x_scaled = scaler_x.transform(df.iloc[idx][FEATURES])
        y_scaled = np.asarray(model.predict(x_scaled), dtype=float).reshape(-1, 1)
        y_log = scaler_y.inverse_transform(y_scaled).ravel()

        pred_log10[idx] = y_log
        pred_m[idx] = np.power(10.0, y_log) * smearing_factor

    return pred_log10, pred_m


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p) & (p >= 0.0) & (p <= 1.0)
    if not np.any(valid):
        return q

    pv = p[valid]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order]
    m = float(len(ranked))
    q_ranked = ranked * m / np.arange(1, len(ranked) + 1, dtype=float)
    q_ranked = np.clip(np.minimum.accumulate(q_ranked[::-1])[::-1], 0.0, 1.0)

    q_out = np.empty_like(q_ranked)
    q_out[order] = q_ranked
    q[valid] = q_out
    return q


class LakeTrendAccumulator:
    """One-pass sufficient statistics accumulator for lake-level OLS trends."""

    def __init__(self):
        self.meta = None
        self.index = None
        self.n = None
        self.sum_y = None
        self.sum_y2 = None
        self.sum_t = None
        self.sum_t2 = None
        self.sum_ty = None

    def _init_storage(self, df: pd.DataFrame):
        meta = df[["Hylak_id", "Pour_lat", "Pour_long", "Continent"]].drop_duplicates(
            "Hylak_id", keep="first"
        ).reset_index(drop=True)
        self.meta = meta
        self.index = pd.Index(meta["Hylak_id"], dtype="string")
        size = len(meta)
        self.n = np.zeros(size, dtype=np.int16)
        self.sum_y = np.zeros(size, dtype=np.float64)
        self.sum_y2 = np.zeros(size, dtype=np.float64)
        self.sum_t = np.zeros(size, dtype=np.float64)
        self.sum_t2 = np.zeros(size, dtype=np.float64)
        self.sum_ty = np.zeros(size, dtype=np.float64)

    def _extend_if_needed(self, df: pd.DataFrame, pos: np.ndarray) -> np.ndarray:
        unknown = pos < 0
        if not np.any(unknown):
            return pos

        new_meta = df.loc[
            unknown, ["Hylak_id", "Pour_lat", "Pour_long", "Continent"]
        ].drop_duplicates("Hylak_id", keep="first")
        ext = len(new_meta)
        self.meta = pd.concat([self.meta, new_meta], ignore_index=True)
        self.index = pd.Index(self.meta["Hylak_id"], dtype="string")

        self.n = np.pad(self.n, (0, ext))
        self.sum_y = np.pad(self.sum_y, (0, ext))
        self.sum_y2 = np.pad(self.sum_y2, (0, ext))
        self.sum_t = np.pad(self.sum_t, (0, ext))
        self.sum_t2 = np.pad(self.sum_t2, (0, ext))
        self.sum_ty = np.pad(self.sum_ty, (0, ext))
        return self.index.get_indexer(df["Hylak_id"].astype("string"))

    def update(self, df: pd.DataFrame):
        if self.meta is None:
            self._init_storage(df)

        pos = self.index.get_indexer(df["Hylak_id"].astype("string"))
        pos = self._extend_if_needed(df, pos)

        y = pd.to_numeric(df["pred_OH_M"], errors="coerce").to_numpy(float)
        t = pd.to_numeric(df["Year"], errors="coerce").to_numpy(float)
        valid = (pos >= 0) & np.isfinite(y) & (y > 0) & np.isfinite(t)

        p = pos[valid]
        yy = y[valid]
        tt = t[valid]

        self.n[p] += 1
        self.sum_y[p] += yy
        self.sum_y2[p] += yy * yy
        self.sum_t[p] += tt
        self.sum_t2[p] += tt * tt
        self.sum_ty[p] += tt * yy

    def finalize(self, expected_years: int) -> pd.DataFrame:
        n = self.n.astype(float)
        mean_y = np.divide(self.sum_y, n, out=np.full_like(self.sum_y, np.nan), where=n > 0)
        mean_t = np.divide(self.sum_t, n, out=np.full_like(self.sum_t, np.nan), where=n > 0)

        sxx = self.sum_t2 - np.divide(self.sum_t ** 2, n, out=np.zeros_like(self.sum_t2), where=n > 0)
        syy = self.sum_y2 - np.divide(self.sum_y ** 2, n, out=np.zeros_like(self.sum_y2), where=n > 0)
        sxy = self.sum_ty - np.divide(self.sum_t * self.sum_y, n, out=np.zeros_like(self.sum_ty), where=n > 0)

        slope = np.divide(sxy, sxx, out=np.full_like(mean_y, np.nan), where=(n >= 3) & (sxx > 0))
        r2 = np.clip(
            np.divide(sxy ** 2, sxx * syy, out=np.full_like(slope, np.nan), where=(n >= 3) & (sxx > 0) & (syy > 0)),
            0.0,
            1.0,
        )
        sd_y = np.sqrt(np.divide(syy, n - 1.0, out=np.full_like(syy, np.nan), where=n >= 2))

        sse = np.maximum(syy - slope * sxy, 0.0)
        df = n - 2.0
        mse = np.divide(sse, df, out=np.full_like(sse, np.nan), where=df > 0)
        slope_se = np.sqrt(np.divide(mse, sxx, out=np.full_like(mse, np.nan), where=(df > 0) & (sxx > 0)))
        t_stat = np.divide(slope, slope_se, out=np.full_like(slope, np.nan), where=np.isfinite(slope_se) & (slope_se > 0))

        p_val = np.full_like(slope, np.nan)
        ok = np.isfinite(t_stat) & (df > 0)
        p_val[ok] = 2.0 * student_t.sf(np.abs(t_stat[ok]), df=df[ok])

        tcrit = np.full_like(slope, np.nan)
        tcrit[df > 0] = student_t.ppf(0.975, df=df[df > 0])

        rel_decade = np.divide(slope, mean_y, out=np.full_like(slope, np.nan), where=np.isfinite(mean_y) & (mean_y != 0)) * 1000.0
        q_bh = benjamini_hochberg(p_val)

        out = self.meta.copy()
        out["N_Years"] = self.n
        out["Is_Common_Panel"] = self.n == expected_years
        out["Mean_OH_M"] = mean_y
        out["SD_Annual_OH_M"] = sd_y
        out["Slope_OH_M_per_decade"] = slope * 10.0
        out["Slope_SE_OH_M_per_decade"] = slope_se * 10.0
        out["Slope_CI95_Low_M_per_decade"] = (slope - tcrit * slope_se) * 10.0
        out["Slope_CI95_High_M_per_decade"] = (slope + tcrit * slope_se) * 10.0
        out["Relative_Trend_pct_per_decade"] = rel_decade
        out["Trend_R2"] = r2
        out["Trend_p_value"] = p_val
        out["Trend_q_BH"] = q_bh
        return out


def summarize_values(values: np.ndarray) -> dict:
    arr = values[np.isfinite(values) & (values > 0)]
    n = int(arr.size)
    if n == 0:
        return {"N": 0, "Mean_OH_M": np.nan, "SD_OH_M": np.nan, "Median_OH_M": np.nan, "Q25_OH_M": np.nan, "Q75_OH_M": np.nan}
    q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
    return {
        "N": n,
        "Mean_OH_M": float(np.mean(arr)),
        "SD_OH_M": float(np.std(arr, ddof=1)) if n > 1 else np.nan,
        "Median_OH_M": float(q50),
        "Q25_OH_M": float(q25),
        "Q75_OH_M": float(q75),
    }


def compute_ols_trend(years: np.ndarray, values: np.ndarray, region: str) -> dict:
    valid = np.isfinite(years) & np.isfinite(values)
    x, y = years[valid].astype(float), values[valid].astype(float)
    reg = linregress(x, y)
    tcrit = float(student_t.ppf(0.975, df=len(x) - 2))
    mean_val = float(np.mean(y))
    return {
        "Region": region,
        "N_Years": int(len(x)),
        "Period_Mean_OH_M": mean_val,
        "Slope_OH_M_per_decade": float(reg.slope * 10.0),
        "Slope_SE_OH_M_per_decade": float(reg.stderr * 10.0),
        "Slope_CI95_Low_M_per_decade": float((reg.slope - tcrit * reg.stderr) * 10.0),
        "Slope_CI95_High_M_per_decade": float((reg.slope + tcrit * reg.stderr) * 10.0),
        "Relative_Trend_pct_per_decade": float(reg.slope / mean_val * 1000.0) if mean_val != 0 else np.nan,
        "Trend_R2": float(reg.rvalue ** 2),
        "p_value": float(reg.pvalue),
    }


def main():
    args = parse_args()
    years = list(range(args.start_year, args.end_year + 1))
    yearly_dir = args.output_dir / "yearly_predictions"
    stats_dir = args.output_dir / "summary_statistics"
    yearly_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)

    model, scaler_x, scaler_y, smearing_factor = load_model_bundle(args.model_bundle)
    accumulator = LakeTrendAccumulator()
    available_global_rows = []

    # Pass 1: Annual prediction and sufficient-statistic accumulation
    for year in years:
        out_csv = yearly_dir / f"{year}_OH_predictions.csv"
        if out_csv.exists() and not args.overwrite:
            annual_df = pd.read_csv(out_csv, dtype={"Hylak_id": "string"}, low_memory=False)
            annual_df["Continent"] = normalize_continent(annual_df["Continent"])
            print(f"[{year}] Loaded cached predictions ({len(annual_df):,} lakes)")
        else:
            env_csv = args.env_dir / f"{year}_merged_by_Hylak_id.csv"
            doc_csv = args.doc_dir / f"DOC_{year}_Global_Lakes.csv"
            merged = load_annual_inputs(env_csv, doc_csv, year)
            pred_log10, pred_m = predict_oh_chunked(
                merged, model, scaler_x, scaler_y, smearing_factor, args.chunk_size
            )
            annual_df = merged[
                ["Hylak_id", "Year", "Pour_lat", "Pour_long", "Continent", "DOC_pred_mgL"]
            ].copy()
            annual_df["pred_log10_OH"] = pred_log10
            annual_df["pred_OH_M"] = pred_m
            annual_df.to_csv(out_csv, index=False, float_format="%.10e")
            valid_n = int(np.isfinite(pred_m).sum())
            print(f"[{year}] Predicted {valid_n:,} / {len(annual_df):,} lakes")

        accumulator.update(annual_df)
        vals = pd.to_numeric(annual_df["pred_OH_M"], errors="coerce").to_numpy(float)
        available_global_rows.append({"Year": year, **summarize_values(vals)})

    lake_summary = accumulator.finalize(expected_years=len(years)).sort_values("Hylak_id")
    lake_summary.to_csv(stats_dir / "lake_oh_summary_2004_2024.csv", index=False, float_format="%.10e")
    pd.DataFrame(available_global_rows).to_csv(
        stats_dir / "global_yearly_oh_available_case.csv", index=False, float_format="%.10e"
    )

    # Pass 2: Balanced common-panel time series (lakes valid in all years)
    common_ids = pd.Index(lake_summary.loc[lake_summary["Is_Common_Panel"], "Hylak_id"].astype("string"))
    if len(common_ids) == 0:
        raise RuntimeError("No lakes have complete predictions across all years.")
    print(f"Balanced common panel: {len(common_ids):,} lakes ({len(years)}/{len(years)} years)")

    common_global_rows = []
    common_continent_rows = []
    for year in years:
        out_csv = yearly_dir / f"{year}_OH_predictions.csv"
        df = pd.read_csv(
            out_csv,
            usecols=["Hylak_id", "Continent", "pred_OH_M"],
            dtype={"Hylak_id": "string"},
            low_memory=False,
        )
        df["Continent"] = normalize_continent(df["Continent"])
        df["pred_OH_M"] = pd.to_numeric(df["pred_OH_M"], errors="coerce")
        sub = df.loc[df["Hylak_id"].isin(common_ids) & np.isfinite(df["pred_OH_M"]) & (df["pred_OH_M"] > 0)]

        common_global_rows.append({"Year": year, **summarize_values(sub["pred_OH_M"].to_numpy(float))})
        for continent, grp in sub.groupby("Continent", dropna=False):
            common_continent_rows.append(
                {"Continent": str(continent), "Year": year, **summarize_values(grp["pred_OH_M"].to_numpy(float))}
            )

    common_global_df = pd.DataFrame(common_global_rows).sort_values("Year")
    common_continent_df = pd.DataFrame(common_continent_rows).sort_values(["Continent", "Year"])
    common_global_df.to_csv(stats_dir / "global_yearly_oh_common_panel.csv", index=False, float_format="%.10e")
    common_continent_df.to_csv(stats_dir / "continent_yearly_oh_common_panel.csv", index=False, float_format="%.10e")

    # Long-term OLS trends on the balanced panel
    trend_rows = [
        compute_ols_trend(
            common_global_df["Year"].to_numpy(),
            common_global_df["Mean_OH_M"].to_numpy(),
            "Global",
        )
    ]
    for continent, grp in common_continent_df.groupby("Continent", dropna=False):
        if str(continent).lower() != "unknown" and len(grp) >= 3:
            trend_rows.append(
                compute_ols_trend(
                    grp["Year"].to_numpy(),
                    grp["Mean_OH_M"].to_numpy(),
                    str(continent),
                )
            )

    trends_df = pd.DataFrame(trend_rows)
    trends_df.to_csv(stats_dir / "global_and_continent_trends_common_panel.csv", index=False, float_format="%.10e")

    run_meta = {
        "years": [args.start_year, args.end_year],
        "features": FEATURES,
        "common_panel_lake_count": int(len(common_ids)),
        "total_lake_count": int(len(lake_summary)),
    }
    (stats_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()