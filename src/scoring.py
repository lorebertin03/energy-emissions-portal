import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "owid_energy.db"

FUEL_COLS = [
    "coal_energy_twh",
    "oil_energy_twh",
    "gas_energy_twh",
    "nuclear_energy_twh",
    "hydro_energy_twh",
    "wind_energy_twh",
    "solar_energy_twh",
    "biofuels_energy_twh",
    "other_renewables_including_bioenergy_energy_twh",
]

LOW_CARBON_COLS = [
    "nuclear_energy_twh",
    "hydro_energy_twh",
    "wind_energy_twh",
    "solar_energy_twh",
    "biofuels_energy_twh",
    "other_renewables_including_bioenergy_energy_twh",
]

EXCLUDED_ENTITIES = (
    "Anguilla",
    "Antarctica",
    "Aruba",
    "Bermuda",
    "Bonaire Sint Eustatius and Saba",
    "British Virgin Islands",
    "Christmas Island",
    "Curacao",
    "Faroe Islands",
    "French Guiana",
    "French Polynesia",
    "Greenland",
    "Guadeloupe",
    "International aviation",
    "International shipping",
    "Kosovo",
    "Kuwaiti Oil Fires",
    "Least developed countries (Jones et al.)",
    "Macao",
    "Martinique",
    "Mayotte",
    "Monaco",
    "Montserrat",
    "New Caledonia",
    "OECD (Jones et al.)",
    "Reunion",
    "Ryukyu Islands",
    "Saint Helena",
    "Saint Pierre and Miquelon",
    "San Marino",
    "Sint Maarten (Dutch part)",
    "Turks and Caicos Islands",
    "Vatican",
    "Wallis and Futuna",
)


def _robust_zscore(series: pd.Series, invert: bool = False, winsorize: bool = True) -> np.ndarray:
    """Compute standardized Z-scores with optional winsorization."""
    arr = series.to_numpy(dtype=float)
    data = (
        np.asarray(stats.mstats.winsorize(arr, limits=[0.05, 0.05]), dtype=float)
        if winsorize
        else arr
    )
    if np.nanstd(data) == 0:
        return np.zeros_like(data)
    z = stats.zscore(data, nan_policy="omit")
    return -z if invert else z


def _composite_to_0_100(raw_z: np.ndarray) -> np.ndarray:
    """Re-standardize composite Z-scores and map to a 0-100 scale via Normal CDF."""
    if np.nanstd(raw_z) == 0:
        return np.full_like(raw_z, 50.0)
    standardized = stats.zscore(raw_z, nan_policy="omit")
    return stats.norm.cdf(standardized) * 100.0


def load_all_countries_data(min_year: int = 1990) -> pd.DataFrame:
    """Load sovereign-state time series from SQLite VIEW 'country_data'."""
    placeholders = ", ".join(["?"] * len(EXCLUDED_ENTITIES))
    query = f"""
        SELECT *
        FROM country_data
        WHERE year >= ?
          AND iso_code IS NOT NULL
          AND country NOT IN ({placeholders})
        ORDER BY country ASC, year ASC;
    """
    params = (min_year, *EXCLUDED_ENTITIES)
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    text_cols = {"country", "iso_code"}
    for col in df.columns:
        if col not in text_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def compute_energy_transition_ranking(
    df_all: pd.DataFrame,
    window_years: int = 10,
    min_population: int = 1_000_000,
    w_share: float = 0.40,
    w_per_capita: float = 0.25,
    w_momentum: float = 0.35,
    winsorize: bool = True,
) -> pd.DataFrame:
    """Compute the Energy Transition Score (0-100) using linear regression and Z-scores."""
    df = df_all.copy()

    # Keep only rows with valid total energy and at least one detailed fuel source
    has_mix = df[FUEL_COLS].fillna(0.0).sum(axis=1) > 0
    df = df[(df["total_energy_twh"] > 0) & has_mix].copy()
    if df.empty:
        return pd.DataFrame()

    df["low_carbon_twh"] = df[LOW_CARBON_COLS].fillna(0.0).sum(axis=1)
    df["low_carbon_share_pct"] = (
        (df["low_carbon_twh"] / df["total_energy_twh"]) * 100.0
    ).clip(0.0, 100.0)

    max_global_year = int(df["year"].max())
    records = []

    for country, group in df.groupby("country", sort=False):
        group = group.sort_values("year")
        latest_year = int(group["year"].iloc[-1])
        latest_pop = group["population"].dropna()

        # Skip outdated series or states below population threshold
        if latest_year < max_global_year - 3:
            continue
        if latest_pop.empty or latest_pop.iloc[-1] < min_population:
            continue

        recent = group[group["year"] > latest_year - window_years].dropna(
            subset=["low_carbon_share_pct"]
        )
        if len(recent) < 5:
            continue

        x = recent["year"].to_numpy(dtype=float)
        y = recent["low_carbon_share_pct"].to_numpy(dtype=float)
        reg = stats.linregress(x, y)

        latest_kwh_series = recent["low_carbon_energy_per_capita_kwh"].dropna()
        latest_kwh = float(latest_kwh_series.iloc[-1]) if not latest_kwh_series.empty else 0.0

        records.append({
            "Country": country,
            "Ref. Year": latest_year,
            "Population": float(latest_pop.iloc[-1]),
            "Low-Carbon Share (%)": float(y[-1]),
            "Low-Carbon / Capita (kWh)": latest_kwh,
            "Transition Speed (pp/yr)": float(reg.slope),
            "Trend R²": float(reg.rvalue ** 2),
            "Low-Carbon Sparkline": [round(float(v), 2) for v in y],
        })

    result = pd.DataFrame(records)
    if len(result) < 3:
        return pd.DataFrame()

    # Normalize weights to sum to 1
    total_w = w_share + w_per_capita + w_momentum
    ws, wp, wm = (w_share / total_w, w_per_capita / total_w, w_momentum / total_w)

    z_share = _robust_zscore(result["Low-Carbon Share (%)"], winsorize=winsorize)
    z_kwh = _robust_zscore(result["Low-Carbon / Capita (kWh)"], winsorize=winsorize)
    z_slope = _robust_zscore(result["Transition Speed (pp/yr)"], winsorize=winsorize)

    raw_composite = ws * z_share + wp * z_kwh + wm * z_slope
    result["_raw_score"] = _composite_to_0_100(raw_composite)
    result["Score (0-100)"] = np.round(result["_raw_score"], 1)
    result = (
        result.sort_values("_raw_score", ascending=False)
        .drop(columns=["_raw_score"])
        .reset_index(drop=True)
    )
    result.insert(0, "Rank", np.arange(1, len(result) + 1))
    return result


def compute_decoupling_ranking(
    df_all: pd.DataFrame,
    window_years: int = 10,
    min_population: int = 1_000_000,
    w_level: float = 0.35,
    w_trajectory: float = 0.35,
    w_decoupling: float = 0.30,
    winsorize: bool = True
) -> pd.DataFrame:
    """Compute the Decarbonization & Decoupling Score (0-100) using regression and Spearman rho."""
    df = df_all.dropna(subset=["co2_per_capita", "gdp_per_capita"]).copy()
    df = df[df["gdp_per_capita"] > 0]
    if df.empty:
        return pd.DataFrame()

    max_global_year = int(df["year"].max())
    records = []

    for country, group in df.groupby("country", sort=False):
        group = group.sort_values("year")
        latest_year = int(group["year"].iloc[-1])
        latest_pop = group["population"].dropna()

        if latest_year < max_global_year - 4:
            continue
        if latest_pop.empty or latest_pop.iloc[-1] < min_population:
            continue

        recent = group[group["year"] > latest_year - window_years]
        if len(recent) < 5:
            continue

        years = recent["year"].to_numpy(dtype=float)
        co2_pc = recent["co2_per_capita"].to_numpy(dtype=float)
        gdp_pc = recent["gdp_per_capita"].to_numpy(dtype=float)

        co2_reg = stats.linregress(years, co2_pc)
        gdp_reg = stats.linregress(years, gdp_pc)

        # Spearman rank correlation between GDP/capita and CO2/capita
        if np.std(gdp_pc) == 0 or np.std(co2_pc) == 0:
            rho = 0.0
        else:
            rho = float(stats.spearmanr(gdp_pc, co2_pc).statistic)

        # Reward negative correlation ONLY when GDP is growing (avoiding confusing decoupling with recession)
        gdp_growth_pct = ((gdp_pc[-1] / gdp_pc[0]) - 1.0) * 100.0
        if gdp_reg.slope > 0:
            decoupling_metric = -rho
        else:
            decoupling_metric = min(rho, 0.0) - 0.25

        records.append({
            "Country": country,
            "Ref. Year": latest_year,
            "Population": float(latest_pop.iloc[-1]),
            "CO₂ / Capita (t)": float(co2_pc[-1]),
            "CO₂ Trend (t/yr)": float(co2_reg.slope),
            "GDP Growth (%)": float(gdp_growth_pct),
            "Spearman ρ (GDP-CO₂)": float(rho),
            "_decoupling_metric": float(decoupling_metric),
            "CO₂ Sparkline": [round(float(v), 2) for v in co2_pc],
            "GDP Sparkline": [round(float(v), 0) for v in gdp_pc],
        })

    result = pd.DataFrame(records)
    if len(result) < 3:
        return pd.DataFrame()

    total_w = w_level + w_trajectory + w_decoupling
    wl, wt, wd = (w_level / total_w, w_trajectory / total_w, w_decoupling / total_w)

    z_level = _robust_zscore(result["CO₂ / Capita (t)"], invert=True, winsorize=winsorize)
    z_traj = _robust_zscore(result["CO₂ Trend (t/yr)"], invert=True, winsorize=winsorize)
    z_dec = _robust_zscore(result["_decoupling_metric"], invert=False, winsorize=winsorize)

    raw_composite = wl * z_level + wt * z_traj + wd * z_dec
    result["_raw_score"] = _composite_to_0_100(raw_composite)
    result["Score (0-100)"] = np.round(result["_raw_score"], 1)
    result = (
        result.sort_values("_raw_score", ascending=False)
        .drop(columns=["_decoupling_metric", "_raw_score"])
        .reset_index(drop=True)
    )
    result.insert(0, "Rank", np.arange(1, len(result) + 1))
    return result
