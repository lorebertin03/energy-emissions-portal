import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

# Mapping of the 9 individual energy sources from the OWID catalog
FUEL_CONFIG = {
    "coal_energy_twh": ("Coal", "#3d3d3d"),
    "oil_energy_twh": ("Oil", "#7f5539"),
    "gas_energy_twh": ("Natural Gas", "#e07a5f"),
    "nuclear_energy_twh": ("Nuclear", "#9b5de5"),
    "hydro_energy_twh": ("Hydropower", "#0077b6"),
    "wind_energy_twh": ("Wind", "#00b4d8"),
    "solar_energy_twh": ("Solar", "#f9c74f"),
    "biofuels_energy_twh": ("Biofuels", "#90be6d"),
    "other_renewables_including_bioenergy_energy_twh": ("Other Renewables & Bioenergy", "#43aa8b"),
}

FUEL_COLS = list(FUEL_CONFIG.keys())
FOSSIL_COLS = ["coal_energy_twh", "oil_energy_twh", "gas_energy_twh"]
RENEWABLE_COLS = [
    "hydro_energy_twh",
    "wind_energy_twh",
    "solar_energy_twh",
    "biofuels_energy_twh",
    "other_renewables_including_bioenergy_energy_twh",
]

# FORECASTING HELPERS
def _hex_to_rgba (hex_color: str, alpha: float) -> str:
    """Convert a #RRGGBB hex string to an rgba() color string."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def compute_linear_forecast(
    years: pd.Series,
    values: pd.Series,
    horizon: int = 10,
    fit_window: int = 10,
    clamp_zero: bool = True,
) -> dict | None:
    """
    Fit an OLS linear trend on the last `fit_window` observations via SciPy
    and project forward `horizon` years with 95% prediction intervals.
    """
    valid = pd.DataFrame({"x": years, "y": values}).dropna().sort_values("x")
    if len(valid) < 5:
        return None

    recent = valid.tail(fit_window)
    x = recent["x"].to_numpy(dtype=float)
    y = recent["y"].to_numpy(dtype=float)
    n = len(x)
    if n < 5 or np.std(x) == 0:
        return None

    reg = stats.linregress(x, y)
    last_year = int(x[-1])
    last_actual_y = float(y[-1])

    future_x = np.arange(last_year + 1, last_year + horizon + 1, dtype=float)
    future_y = reg.intercept + reg.slope * future_x

    # 95% prediction interval using Student's t-distribution
    residuals = y - (reg.intercept + reg.slope * x)
    s_err = np.sqrt(np.sum(residuals ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.975, df=n - 2)
    x_mean = np.mean(x)
    ss_x = np.sum((x - x_mean) ** 2)
    margin = t_crit * s_err * np.sqrt(1.0 + (1.0 / n) + ((future_x - x_mean) ** 2) / ss_x)

    upper = future_y + margin
    lower = future_y - margin

    if clamp_zero: # takes negative values to 0
        future_y = np.maximum(0.0, future_y)
        upper = np.maximum(0.0, upper)
        lower = np.maximum(0.0, lower)

    # Prepend last observed point so the forecast line connects seamlessly
    return {
        "last_year": last_year,
        "x": np.concatenate([[last_year], future_x]),
        "y": np.concatenate([[last_actual_y], future_y]),
        "upper": np.concatenate([[last_actual_y], upper]),
        "lower": np.concatenate([[last_actual_y], lower]),
    }





# SECTION 1: ENERGY MIX
def plot_energy_mix(df: pd.DataFrame,
    country: str,
    perc_mix: bool = False,
    show_forecast: bool = False,
    forecast_years: int = 10,
) -> go.Figure:
    """Generate the Stacked Area Chart for Energy Mix (in TWh or %)."""
    df_plot = df.copy().sort_values("year")
    # NaNs in individual sources represent 0.0 TWh
    # as cases without energy mix data are excluded by the app
    df_plot[FUEL_COLS] = df_plot[FUEL_COLS].fillna(0.0)

    fig = go.Figure()
    group_perc = "percent" if perc_mix else ""
    unit_suffix = "%" if perc_mix else " TWh"
    forecast_anchor_year = None

    for col, (label, color) in FUEL_CONFIG.items():
        # Only add trace if the energy source is greater than 0 in at least one year
        if df_plot[col].sum() > 0:
            fig.add_trace(
                go.Scatter(
                    x=df_plot["year"],
                    y=df_plot[col],
                    name=label,
                    mode="lines",
                    stackgroup="one",
                    groupnorm=group_perc,
                    line={"width": 0.6, "color": color},
                    hovertemplate=f"<b>{label}</b>: %{{y:,.1f}}{unit_suffix}<extra></extra>",
                )
            )

            if show_forecast:
                fc = compute_linear_forecast(
                    df_plot["year"],
                    df_plot[col],
                    horizon=forecast_years,
                    fit_window=10,
                    clamp_zero=True,
                )
                if fc is not None:
                    forecast_anchor_year = fc["last_year"]
                    fig.add_trace(
                        go.Scatter(
                            x=fc["x"],
                            y=fc["y"],
                            name=f"{label} (Forecast)",
                            mode="lines",
                            stackgroup="forecast",
                            groupnorm=group_perc,
                            line={"width": 1.0, "color": color, "dash": "dot"},
                            fillcolor=_hex_to_rgba(color, 0.35),
                            showlegend=False,
                            hovertemplate=(
                                f"<b>{label} (Proj.)</b>: %{{y:,.1f}}{unit_suffix}<extra></extra>"
                            ),
                        )
                    )

    if show_forecast and forecast_anchor_year is not None:
        fig.add_vline(
            x=forecast_anchor_year,
            line_dash="dash",
            line_color="gray",
            annotation_text="Forecast →",
            annotation_position="top right",
        )

    y_title = "Energy sources breakdown (%)" if perc_mix else "Energy Consumption by source (TWh)"
    fig.update_layout(
        title=f"Energy Consumption by Source — {country}",
        xaxis_title="Year",
        yaxis_title=y_title,
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 80, "b": 40},
        height=480,
    )
    if perc_mix:
        fig.update_yaxes(range=[0, 100])

    return fig


def build_mix_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the summary table for the Energy Mix tab."""
    df_tab = df.copy()
    df_tab[FUEL_COLS] = df_tab[FUEL_COLS].fillna(0.0)

    fossil_twh = df_tab[FOSSIL_COLS].sum(axis=1)
    renewables_twh = df_tab[RENEWABLE_COLS].sum(axis=1)
    low_carbon_twh = renewables_twh + df_tab["nuclear_energy_twh"]
    denom = df_tab["total_energy_twh"].replace(0, pd.NA)
    low_carbon_share = (low_carbon_twh / denom) * 100.0

    table = pd.DataFrame({
        "Year": df_tab["year"].astype(int),
        "Total Energy (TWh)": df_tab["total_energy_twh"].round(1),
        "Fossil Fuels (TWh)": fossil_twh.round(1),
        "Renewables (TWh)": renewables_twh.round(1),
        "Nuclear (TWh)": df_tab["nuclear_energy_twh"].round(1),
        "Low-Carbon Share (%)": pd.to_numeric(low_carbon_share, errors="coerce").round(1),
        "Low-Carbon / Capita (kWh)": df_tab["low_carbon_energy_per_capita_kwh"].round(0),
        "Coal (TWh)": df_tab["coal_energy_twh"].round(1),
        "Oil (TWh)": df_tab["oil_energy_twh"].round(1),
        "Natural Gas (TWh)": df_tab["gas_energy_twh"].round(1),
        "Hydro (TWh)": df_tab["hydro_energy_twh"].round(1),
        "Wind (TWh)": df_tab["wind_energy_twh"].round(1),
        "Solar (TWh)": df_tab["solar_energy_twh"].round(1),
        "Biofuels (TWh)": df_tab["biofuels_energy_twh"].round(1),
        "Other Renewables (TWh)": df_tab["other_renewables_including_bioenergy_energy_twh"].round(1),
    })
    return table.sort_values("Year", ascending=False).reset_index(drop=True)


# SECTION 2: ECONOMIC DECOUPLING (GDP vs. CO2 & GHG)
def plot_decoupling(
    df: pd.DataFrame,
    country: str,
    base_year: int,
    include_ghg: bool = True,
    show_forecast: bool = False,
    forecast_years: int = 10,
) -> go.Figure:
    """Generate the Economic Decoupling chart with indexed series (Base Year = 100)."""
    df_plot = df[df["year"] >= base_year].copy().sort_values("year")
    base_row = df_plot.iloc[0]

    # Compute Base-100 indices relative to the first valid observation
    df_plot["gdp_idx"] = (df_plot["gdp_per_capita"] / base_row["gdp_per_capita"]) * 100.0
    df_plot["co2_idx"] = (df_plot["co2_per_capita"] / base_row["co2_per_capita"]) * 100.0

    fig = go.Figure()
    forecast_anchor_year=None

    # Reference horizontal line at Base Year = 100
    fig.add_hline(
        y=100,
        line_dash="dot",
        line_color="gray",
        annotation_text=f"Base Year ({base_year} = 100)",
        annotation_position="bottom right",
    )

    # 1. Real GDP per capita
    fig.add_trace(
        go.Scatter(
            x=df_plot["year"],
            y=df_plot["gdp_idx"],
            name="Real GDP per Capita (PPP)",
            mode="lines",
            line={"color": "#2a9d8f", "width": 3},
            hovertemplate="<b>GDP per Capita</b>: %{y:,.1f} (Index)<extra></extra>",
        )
    )

    # 2. CO2 per capita (including Land-Use Change)
    fig.add_trace(
        go.Scatter(
            x=df_plot["year"],
            y=df_plot["co2_idx"],
            name="CO₂ per Capita (incl. Land-Use Change)",
            mode="lines",
            line={"color": "#e63946", "width": 2.5},
            hovertemplate="<b>CO₂ (incl. LUC)</b>: %{y:,.1f} (Index)<extra></extra>",
        )
    )
    if show_forecast:
        for col_idx, label, color in [
            ("gdp_idx", "GDP (Proj.)", "#2a9d8f"),
            ("co2_idx", "CO₂ (Proj.)", "#e63946"),
        ]:
            fc = compute_linear_forecast(
                df_plot["year"],
                df_plot[col_idx],
                horizon=forecast_years,
                fit_window=10,
                clamp_zero=True,
            )
            if fc is not None:
                forecast_anchor_year = fc["last_year"]
                fig.add_trace(
                    go.Scatter(
                        x=fc["x"],
                        y=fc["y"],
                        name=label,
                        mode="lines",
                        line={"color": color, "width": 2, "dash": "dot"},
                        showlegend=False,
                        hovertemplate=f"<b>{label}</b>: %{{y:,.1f}} (Index)<extra></extra>",
                    )
                )

    # 3. Total Greenhouse Gases per capita (CO2-equivalents), if available
    if include_ghg:
        valid_ghg = df_plot[df_plot["ghg_per_capita"] > 0]
        if not valid_ghg.empty:
            base_ghg = valid_ghg["ghg_per_capita"].iloc[0]
            base_ghg_year = int(valid_ghg["year"].iloc[0])
            df_plot["ghg_idx"] = (df_plot["ghg_per_capita"] / base_ghg) * 100.0

            fig.add_trace(
                go.Scatter(
                    x=df_plot["year"],
                    y=df_plot["ghg_idx"],
                    name=f"Total GHG per Capita (Base {base_ghg_year}=100)",
                    mode="lines",
                    line={"color": "#f4a261", "width": 2.5, "dash": "dash"},
                    hovertemplate="<b>Total GHG (CO₂eq)</b>: %{y:,.1f} (Index)<extra></extra>",
                )
            )
            if show_forecast:
                fc_ghg = compute_linear_forecast(
                    df_plot["year"],
                    df_plot["ghg_idx"],
                    horizon=forecast_years,
                    fit_window=10,
                    clamp_zero=True,
                )
                if fc_ghg is not None:
                    fig.add_trace(
                        go.Scatter(
                            x=fc_ghg["x"],
                            y=fc_ghg["y"],
                            name="Total GHG (Proj.)",
                            mode="lines",
                            line={"color": "#f4a261", "width": 2, "dash": "dot"},
                            showlegend=False,
                            hovertemplate="<b>Total GHG (Proj.)</b>: %{y:,.1f} (Index)<extra></extra>",
                        )
                    )

    if show_forecast and forecast_anchor_year is not None:
        fig.add_vline(
            x=forecast_anchor_year,
            line_dash="dash",
            line_color="gray",
            annotation_text="Forecast →",
            annotation_position="top right",
        )

    fig.update_layout(
        title=f"Economic Decoupling: GDP vs. Emissions - {country} ({base_year} = 100)",
        xaxis_title="Year",
        yaxis_title=f"Index (Year {base_year} = 100)",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 20, "t": 80, "b": 40},
        height=480,
    )
    return fig


def build_decoupling_table(df: pd.DataFrame, base_year: int) -> pd.DataFrame:
    """Build the summary table with absolute and indexed values for Decoupling."""
    df_tab = df[df["year"] >= base_year].copy().sort_values("year")
    base_row = df_tab.iloc[0]

    gdp_idx = (df_tab["gdp_per_capita"] / base_row["gdp_per_capita"]) * 100.0
    co2_idx = (df_tab["co2_per_capita"] / base_row["co2_per_capita"]) * 100.0

    table = pd.DataFrame({
        "Year": df_tab["year"].astype(int),
        "GDP per Capita ($)": df_tab["gdp_per_capita"].round(0),
        f"GDP Index ({base_year}=100)": gdp_idx.round(1),
        "CO₂ per Capita incl. LUC (tonnes)": df_tab["co2_per_capita"].round(2),
        f"CO₂ Index ({base_year}=100)": co2_idx.round(1),
        "Total GHG per Capita (tonnes CO₂eq)": df_tab["ghg_per_capita"].round(2),
    })
    return table.sort_values("Year", ascending=False).reset_index(drop=True)


# SECTION 3: HISTORICAL CO2 & GHG EMISSIONS
def plot_co2_trend(
    df: pd.DataFrame,
    country: str,
    show_ghg: bool = False,
    show_forecast: bool = False,
    forecast_years: int = 10,
) -> go.Figure:
    """Generate dual-axis chart: Total Annual Emissions (Mt) and Per Capita Emissions (t)."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    forecast_anchor_year=None

    # Left Y-axis: Total annual CO2 emissions (including Land-Use Change)
    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["co2"],
            name="Annual CO₂ incl. LUC (Mt)",
            mode="lines",
            fill="tozeroy",
            line={"color": "#457b9d", "width": 2},
            hovertemplate="<b>Annual CO₂ (incl. LUC)</b>: %{y:,.2f} Mt<extra></extra>",
        ),
        secondary_y=False,
    )
    if show_forecast:
        fc_co2 = compute_linear_forecast(
            df["year"], df["co2"], horizon=forecast_years, fit_window=10, clamp_zero=False
        ) # negative values are allowed because of possible land-use change

        if fc_co2 is not None:
            forecast_anchor_year = fc_co2["last_year"]
            fig.add_trace(
                go.Scatter(
                    x=np.concatenate([fc_co2["x"], fc_co2["x"][::-1]]),
                    y=np.concatenate([fc_co2["upper"], fc_co2["lower"][::-1]]),
                    fill="toself",
                    fillcolor=_hex_to_rgba("#457b9d", 0.18),
                    line={"width": 0},
                    name="CO₂ 95% Prediction Interval",
                    hoverinfo="skip",
                    showlegend=False,
                ),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=fc_co2["x"],
                    y=fc_co2["y"],
                    name="Annual CO₂ (Proj.)",
                    mode="lines",
                    line={"color": "#457b9d", "width": 2.2, "dash": "dot"},
                    showlegend=False,
                    hovertemplate="<b>Annual CO₂ (Proj.)</b>: %{y:,.2f} Mt<extra></extra>",
                ),
                secondary_y=False,
            )
    # Optional left Y-axis trace: Total annual GHG emissions (Mt CO2eq)
    if show_ghg and df["total_ghg"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df["year"],
                y=df["total_ghg"],
                name="Total GHG Emissions (Mt CO₂eq)",
                mode="lines",
                line={"color": "#1d3557", "width": 2, "dash": "dot"},
                hovertemplate="<b>Total GHG</b>: %{y:,.2f} Mt CO₂eq<extra></extra>",
            ),
            secondary_y=False,
        )
        if show_forecast:
            fc_ghg = compute_linear_forecast(
                df["year"], df["total_ghg"], horizon=forecast_years, fit_window=10, clamp_zero=False
            )
            if fc_ghg is not None:
                fig.add_trace(
                    go.Scatter(
                        x=fc_ghg["x"],
                        y=fc_ghg["y"],
                        name="Total GHG (Proj.)",
                        mode="lines",
                        line={"color": "#1d3557", "width": 2, "dash": "dashdot"},
                        showlegend=False,
                        hovertemplate="<b>Total GHG (Proj.)</b>: %{y:,.2f} Mt CO₂eq<extra></extra>",
                    ),
                    secondary_y=False,
                )


    # Right Y-axis: Per capita CO2 emissions
    fig.add_trace(
        go.Scatter(
            x=df["year"],
            y=df["co2_per_capita"],
            name="CO₂ per Capita incl. LUC (t/person)",
            mode="lines",
            line={"color": "#e63946", "width": 2.5},
            hovertemplate="<b>CO₂ per Capita</b>: %{y:,.2f} t<extra></extra>",
        ),
        secondary_y=True,
    )

    if show_forecast:
        fc_pc = compute_linear_forecast(
            df["year"], df["co2_per_capita"], horizon=forecast_years, fit_window=10, clamp_zero=False
        )
        if fc_pc is not None:
            fig.add_trace(
                go.Scatter(
                    x=fc_pc["x"],
                    y=fc_pc["y"],
                    name="CO₂ per Capita (Proj.)",
                    mode="lines",
                    line={"color": "#e63946", "width": 2.2, "dash": "dot"},
                    showlegend=False,
                    hovertemplate="<b>CO₂ per Capita (Proj.)</b>: %{y:,.2f} t<extra></extra>",
                ),
                secondary_y=True,
            )

    if show_forecast and forecast_anchor_year is not None:
        fig.add_vline(
            x=forecast_anchor_year,
            line_dash="dash",
            line_color="gray",
            annotation_text="Forecast →",
            annotation_position="top right",
        )

    fig.update_layout(
        title=f"Historical Emissions Trend (CO₂ incl. LUC) — {country}",
        xaxis_title="Year",
        hovermode="x unified",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "left", "x": 0},
        margin={"l": 40, "r": 40, "t": 80, "b": 40},
        height=480,
    )
    fig.update_yaxes(title_text="Total Annual Emissions (Million tonnes)", secondary_y=False)
    fig.update_yaxes(title_text="Per Capita Emissions (Tonnes per person)", secondary_y=True)

    return fig


def build_co2_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build the historical table for the CO2 & GHG Emissions tab."""
    table = pd.DataFrame({
        "Year": df["year"].astype(int),
        "Annual CO₂ incl. LUC (Megatonnes)": df["co2"].round(2),
        "CO₂ per Capita incl. LUC (tonnes)": df["co2_per_capita"].round(2),
        "Total GHG (Megatonnes CO₂eq)": df["total_ghg"].round(2),
        "GHG per Capita (tonnes CO₂eq)": df["ghg_per_capita"].round(2),
        "Cumulative CO₂ incl. LUC (Megatonnes)": df["cumulative_co2"].round(1),
        "Global Annual CO₂ Share (%)": df["share_global_co2"].round(2),
        "Global Cumulative CO₂ Share (%)": df["share_global_cumulative_co2"].round(2),
    })
    return table.sort_values("Year", ascending=False).reset_index(drop=True)
