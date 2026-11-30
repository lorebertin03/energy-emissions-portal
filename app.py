import sqlite3
from pathlib import Path

import pandas as pd
import streamlit as st

from src.plots import (
    build_co2_table,
    build_decoupling_table,
    build_mix_table,
    plot_co2_trend,
    plot_decoupling,
    plot_energy_mix,
)

# Page configuration
st.set_page_config(
    page_title="Global Energy Transition & Emissions Portal",
    page_icon="🌍",
    layout="wide",
)

DB_PATH = Path(__file__).resolve().parent / "data" / "processed" / "owid_energy.db"

# Excluding entities with insufficient data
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


# Querying the relational VIEW 'country_data'
@st.cache_data
def get_countries(include_aggregates: bool = False) -> list[str]:
    """Include only countries/regions that have enough data to render at least one chart."""
    placeholders = ", ".join(["?"] * len(EXCLUDED_ENTITIES))
    if include_aggregates:
        query = f"""
            SELECT DISTINCT country
            FROM country_data
            WHERE country NOT LIKE '%(EI)%'
              AND country NOT LIKE '%(Shift)%'
              AND country NOT LIKE '%(Ember)%'
              AND country NOT LIKE '%(GCP)%'
              AND country NOT IN ({placeholders})
            ORDER BY country ASC;
        """
    else:
        query = f"""
            SELECT DISTINCT country
            FROM country_data
            WHERE iso_code IS NOT NULL
              AND country NOT IN ({placeholders})
            ORDER BY country ASC;
        """

    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=EXCLUDED_ENTITIES)
    return df["country"].tolist()

@st.cache_data
def get_year_bounds(country: str) -> tuple[int, int]:
    """Return the minimum and maximum available year for the selected country."""
    query = """
        SELECT MIN(year) AS min_year, MAX(year) AS max_year
        FROM country_data
        WHERE country = ?;
    """
    with sqlite3.connect(DB_PATH) as conn:
        row = pd.read_sql_query(query, conn, params=(country,)).iloc[0]
    return int(row["min_year"]), int(row["max_year"])


@st.cache_data
def load_country_data(country: str, start_year: int, end_year: int) -> pd.DataFrame:
    """Query the SQL VIEW 'country_data' for a specific country and year range."""
    query = """
        SELECT *
        FROM country_data
        WHERE country = ?
          AND year BETWEEN ? AND ?
        ORDER BY year ASC;
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn, params=(country, start_year, end_year))

    # Convert all non-text columns to numeric
    # to use .round() method and for comparisons
    text_cols = {"country", "iso_code"}
    for col in df.columns:
        if col not in text_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

def format_kpi(df: pd.DataFrame, col: str, pattern: str, scale: float = 1.0) -> tuple[str, str]:
    """Return the latest valid formatted metric value and its reference year (or 'N/A')."""
    valid = df.dropna(subset=[col])
    if valid.empty:
        return "N/A", "Data not available"
    last_row = valid.iloc[-1]
    val_str = pattern.format(last_row[col] * scale)
    year_str = f"Ref. year: {int(last_row['year'])}"
    return val_str, year_str


# Interface
def main():
    if not DB_PATH.exists():
        st.error(
            f"**SQLite database not found at `{DB_PATH}`.** "
            "Please, run `python3 src/make_dataset.py` in your terminal first."
        )
        st.stop()

    # Sidebar with country search & filters
    st.sidebar.title("🔍 Exploration Filters")

    include_aggregates = st.sidebar.checkbox(
        "Include Continents & Macro-Regions (e.g., World, Europe)",
        value=False,
        help="Enable this option to search for global aggregates, continents, or income groups.",
    )

    countries = get_countries(include_aggregates=include_aggregates)
    default_idx = countries.index("Italy") if "World" not in countries else countries.index("World")

    selected_country = st.sidebar.selectbox(
        "Select or search a Country:",
        options=countries,
        index=default_idx,
    )

    min_y, max_y = get_year_bounds(selected_country)
    default_start = max(min_y, 1965) if min_y < max_y else min_y

    year_range = st.sidebar.slider(
        "Time Range (Years):",
        min_value=min_y,
        max_value=max_y,
        value=(default_start, max_y),
        help="Drag the left slider back to explore long-term historical emissions.",
    )

    st.sidebar.markdown("---")
    show_forecast = st.sidebar.toggle(
        "📈 Show Trend Forecast",
        value=False,
        help="Extrapolate the last 10 available years forward using linear regression.",
    )
    forecast_years = (
        st.sidebar.slider(
            "Forecast Horizon (Years):",
            min_value=5,
            max_value=15,
            value=10,
        )
        if show_forecast
        else 10
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "📊 **Data Sources:** Our World in Data (OWID [Energy](https://github.com/owid/energy-data) & [CO₂](https://github.com/owid/co2-data) Catalogs)."
    )

    # SQL data loading for the selected country
    df_country = load_country_data(selected_country, year_range[0], year_range[1])

    # Header
    st.title(f"🌍 Energy & Climate Profile: {selected_country}")
    st.markdown(
        f"Historical analysis for the period **{year_range[0]}–{year_range[1]}** "
        "(energy transition, economic decoupling, and CO₂/GHG emissions)."
    )
    # KPIs cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    pop_val, pop_yr = format_kpi(df_country, "population", "{:,.2f} M", scale=1e-6)
    gdp_val, gdp_yr = format_kpi(df_country, "gdp_per_capita", "${:,.0f}")
    co2_val, co2_yr = format_kpi(df_country, "co2_per_capita", "{:,.2f} t")
    lowc_val, lowc_yr = format_kpi(df_country, "low_carbon_energy_per_capita_kwh", "{:,.0f} kWh")

    kpi1.metric("👥 Population", pop_val, pop_yr, delta_color="off")
    kpi2.metric("💶 GDP per Capita (PPP)", gdp_val, gdp_yr, delta_color="off")
    kpi3.metric("🏭 CO₂ per Capita (incl. LUC)", co2_val, co2_yr, delta_color="off")
    kpi4.metric("⚡ Low-Carbon Energy / Capita", lowc_val, lowc_yr, delta_color="off")

    st.markdown("---")
    if show_forecast:
        st.caption(
            f"📈 *Forecast mode enabled (+{forecast_years} years): dashed projections are OLS linear "
            "extrapolations fitted on the last 10 available years. "
            "They illustrate recent momentum, not policy or macroeconomic forecasts.*"
        )

    # 3 tab sections
    tab_mix, tab_decoupling, tab_co2 = st.tabs([
        "⚡ 1. Energy Mix",
        "📈 2. Economic Decoupling (GDP vs. Emissions)",
        "🏭 3. Historical CO₂ & GHG Emissions",
    ])

    # TAB 1: ENERGY MIX
    with tab_mix:
        df_mix_valid = df_country.dropna(subset=["total_energy_twh"])
        cols=["biofuels_energy_twh",
                "coal_energy_twh",
                "gas_energy_twh",
                "hydro_energy_twh",
                "nuclear_energy_twh",
                "oil_energy_twh",
                "other_renewables_including_bioenergy_energy_twh",
                "solar_energy_twh",
                "wind_energy_twh"]
        if (df_country[cols].fillna(0)!=0).any().any():
            col_opt1, col_opt2 = st.columns([3, 1])
            with col_opt1:
                st.markdown(
                    "Breakdown of energy consumption across **fossil fuels** "
                    "(coal, oil, natural gas) and **low-carbon sources** (nuclear, renewables, and bioenergy)."
                )
            with col_opt2:
                percentage_mix = st.toggle("Show as percentage (100%)", value=False)

            fig_mix = plot_energy_mix(
                df_mix_valid,
                selected_country,
                perc_mix=percentage_mix,
                show_forecast=show_forecast,
                forecast_years=forecast_years,
            )
            st.plotly_chart(fig_mix, width="stretch")

            st.subheader("📋 Data Table - Energy Mix (TWh, % & kWh/capita for low-carbon sources)")
            st.dataframe(build_mix_table(df_mix_valid), width="stretch", hide_index=True)
        else:
            st.info(
                f"Detailed **Energy Mix** data is not available for "
                f"**{selected_country}** in the selected time range."
            )

    # TAB 2: ECONOMIC DECOUPLING
    with tab_decoupling:
        # Filter strictly positive values so Base-100 indexing remains mathematically valid
        df_dec_valid = df_country[
            (df_country["gdp_per_capita"] > 0) & (df_country["co2_per_capita"] > 0)
        ].sort_values("year")

        if len(df_dec_valid) >= 5:
            actual_base_year = int(df_dec_valid["year"].iloc[0])
            st.markdown(
                "Indexed comparison (**Base Year = 100**) between economic growth (**GDP per capita**) "
                "and climate footprint (**CO₂ incl. Land-Use Change** and **Total GHG per capita**). "
                "**Absolute decoupling** occurs when GDP continues to grow while emissions decline below 100."
            )

            if actual_base_year != year_range[0]:
                st.caption(
                    f"📌 *Note: For {selected_country}, combined positive GDP and CO₂ series within the "
                    f"selected range start in **{actual_base_year}** (set as Base Year = 100).*"
                )

            has_ghg = df_dec_valid["ghg_per_capita"].dropna().gt(0).sum() >= 5
            if not has_ghg:
                st.caption(
                    "* **Total GHG per capita** data is not available for this country; "
                    "the chart displays GDP vs. CO₂ (incl. Land-Use Change).*"
                )

            fig_dec = plot_decoupling(
                df_dec_valid,
                selected_country,
                actual_base_year,
                include_ghg=has_ghg,
                show_forecast=show_forecast,
                forecast_years=forecast_years,
            )
            st.plotly_chart(fig_dec, width="stretch")

            st.subheader(f"📋 Data Table - Economic Decoupling (Base {actual_base_year} = 100)")
            st.dataframe(
                build_decoupling_table(df_dec_valid, actual_base_year),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning(
                f"**Insufficient positive joint GDP and CO₂ observations** to compute economic decoupling "
                f"for **{selected_country}** in the selected time range."
            )

    # TAB 3: HISTORICAL CO2 & GHG EMISSIONS
    with tab_co2:
        df_co2_valid = df_country.dropna(subset=["co2", "co2_per_capita"])

        if not df_co2_valid.empty:
            col_c1, col_c2 = st.columns([3, 1])
            with col_c1:
                st.markdown(
                    "Comparison between **total annual CO₂ emissions incl. Land-Use Change** "
                    "(million tonnes, left axis) and **per capita CO₂ emissions** (tonnes per person, right axis)."
                )
            with col_c2:
                show_ghg = st.toggle("Overlay Total GHG (Mt CO₂e)", value=False)

            fig_co2 = plot_co2_trend(
                df_co2_valid,
                selected_country,
                show_ghg=show_ghg,
                show_forecast=show_forecast,
                forecast_years=forecast_years,
            )
            st.plotly_chart(fig_co2, width="stretch")

            st.subheader("📋 Data Table - Historical CO₂ & GHG Emissions Series")
            st.dataframe(build_co2_table(df_co2_valid), width="stretch", hide_index=True)
        else:
            st.warning(
                f"CO₂ emissions data is not available for **{selected_country}** "
                "in the selected time range."
            )


pg = st.navigation([
    st.Page(main, title="Country Profile", icon="🌍", default=True),
    st.Page("views/1_Country_Rankings.py", title="Country Rankings", icon="🏆"),
])
pg.run()