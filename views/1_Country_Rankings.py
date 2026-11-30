import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.scoring import (
    DB_PATH,
    compute_decoupling_ranking,
    compute_energy_transition_ranking,
    load_all_countries_data,
)

@st.cache_data
def get_cached_all_countries() -> pd.DataFrame:
    """Cache multi-country historical query from SQLite."""
    return load_all_countries_data(min_year=1990)

@st.cache_data
def get_rankable_countries(window_years: int, min_population: int) -> list[str]:
    """Return sorted countries present in at least one ranking for the active filters."""
    df_all = get_cached_all_countries()
    en_df = compute_energy_transition_ranking(
        df_all, window_years=window_years, min_population=min_population
    )
    dec_df = compute_decoupling_ranking(
        df_all, window_years=window_years, min_population=min_population
    )
    countries = set()
    if not en_df.empty:
        countries.update(en_df["Country"].tolist())
    if not dec_df.empty:
        countries.update(dec_df["Country"].tolist())
    return sorted(countries)

EN_WEIGHT_DEFAULTS = {"w_share": 40, "w_kwh": 25, "w_mom": 35}
DEC_WEIGHT_DEFAULTS = {"w_lvl": 35, "w_trj": 35, "w_dec": 30}


def init_weight_group(defaults: dict[str, int]) -> None:
    """Initialize linked weight sliders in session_state if not already set."""
    for key, default_val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_val


def rebalance_weights(changed_key: str, all_keys: tuple[str, str, str]) -> None:
    """Adjust the other two sliders proportionally so the sum is always exactly 100."""
    new_val = int(st.session_state[changed_key])
    remaining = 100 - new_val
    other1, other2 = [k for k in all_keys if k != changed_key]
    v1 = int(st.session_state[other1])
    v2 = int(st.session_state[other2])

    if (v1 + v2) > 0:
        new_v1 = round(remaining * v1 / (v1 + v2))
        new_v2 = remaining - new_v1
    else:
        # If both other weights were 0, split the remaining budget evenly
        new_v1 = remaining // 2
        new_v2 = remaining - new_v1

    st.session_state[other1] = new_v1
    st.session_state[other2] = new_v2


def reset_weights(defaults: dict[str, int]) -> None:
    """Restore default weights for a ranking tab."""
    for key, default_val in defaults.items():
        st.session_state[key] = default_val

def plot_top_bottom_bar(
    df: pd.DataFrame,
    title: str,
    mode: str = "Top 15",
    highlight_country: str | None = None,
) -> go.Figure:
    """Horizontal bar chart showing Top 15 or Bottom 15 ranked countries."""
    subset = df.head(15).copy() if mode == "Top 15" else df.tail(15).copy()

    # Append highlighted country if not already visible in Top/Bottom 15
    if (
        highlight_country
        and highlight_country in df["Country"].values
        and highlight_country not in subset["Country"].values
    ):
        extra = df[df["Country"] == highlight_country]
        subset = pd.concat([subset, extra], ignore_index=True)

    subset = subset.sort_values("Rank", ascending=False)
    colors = [
        "#e63946" if c == highlight_country else "#2a9d8f" if mode == "Top 15" else "#457b9d"
        for c in subset["Country"]
    ]

    fig = go.Figure(
        go.Bar(
            x=subset["Score (0-100)"],
            y=[f"#{r} {c}" for r, c in zip(subset["Rank"], subset["Country"])],
            orientation="h",
            marker_color=colors,
            text=subset["Score (0-100)"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Score: %{x:.1f} / 100<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Composite Score (0–100)",
        xaxis={"range": [0, 108]},
        height=470,
        margin={"l": 20, "r": 30, "t": 55, "b": 35},
    )
    return fig


def main():
    if not DB_PATH.exists():
        st.error(
            f"**SQLite database not found at `{DB_PATH}`.** "
            "Please run `python3 src/make_dataset.py` first."
        )
        st.stop()

    st.title("🏆 Global Energy & Climate Country Rankings")
    st.markdown(
        "Statistical rankings built with **SciPy** (`linregress`, `spearmanr`, `winsorize`, "
        "`zscore`, and Normal CDF normalization) over multi-year national trajectories."
    )

    # Sidebar controls
    st.sidebar.title("⚙️ Ranking Settings")
    window_years = st.sidebar.slider(
        "Trend Analysis Window (Years):",
        min_value=5,
        max_value=20,
        value=10,
        help="Number of recent years used to estimate linear slopes, Spearman correlations, and sparklines.",
    )

    pop_options = {
        "All sovereign states": 0,
        "Population ≥ 1 Million": 1_000_000,
        "Population ≥ 5 Million": 5_000_000,
        "Population ≥ 10 Million": 10_000_000,
    }
    pop_label = st.sidebar.selectbox(
        "Minimum Population Filter:",
        options=list(pop_options.keys()),
        index=1,
    )
    min_population = pop_options[pop_label]

    df_all = get_cached_all_countries()
    available_countries = ["None"] + get_rankable_countries(window_years, min_population)
    highlight_choice = st.sidebar.selectbox(
        "Highlight a Country in Charts:",
        options=available_countries,
        index=available_countries.index("None"),
    )
    highlight_country = None if highlight_choice == "None" else highlight_choice
    st.sidebar.markdown("---")
    
    use_winsorize = st.sidebar.toggle(
        "Mitigate Outliers (5% Winsorization)",
        value=True,
        help=(
            "Clips the extreme 5% lower and upper tails before computing Z-scores, "
            "preventing extreme outliers from compressing the score distribution."
        ),
    )
    
    with st.expander("📐 Scoring Methodology (SciPy Statistical Pipeline)"):
        st.markdown(
            rf"""
            1. **Trend Estimation (`scipy.stats.linregress`):** Fits an Ordinary Least-Squares (OLS) regression
               across the selected multi-year window to capture transition velocity (`pp/yr`) and emissions slope (`t/yr`).
            2. **Decoupling Measurement (`scipy.stats.spearmanr`):** Computes Spearman rank correlation ($\rho$)
               between GDP per capita and CO₂ per capita, rewarding negative correlation only during positive GDP growth.
            3. 3. **Outlier Protection (`scipy.stats.mstats.winsorize` - {"Enabled" if use_winsorize else "Disabled"}):**
               Optional toggle in the sidebar that clips the extreme 5% lower and upper tails so statistical
               outliers do not compress the global score distribution.
            4. **0–100 Normalization (`scipy.stats.zscore` + `scipy.stats.norm.cdf`):** Standardizes each pillar,
               computes the weighted composite Z-score, and maps it via the Normal CDF ($\Phi(Z) \\times 100$) so `50.0`
               represents the cross-country median performance.
            """
        )

    tab_energy, tab_decoupling = st.tabs([
        "⚡ 1. Energy Transition Ranking",
        "📉 2. Decarbonization & Decoupling Ranking",
    ])

    # TAB 1: ENERGY TRANSITION RANKING
    with tab_energy:
        en_keys = tuple(EN_WEIGHT_DEFAULTS.keys())
        init_weight_group(EN_WEIGHT_DEFAULTS)

        with st.expander("🎚️ Customize Energy Transition Weights (Sum = 100%)"):
            wc1, wc2, wc3 = st.columns(3)
            wc1.slider(
                "Current Low-Carbon Share (%)",
                min_value=0,
                max_value=100,
                key="w_share",
                on_change=rebalance_weights,
                args=("w_share", en_keys),
            )
            wc2.slider(
                "Low-Carbon Energy / Capita (KWh)",
                min_value=0,
                max_value=100,
                key="w_kwh",
                on_change=rebalance_weights,
                args=("w_kwh", en_keys),
            )
            wc3.slider(
                f"{window_years}Y Transition Speed (%)",
                min_value=0,
                max_value=100,
                key="w_mom",
                on_change=rebalance_weights,
                args=("w_mom", en_keys),
            )
            st.button(
                "↺ Reset Default Weights",
                key="reset_en_weights",
                on_click=reset_weights,
                args=(EN_WEIGHT_DEFAULTS,),
            )

        w_share = st.session_state["w_share"]
        w_kwh = st.session_state["w_kwh"]
        w_mom = st.session_state["w_mom"]

        rank_en = compute_energy_transition_ranking(
            df_all,
            window_years=window_years,
            min_population=min_population,
            w_share=w_share,
            w_per_capita=w_kwh,
            w_momentum=w_mom,
            winsorize=use_winsorize,
        )

        if rank_en.empty:
            st.warning("Not enough countries meet the current filter criteria.")
        else:
            missing_hi_note = ""
            if highlight_country and highlight_country not in rank_en["Country"].values:
                missing_hi_note = (
                    f" **{highlight_country}** is not included because it lacks detailed "
                    "energy-mix records or does not meet the current population/window filters."
                )

            st.info(
                f"**Data Coverage Note:** This ranking evaluates **{len(rank_en)} countries**. "
                "Many nations are excluded because detailed energy breakdown by source "
                "(fossil fuels, nuclear, and renewables) is only tracked for major economies in the "
                "OWID/Energy Institute catalog, in addition to the active population and recent-data filters."
                f"{missing_hi_note}"
            )
            k1, k2, k3, k4 = st.columns(4)
            top_row = rank_en.iloc[0]
            k1.metric("🥇 #1 Ranked Country", top_row["Country"], f"Score: {top_row['Score (0-100)']:.1f}")
            k2.metric("🌍 Countries Evaluated", f"{len(rank_en)}", f"{window_years}Y window")
            k3.metric("📊 Median Low-Carbon Share", f"{rank_en['Low-Carbon Share (%)'].median():.1f}%")
            if highlight_country and highlight_country in rank_en["Country"].values:
                hi_row = rank_en[rank_en["Country"] == highlight_country].iloc[0]
                k4.metric(
                    f"📍 {highlight_country} Rank",
                    f"#{int(hi_row['Rank'])} / {len(rank_en)}",
                    f"Score: {hi_row['Score (0-100)']:.1f}",
                    delta_color="off",
                )
            else:
                k4.metric("⚡ Fastest Transition", rank_en.loc[rank_en["Transition Speed (pp/yr)"].idxmax(), "Country"])

            c_left, c_right = st.columns([1.1, 1.2])
            with c_left:
                fig_bar = plot_top_bottom_bar(
                    rank_en,
                    title=f"Energy Transition Score - Top 15",
                    mode="Top 15",
                    highlight_country=highlight_country,
                )
                st.plotly_chart(fig_bar, width="stretch")

            with c_right:
                fig_bar = plot_top_bottom_bar(
                    rank_en,
                    title=f"Energy Transition Score - Bottom 15",
                    mode="Bottom 15",
                    highlight_country=highlight_country,
                )
                st.plotly_chart(fig_bar, width="stretch")

            st.subheader(f"📋 Full Energy Transition Ranking ({window_years}-Year Sparklines)")
            display_en = rank_en.drop(columns=["Population"])
            st.dataframe(
                display_en,
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
                    "Score (0-100)": st.column_config.ProgressColumn(
                        "Score (0–100)", format="%.1f", min_value=0, max_value=100
                    ),
                    "Low-Carbon Share (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "Low-Carbon / Capita (kWh)": st.column_config.NumberColumn(format="%,.0f kWh"),
                    "Transition Speed (pp/yr)": st.column_config.NumberColumn(format="%+.2f pp/yr"),
                    "Trend R²": st.column_config.NumberColumn(format="%.2f"),
                    "Low-Carbon Sparkline": st.column_config.AreaChartColumn(
                        f"{window_years}Y Low-Carbon (%)", y_min=0, y_max=100
                    ),
                },
            )

    # TAB 2: DECARBONIZATION & DECOUPLING RANKING
    with tab_decoupling:
        dec_keys = tuple(DEC_WEIGHT_DEFAULTS.keys())
        init_weight_group(DEC_WEIGHT_DEFAULTS)

        with st.expander("🎚️ Customize Decarbonization & Decoupling Weights (Sum = 100%)"):
            dc1, dc2, dc3 = st.columns(3)
            dc1.slider(
                "Low CO₂ / Capita Level (%)",
                min_value=0,
                max_value=100,
                key="w_lvl",
                on_change=rebalance_weights,
                args=("w_lvl", dec_keys),
            )
            dc2.slider(
                f"{window_years}Y CO₂ Reduction Slope (%)",
                min_value=0,
                max_value=100,
                key="w_trj",
                on_change=rebalance_weights,
                args=("w_trj", dec_keys),
            )
            dc3.slider(
                "GDP–CO₂ Decoupling - Spearman (%)",
                min_value=0,
                max_value=100,
                key="w_dec",
                on_change=rebalance_weights,
                args=("w_dec", dec_keys),
            )
            st.button(
                "↺ Reset Default Weights",
                key="reset_dec_weights",
                on_click=reset_weights,
                args=(DEC_WEIGHT_DEFAULTS,),
            )

        w_lvl = st.session_state["w_lvl"]
        w_trj = st.session_state["w_trj"]
        w_dec = st.session_state["w_dec"]

        rank_dec = compute_decoupling_ranking(
            df_all,
            window_years=window_years,
            min_population=min_population,
            w_level=w_lvl,
            w_trajectory=w_trj,
            w_decoupling=w_dec,
            winsorize=use_winsorize,
        )

        if rank_dec.empty:
            st.warning("Not enough countries meet the current filter criteria.")
        else:
            if highlight_country and highlight_country not in rank_dec["Country"].values:
                st.info(
                    f"**{highlight_country}** is not included in this ranking because "
                    "it lacks recent joint GDP and CO₂ per capita records in the selected window."
                )
            k1, k2, k3, k4 = st.columns(4)
            top_row = rank_dec.iloc[0]
            k1.metric("🥇 #1 Ranked Country", top_row["Country"], f"Score: {top_row['Score (0-100)']:.1f}")
            k2.metric("🌍 Countries Evaluated", f"{len(rank_dec)}", f"{window_years}Y window")
            k3.metric("🏭 Median CO₂ / Capita", f"{rank_dec['CO₂ / Capita (t)'].median():.2f} t")
            if highlight_country and highlight_country in rank_dec["Country"].values:
                hi_row = rank_dec[rank_dec["Country"] == highlight_country].iloc[0]
                k4.metric(
                    f"📍 {highlight_country} Rank",
                    f"#{int(hi_row['Rank'])} / {len(rank_dec)}",
                    f"Score: {hi_row['Score (0-100)']:.1f}",
                    delta_color="off",
                )
            else:
                k4.metric("📉 Steepest CO₂ Drop", rank_dec.loc[rank_dec["CO₂ Trend (t/yr)"].idxmin(), "Country"])

            c_left, c_right = st.columns([1.1, 1.2])
            with c_left:
                fig_bar_dec = plot_top_bottom_bar(
                    rank_dec,
                    title=f"Decarbonization & Decoupling Score - Top 15",
                    mode="Top 15",
                    highlight_country=highlight_country,
                )
                st.plotly_chart(fig_bar_dec, width="stretch")

            with c_right:
                fig_bar_dec = plot_top_bottom_bar(
                    rank_dec,
                    title=f"Decarbonization & Decoupling Score - Bottom 15",
                    mode="Bottom 15",
                    highlight_country=highlight_country,
                )
                st.plotly_chart(fig_bar_dec, width="stretch")

            st.subheader(f"📋 Full Decarbonization & Decoupling Ranking ({window_years}-Year Sparklines)")
            display_dec = rank_dec.drop(columns=["Population"])
            st.dataframe(
                display_dec,
                width="stretch",
                hide_index=True,
                column_config={
                    "Rank": st.column_config.NumberColumn("Rank", format="#%d"),
                    "Score (0-100)": st.column_config.ProgressColumn(
                        "Score (0–100)", format="%.1f", min_value=0, max_value=100
                    ),
                    "CO₂ / Capita (t)": st.column_config.NumberColumn(format="%.2f t"),
                    "CO₂ Trend (t/yr)": st.column_config.NumberColumn(format="%+.3f t/yr"),
                    "GDP Growth (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                    "Spearman ρ (GDP-CO₂)": st.column_config.NumberColumn(format="%+.2f"),
                    "CO₂ Sparkline": st.column_config.LineChartColumn(
                        f"{window_years}Y CO₂ / Capita"
                    ),
                    "GDP Sparkline": st.column_config.LineChartColumn(
                        f"{window_years}Y GDP / Capita"
                    ),
                },
            )


main()
