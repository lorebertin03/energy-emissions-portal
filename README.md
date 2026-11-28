# 🌍 Global Energy Transition & Emissions Portal

An interactive Data Visualization web application built with **Python** (**Pandas**, **Streamlit**, **Plotly**, **NumPy**, **SciPy**, and **SQLite** modules) to explore national and regional trends in energy consumption, economic decoupling, and greenhouse gasses (CO₂ and total GHG) emissions.

---

## Key Features

* **Country & Macro-Region Search:** Searchable sidebar selector filtering entities with valid ISO codes (`iso_code IS NOT NULL`), with an optional checkbox to include continents and macro-aggregates (e.g., *World*, *Europe*, *European Union (27)*). Defaults to *World* (when available) or *Italy*.
* **Dynamic Time Range Slider:** Automatically adapts to the earliest and latest available historical records for the selected entity, starting from 1965 by default while allowing exploration of earlier historical emissions series.
* **Executive KPI Overview:** Displays the latest valid figures and reference years within the selected range for:
  1. **Population**
  2. **Real GDP per Capita (PPP)**
  3. **CO₂ per Capita (including Land-Use Change)**
  4. **Low-Carbon Energy / Capita (kWh)**
* **Three Analytical Views (Interactive Chart + Structured Table):**
  1. **Energy Mix:** Stacked area chart across 9 individual energy sources (`Coal`, `Oil`, `Natural Gas`, `Nuclear`, `Hydropower`, `Wind`, `Solar`, `Biofuels`, and `Other Renewables & Bioenergy`), with a toggle between absolute consumption (**TWh**) and percentage breakdown (**100%**). The accompanying table also computes fossil fuel, renewable, and low-carbon share aggregates.
  2. **Economic Decoupling (GDP vs. Emissions):** Indexed comparison (**Base Year = 100**) tracking real GDP per Capita (PPP) against CO₂ per Capita and, when at least 5 positive observations exist, total GHG per Capita (CO₂eq).
  3. **Historical CO₂ & GHG Emissions:** Dual-axis chart combining annual CO₂ emissions (Mt) - with an optional **Total GHG (Mt CO₂eq)** overlay - and per capita CO₂ emissions (t/person), alongside cumulative emissions and global share metrics in the table.
* **Forecast Projections**: For each chart, an optional checkbox includes or excludes forecast projections from 5 to 15 years.
---

## Relational Database Architecture (SQLite)

The portal queries a normalized local **SQLite** database (`data/processed/owid_energy.db`) built by [`src/make_dataset.py`](https://github.com/lorebertin03/energy-emissions-portal/blob/main/src/make_dataset.py) starting from the original CSVs to improve storage efficiency. 

### Schema & Optimization

| Object | Type | Purpose |
|---|---|---|
| `co2_emissions` | Base Table | Stores demographic data (`population`, `gdp`), CO₂, cumulative emissions, global shares, and total GHG series. |
| `energy_mix` | Base Table | Stores the 9 individual energy sources (`*_energy_twh`), aggregate `total_energy_twh`, and `low_carbon_energy_per_capita_kwh`. |
| `idx_co2_cy` / `idx_en_cy` | Composite B-Tree Indexes | Defined on `(country, year)` on both base tables to accelerate `WHERE` filtering and `JOIN` matching. |
| `country_data` | Virtual SQL `VIEW` | Combines the two base tables via a `LEFT JOIN` on `(country, year)` without duplicating data on disk, aliases key emissions columns (`co2`, `co2_per_capita`, `cumulative_co2`, `share_global_co2`), and computes `gdp_per_capita` dynamically using `NULLIF(c.population, 0)` to prevent division-by-zero errors. 

### Data Quality & Edge-Case Handling

* **Parameterized Queries & Caching:** All SQL queries in `app.py` use `?` placeholders and `@st.cache_data` caching for lookups.
* **Numeric Type Coercion:** All non-text columns retrieved from SQLite are explicitly converted via `pd.to_numeric(..., errors="coerce")` so all-`NULL` series become `float64` (`NaN`) rather than Python `NoneType`, thus avoiding rounding and comparison errors.
* **Entity Filtering:** Excludes redundant duplicates (`(EI)`, `(Shift)`, `(Ember)`, `(GCP)`) when macro-regions are enabled, and maintains an explicit `EXCLUDED_ENTITIES` tuple (applied via SQL `NOT IN`) to hide records with insufficient chartable data in the searchable sidebar selector.
* **Missing Series Handling:**
  * **Tab 1 (Energy Mix):** Verifies that at least one non-zero value exists across the 9 energy source columns; otherwise displays an informational notice (`st.info`) that such value does not exist.
  * **Tab 2 (Decoupling):** Filters strictly positive `gdp_per_capita` and `co2_per_capita` observations (requiring at least 5 joint records) to ensure mathematically valid Base-100 indexing; otherwise displays a warning (`st.warning`).
  * **Tab 3 (Emissions):** Checks for valid `co2` and `co2_per_capita` records and displays a warning (`st.warning`) when unavailable.
* **Stripping Unreasonable Predictions:** Takes to 0 every forecast minimum which is negative (except CO₂ where Land-Use change could take to net negative CO₂ emissions).


---

## Work in Progress

* **Country Rankings Page:** Currently under development - a dedicated view of the web application that will present one or more interactive **country rankings** based on custom composite scores (evaluating national performance across energy transition, low-carbon adoption, economic decoupling, and emissions metrics).

---

## Data Sources

All datasets are programmatically ingested from the official **Our World in Data (OWID)** catalog:

* **Energy Data:** `https://catalog.ourworldindata.org/energy/owid_energy/owid_energy.csv` ([OWID Energy Data Repository](https://github.com/owid/energy-data))
* **Emissions & Demographics Data:** `https://catalog.ourworldindata.org/emissions/owid_co2/owid_co2.csv` ([OWID CO₂ Data Repository](https://github.com/owid/co2-data))

---

## Project Structure

```text
energy-emissions-portal/
├── app.py                        # Streamlit web interface & parameterized SQLite queries
├── requirements.txt              # Python package dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Excludes virtual environments and caches
├── data/
│   └── processed/
│       └── owid_energy.db        # Normalized SQLite database (base tables + SQL VIEW)
└── src/
    ├── __init__.py               # Package marker for modular imports
    ├── make_dataset.py           # Builds the SQLite dataset from OWID CSVs
    └── plots.py                  # Plotly chart builders & Pandas summary tables
```

---

## Local Setup & Usage

### 1. Clone the repository and create a virtual environment

```bash
git clone https://github.com/lorebertin03/energy-emissions-portal
cd energy-emissions-portal
python3 -m venv .venv
```

Activate the virtual environment:
* **Linux / macOS:** `source .venv/bin/activate`
* **Windows (PowerShell):** `.venv\Scripts\Activate.ps1`

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Build or refresh the SQLite database

```bash
python3 src/make_dataset.py
```

This script downloads the latest OWID catalog files, populates `co2_emissions` and `energy_mix`, creates the composite `(country, year)` indexes, and generates the `country_data` view inside `data/processed/owid_energy.db`.

### 4. Launch the Streamlit application

```bash
streamlit run app.py
```

The portal will open locally at `http://localhost:8501`.

---

## Tech Stack

* **Language:** Python
* **Web Framework:** Streamlit
* **Visualization:** Plotly (`plotly.graph_objects`, `plotly.subplots`)
* **Data Manipulation:** Pandas
* **Database:** SQLite (`sqlite3` standard library)
* **Statistics:** NumPY, SciPy
