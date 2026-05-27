"""
EV Demand Forecasting - Data Consolidation Script (v2)
======================================================
Primary Dataset: NewRegistrationofCarsbyMake.csv (new car registrations)

This script consolidates multiple datasets for EV demand forecasting in Singapore:
- New Car Registrations by Make/Fuel Type (FLOW data - primary)
- COE Bidding Results/Prices
- Electricity Tariffs
- EV Incentives Reference

Note: "Others" fuel type in pre-2023 data includes some hybrids/EVs.
      From 2023+, Electric and Petrol-Electric are properly categorized.

Output: A consolidated monthly dataset ready for time series forecasting
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Define paths
BASE_DIR = Path(__file__).parent.parent
DATASETS_DIR = BASE_DIR / "Datasets"
SUGGESTED_DIR = BASE_DIR / "Suggested Dataset"
OUTPUT_DIR = BASE_DIR / "Processed"

# Create output directory if it doesn't exist
OUTPUT_DIR.mkdir(exist_ok=True)


def load_new_registrations():
    """
    Load and process New Car Registrations (FLOW data) - PRIMARY DATASET

    Note on fuel_type categories:
    - 'Electric': Pure battery electric vehicles (BEV)
    - 'Petrol-Electric': Hybrid vehicles (HEV)
    - 'Petrol-Electric (Plug-In)': Plug-in hybrid vehicles (PHEV)
    - 'Others': Pre-2023 catch-all (includes some hybrids/EVs)
    - 'Diesel-Electric': Diesel hybrid
    - 'Diesel-Electric (Plug-In)': Diesel plug-in hybrid
    """
    print("Loading New Car Registrations data (PRIMARY)...")

    df = pd.read_csv(SUGGESTED_DIR / "NewRegistrationofCarsbyMake.csv")

    # Handle empty values
    df['number'] = pd.to_numeric(df['number'], errors='coerce').fillna(0)

    # === Aggregate by month and fuel_type ===
    monthly_fuel = df.groupby(['month', 'fuel_type'])['number'].sum().reset_index()

    # Pivot to get each fuel type as a column
    pivot_fuel = monthly_fuel.pivot_table(
        index='month',
        columns='fuel_type',
        values='number',
        aggfunc='sum'
    ).reset_index()
    pivot_fuel.columns.name = None

    # Rename columns for clarity
    rename_map = {
        'Electric': 'ev_new_reg',
        'Petrol-Electric (Plug-In)': 'phev_new_reg',
        'Petrol-Electric': 'hybrid_new_reg',
        'Petrol': 'petrol_new_reg',
        'Diesel': 'diesel_new_reg',
        'Others': 'others_new_reg',
        'Diesel-Electric': 'diesel_hybrid_new_reg',
        'Diesel-Electric (Plug-In)': 'diesel_phev_new_reg'
    }
    pivot_fuel = pivot_fuel.rename(columns=rename_map)

    # Fill NaN with 0 for all numeric columns
    for col in pivot_fuel.columns:
        if col != 'month':
            pivot_fuel[col] = pivot_fuel[col].fillna(0).astype(int)

    # Ensure all expected columns exist
    for col in ['ev_new_reg', 'phev_new_reg', 'hybrid_new_reg', 'petrol_new_reg',
                'diesel_new_reg', 'others_new_reg', 'diesel_hybrid_new_reg', 'diesel_phev_new_reg']:
        if col not in pivot_fuel.columns:
            pivot_fuel[col] = 0

    # === Create aggregate EV metrics ===
    # Total plug-in vehicles (BEV + PHEV)
    pivot_fuel['total_plugin_new_reg'] = (
        pivot_fuel['ev_new_reg'] +
        pivot_fuel['phev_new_reg'] +
        pivot_fuel['diesel_phev_new_reg']
    )

    # Total electrified = BEV + PHEV + HEV (all electric powertrains)
    pivot_fuel['total_electrified_new_reg'] = (
        pivot_fuel['total_plugin_new_reg'] +
        pivot_fuel['hybrid_new_reg'] +
        pivot_fuel['diesel_hybrid_new_reg']
    )

    # Total ICE (petrol + diesel)
    pivot_fuel['total_ice_new_reg'] = pivot_fuel['petrol_new_reg'] + pivot_fuel['diesel_new_reg']

    # Total new registrations
    reg_cols = ['ev_new_reg', 'phev_new_reg', 'hybrid_new_reg', 'petrol_new_reg',
                'diesel_new_reg', 'others_new_reg', 'diesel_hybrid_new_reg', 'diesel_phev_new_reg']
    pivot_fuel['total_new_reg'] = pivot_fuel[reg_cols].sum(axis=1)

    # Market share percentages
    pivot_fuel['ev_share_pct'] = (pivot_fuel['ev_new_reg'] / pivot_fuel['total_new_reg'] * 100).round(2)
    pivot_fuel['plugin_share_pct'] = (pivot_fuel['total_plugin_new_reg'] / pivot_fuel['total_new_reg'] * 100).round(2)
    pivot_fuel['electrified_share_pct'] = (pivot_fuel['total_electrified_new_reg'] / pivot_fuel['total_new_reg'] * 100).round(2)
    pivot_fuel['ice_share_pct'] = (pivot_fuel['total_ice_new_reg'] / pivot_fuel['total_new_reg'] * 100).round(2)

    # === Calculate cumulative stock (proxy) ===
    # Note: This is approximate as we don't have deregistration data
    pivot_fuel = pivot_fuel.sort_values('month')
    pivot_fuel['ev_cumulative'] = pivot_fuel['ev_new_reg'].cumsum()
    pivot_fuel['plugin_cumulative'] = pivot_fuel['total_plugin_new_reg'].cumsum()
    pivot_fuel['electrified_cumulative'] = pivot_fuel['total_electrified_new_reg'].cumsum()

    # === Aggregate by month and make (for EV brands analysis) ===
    ev_makes = df[df['fuel_type'] == 'Electric'].groupby(['month', 'make'])['number'].sum().reset_index()

    # Get top EV brands monthly
    top_ev_brands = ['TESLA', 'BYD', 'MERCEDES BENZ', 'B.M.W.', 'HYUNDAI', 'KIA', 'VOLVO', 'AUDI']

    for brand in top_ev_brands:
        brand_col = f"ev_{brand.lower().replace('.', '').replace(' ', '_')}"
        brand_data = ev_makes[ev_makes['make'] == brand][['month', 'number']].rename(columns={'number': brand_col})
        pivot_fuel = pivot_fuel.merge(brand_data, on='month', how='left')
        pivot_fuel[brand_col] = pivot_fuel[brand_col].fillna(0).astype(int)

    print(f"  Loaded {len(pivot_fuel)} months of new registration data")
    print(f"  Date range: {pivot_fuel['month'].min()} to {pivot_fuel['month'].max()}")

    return pivot_fuel


def load_coe_prices():
    """Load and process COE Bidding Results"""
    print("Loading COE Prices data...")

    df = pd.read_csv(SUGGESTED_DIR / "COEBiddingResultsPrices.csv")

    # Clean numeric columns (remove commas)
    for col in ['premium', 'bids_success', 'bids_received', 'quota']:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

    # Calculate monthly average COE price per category (average of 2 bidding exercises)
    monthly_coe = df.groupby(['month', 'vehicle_class']).agg({
        'premium': 'mean',
        'quota': 'sum',
        'bids_success': 'sum',
        'bids_received': 'sum'
    }).reset_index()

    # Pivot COE premium prices
    coe_premium = monthly_coe.pivot_table(
        index='month',
        columns='vehicle_class',
        values='premium',
        aggfunc='mean'
    ).reset_index()
    coe_premium.columns.name = None

    # Rename columns
    rename_map = {
        'Category A': 'coe_cat_a',
        'Category B': 'coe_cat_b',
        'Category C': 'coe_cat_c',
        'Category D': 'coe_cat_d',
        'Category E': 'coe_cat_e'
    }
    coe_premium = coe_premium.rename(columns=rename_map)

    # Also get quota data
    coe_quota = monthly_coe.pivot_table(
        index='month',
        columns='vehicle_class',
        values='quota',
        aggfunc='sum'
    ).reset_index()
    coe_quota.columns.name = None
    coe_quota = coe_quota.rename(columns={
        'Category A': 'quota_cat_a',
        'Category B': 'quota_cat_b',
        'Category C': 'quota_cat_c',
        'Category D': 'quota_cat_d',
        'Category E': 'quota_cat_e'
    })

    # Merge premium and quota
    coe_data = coe_premium.merge(coe_quota, on='month', how='outer')

    # Round COE values
    for col in coe_data.columns:
        if col.startswith('coe_'):
            coe_data[col] = coe_data[col].round(0)

    # Calculate total car quota (Cat A + Cat B)
    if 'quota_cat_a' in coe_data.columns and 'quota_cat_b' in coe_data.columns:
        coe_data['quota_cars_total'] = coe_data['quota_cat_a'] + coe_data['quota_cat_b']

    print(f"  Loaded {len(coe_data)} months of COE data")
    print(f"  Date range: {coe_data['month'].min()} to {coe_data['month'].max()}")

    return coe_data


def load_electricity_tariff():
    """Load and process Electricity Tariff data"""
    print("Loading Electricity Tariff data...")

    df = pd.read_csv(SUGGESTED_DIR / "ElectricityTariffMonthly.csv")

    # Get the domestic tariff row (most relevant for EV charging at home)
    domestic_row = df[df['DataSeries'].str.contains('Low Tension Supplies - Domestic', na=False)]

    if len(domestic_row) == 0:
        print("  Warning: Could not find domestic tariff row")
        return pd.DataFrame(columns=['month', 'electricity_tariff'])

    # Transpose the data
    tariff_data = domestic_row.iloc[0, 1:].reset_index()
    tariff_data.columns = ['month_raw', 'electricity_tariff']

    # Convert month format from "2024Jan" to "2024-01"
    month_mapping = {
        'Jan': '01', 'Feb': '02', 'Mar': '03', 'Apr': '04',
        'May': '05', 'Jun': '06', 'Jul': '07', 'Aug': '08',
        'Sep': '09', 'Oct': '10', 'Nov': '11', 'Dec': '12'
    }

    def convert_month(month_str):
        try:
            year = month_str[:4]
            month_name = month_str[4:]
            month_num = month_mapping.get(month_name)
            if month_num:
                return f"{year}-{month_num}"
        except:
            pass
        return None

    tariff_data['month'] = tariff_data['month_raw'].apply(convert_month)
    tariff_data = tariff_data[tariff_data['month'].notna()][['month', 'electricity_tariff']]
    tariff_data['electricity_tariff'] = pd.to_numeric(tariff_data['electricity_tariff'], errors='coerce')

    # Sort by month
    tariff_data = tariff_data.sort_values('month').reset_index(drop=True)

    print(f"  Loaded {len(tariff_data)} months of electricity tariff data")
    print(f"  Date range: {tariff_data['month'].min()} to {tariff_data['month'].max()}")

    return tariff_data


def load_ev_incentives():
    """Load EV Incentives Reference data"""
    print("Loading EV Incentives Reference data...")

    df = pd.read_csv(SUGGESTED_DIR / "EV_Incentives_Reference.csv")

    # Convert dates
    df['start_date'] = pd.to_datetime(df['start_date'])
    df['end_date'] = pd.to_datetime(df['end_date'])

    print(f"  Loaded {len(df)} incentive periods")

    return df


def map_incentives_to_months(incentives_df, months):
    """Map EV incentives to each month"""
    result = []

    for month in months:
        month_date = pd.to_datetime(month + '-01')

        # Find applicable incentive scheme
        applicable = incentives_df[
            (incentives_df['start_date'] <= month_date) &
            (incentives_df['end_date'] >= month_date)
        ]

        if len(applicable) > 0:
            row = applicable.iloc[0]
            result.append({
                'month': month,
                'scheme_name': row['scheme_name'],
                'ev_rebate_max': row['ev_rebate_max'],
                'ves_a1_rebate': row['ves_a1_rebate'],
                'arf_floor': row['arf_floor'],
                'road_tax_rebate_pct': row['road_tax_rebate_pct']
            })
        else:
            # Default values for periods without specific schemes
            result.append({
                'month': month,
                'scheme_name': 'Pre-CEVS',
                'ev_rebate_max': 0,
                'ves_a1_rebate': 0,
                'arf_floor': 5000,
                'road_tax_rebate_pct': 0
            })

    return pd.DataFrame(result)


def add_time_features(df):
    """Add time-based features for modeling"""
    df = df.copy()

    # Basic time features
    df['year'] = df['month'].str[:4].astype(int)
    df['month_num'] = df['month'].str[5:7].astype(int)

    # Time index (months since start)
    df['time_index'] = range(len(df))

    # Quarter
    df['quarter'] = ((df['month_num'] - 1) // 3) + 1

    # Seasonal indicators
    df['is_q4'] = (df['quarter'] == 4).astype(int)  # Q4 often has higher sales (year-end)
    df['is_jan'] = (df['month_num'] == 1).astype(int)  # Jan often lower (CNY period)
    df['is_feb'] = (df['month_num'] == 2).astype(int)  # Feb often lower (CNY period)

    return df


def add_lag_features(df, target_col='ev_new_reg', lags=[1, 2, 3, 6, 12]):
    """Add lagged features for time series modeling"""
    df = df.copy()
    df = df.sort_values('month')

    for lag in lags:
        df[f'{target_col}_lag{lag}'] = df[target_col].shift(lag)

    # Rolling statistics
    df[f'{target_col}_ma3'] = df[target_col].rolling(window=3).mean()
    df[f'{target_col}_ma6'] = df[target_col].rolling(window=6).mean()
    df[f'{target_col}_ma12'] = df[target_col].rolling(window=12).mean()

    # Year-over-year growth
    df[f'{target_col}_yoy_growth'] = (
        (df[target_col] - df[target_col].shift(12)) / df[target_col].shift(12) * 100
    ).round(2)

    # Month-over-month growth
    df[f'{target_col}_mom_growth'] = (
        (df[target_col] - df[target_col].shift(1)) / df[target_col].shift(1) * 100
    ).round(2)

    return df


def main():
    """Main function to consolidate all datasets"""
    print("=" * 60)
    print("EV Demand Forecasting - Data Consolidation (v2)")
    print("Primary Dataset: NewRegistrationofCarsbyMake.csv")
    print("=" * 60)
    print()

    # Load all datasets
    new_reg = load_new_registrations()
    coe_prices = load_coe_prices()
    elec_tariff = load_electricity_tariff()
    incentives = load_ev_incentives()

    print()
    print("Consolidating datasets...")

    # Start with new registrations as base
    consolidated = new_reg.copy()

    # Merge COE prices
    consolidated = pd.merge(consolidated, coe_prices, on='month', how='left')

    # Merge electricity tariff
    consolidated = pd.merge(consolidated, elec_tariff, on='month', how='left')

    # Map incentives to months
    all_months = sorted(consolidated['month'].unique())
    incentives_monthly = map_incentives_to_months(incentives, all_months)
    consolidated = pd.merge(consolidated, incentives_monthly, on='month', how='left')

    # Sort by month
    consolidated = consolidated.sort_values('month').reset_index(drop=True)

    # Add time features
    consolidated = add_time_features(consolidated)

    # Add lag features for the primary target
    consolidated = add_lag_features(consolidated, 'ev_new_reg')

    # Create policy dummy variables
    consolidated['eeai_active'] = consolidated['scheme_name'].str.contains('EEAI', na=False).astype(int)
    consolidated['enhanced_ves'] = consolidated['scheme_name'].str.contains('Enhanced', na=False).astype(int)
    consolidated['post_2021'] = (consolidated['year'] >= 2021).astype(int)  # Major policy shift
    consolidated['post_2023'] = (consolidated['year'] >= 2023).astype(int)  # Data quality improvement

    # Reorder columns for clarity
    column_order = [
        # Time identifiers
        'month', 'year', 'month_num', 'quarter', 'time_index',

        # Primary target variables (EV demand)
        'ev_new_reg', 'phev_new_reg', 'total_plugin_new_reg',

        # Other vehicle registrations
        'hybrid_new_reg', 'total_electrified_new_reg',
        'petrol_new_reg', 'diesel_new_reg', 'total_ice_new_reg',
        'others_new_reg', 'total_new_reg',

        # Market share metrics
        'ev_share_pct', 'plugin_share_pct', 'electrified_share_pct', 'ice_share_pct',

        # Cumulative stock (proxy)
        'ev_cumulative', 'plugin_cumulative', 'electrified_cumulative',

        # Top EV brands
        'ev_tesla', 'ev_byd', 'ev_mercedes_benz', 'ev_bmw',
        'ev_hyundai', 'ev_kia', 'ev_volvo', 'ev_audi',

        # COE prices
        'coe_cat_a', 'coe_cat_b', 'coe_cat_c', 'coe_cat_d', 'coe_cat_e',
        'quota_cat_a', 'quota_cat_b', 'quota_cars_total',

        # Electricity tariff
        'electricity_tariff',

        # EV incentives
        'scheme_name', 'ev_rebate_max', 'ves_a1_rebate', 'arf_floor', 'road_tax_rebate_pct',

        # Policy dummies
        'eeai_active', 'enhanced_ves', 'post_2021', 'post_2023',

        # Seasonal dummies
        'is_q4', 'is_jan', 'is_feb',

        # Lag features
        'ev_new_reg_lag1', 'ev_new_reg_lag2', 'ev_new_reg_lag3',
        'ev_new_reg_lag6', 'ev_new_reg_lag12',
        'ev_new_reg_ma3', 'ev_new_reg_ma6', 'ev_new_reg_ma12',
        'ev_new_reg_yoy_growth', 'ev_new_reg_mom_growth',
    ]

    # Only include columns that exist
    final_columns = [col for col in column_order if col in consolidated.columns]
    # Add any remaining columns
    remaining_cols = [col for col in consolidated.columns if col not in final_columns]
    final_columns.extend(remaining_cols)

    consolidated = consolidated[final_columns]

    # Save consolidated dataset
    output_path = OUTPUT_DIR / "ev_demand_consolidated.csv"
    consolidated.to_csv(output_path, index=False)

    print()
    print("=" * 60)
    print("CONSOLIDATION COMPLETE")
    print("=" * 60)
    print(f"Output file: {output_path}")
    print(f"Total records: {len(consolidated)}")
    print(f"Date range: {consolidated['month'].min()} to {consolidated['month'].max()}")
    print(f"Columns: {len(consolidated.columns)}")
    print()

    # Summary statistics
    print("Key EV Metrics Summary:")
    print("-" * 40)

    recent = consolidated[consolidated['month'] >= '2023-01'].copy()
    if len(recent) > 0:
        print(f"EV New Registrations (2023+):")
        print(f"  Mean: {recent['ev_new_reg'].mean():.0f}/month")
        print(f"  Max: {recent['ev_new_reg'].max():.0f}")
        print(f"  Latest ({recent['month'].iloc[-1]}): {recent['ev_new_reg'].iloc[-1]:.0f}")
        print(f"  Latest EV Share: {recent['ev_share_pct'].iloc[-1]:.1f}%")
        print(f"  Latest Plugin Share: {recent['plugin_share_pct'].iloc[-1]:.1f}%")

    print()
    print("Recommended for Train/Test Split:")
    print(f"  Total months: {len(consolidated)}")
    print(f"  Training: {consolidated['month'].min()} to 2024-11 ({len(consolidated[consolidated['month'] <= '2024-11'])} months)")
    print(f"  Test: 2024-12 to {consolidated['month'].max()} (last 6 months)")

    # Save column descriptions
    save_column_descriptions(OUTPUT_DIR)

    return consolidated


def save_column_descriptions(output_dir):
    """Save column descriptions to a text file"""
    column_desc = """
EV Demand Consolidated Dataset - Column Descriptions (v2)
=========================================================
Primary Dataset: NewRegistrationofCarsbyMake.csv

TIME VARIABLES:
- month: Year-Month in YYYY-MM format
- year: Year extracted from month
- month_num: Month number (1-12)
- quarter: Quarter (1-4)
- time_index: Sequential index from 0

PRIMARY TARGET VARIABLES (for Demand Forecasting):
- ev_new_reg: New pure electric vehicle (BEV) registrations
- phev_new_reg: New plug-in hybrid (PHEV) registrations
- total_plugin_new_reg: BEV + PHEV new registrations

OTHER VEHICLE REGISTRATIONS:
- hybrid_new_reg: New hybrid (HEV) registrations
- total_electrified_new_reg: All electric powertrains (BEV + PHEV + HEV)
- petrol_new_reg: New petrol car registrations
- diesel_new_reg: New diesel car registrations
- total_ice_new_reg: Total ICE (petrol + diesel)
- others_new_reg: "Others" category (pre-2023 includes some hybrids/EVs)
- total_new_reg: Total new car registrations

MARKET SHARE METRICS:
- ev_share_pct: BEV share of new registrations (%)
- plugin_share_pct: Plugin (BEV+PHEV) share (%)
- electrified_share_pct: All electrified share (%)
- ice_share_pct: ICE share (%)

CUMULATIVE STOCK (Proxy - no deregistration data):
- ev_cumulative: Cumulative BEV registrations since 2016
- plugin_cumulative: Cumulative plugin registrations
- electrified_cumulative: Cumulative electrified registrations

TOP EV BRAND REGISTRATIONS:
- ev_tesla, ev_byd, ev_mercedes_benz, ev_bmw, ev_hyundai, ev_kia, ev_volvo, ev_audi

COE PRICES (Key Predictors):
- coe_cat_a: COE Category A price (cars <=1600cc/97kW) - most EVs
- coe_cat_b: COE Category B price (cars >1600cc/97kW) - premium EVs
- coe_cat_e: COE Category E price (open category)
- quota_cat_a/b: Monthly COE quota for categories A/B
- quota_cars_total: Total car quota (A + B)

ELECTRICITY TARIFF:
- electricity_tariff: Domestic electricity rate (cents/kWh)

EV INCENTIVES:
- scheme_name: Active incentive scheme name
- ev_rebate_max: Maximum EV rebate available (VES + EEAI)
- ves_a1_rebate: VES Band A1 rebate amount
- arf_floor: Minimum ARF for EVs
- road_tax_rebate_pct: Road tax rebate percentage

POLICY DUMMY VARIABLES:
- eeai_active: 1 if EEAI scheme active
- enhanced_ves: 1 if Enhanced VES active
- post_2021: 1 if year >= 2021 (major policy shift)
- post_2023: 1 if year >= 2023 (data quality improvement)

SEASONAL DUMMIES:
- is_q4: 1 if Q4 (often higher sales)
- is_jan: 1 if January (CNY period, lower sales)
- is_feb: 1 if February (CNY period, lower sales)

LAG FEATURES (for ev_new_reg):
- ev_new_reg_lag1/2/3/6/12: Lagged values
- ev_new_reg_ma3/6/12: Moving averages
- ev_new_reg_yoy_growth: Year-over-year growth %
- ev_new_reg_mom_growth: Month-over-month growth %

DATA QUALITY NOTES:
1. "Others" category (2016-2022): Contains some hybrids and EVs not properly categorized
2. From 2023+: Electric and Petrol-Electric are properly categorized
3. Cumulative stock is approximate (no deregistration data)
4. For best model accuracy, focus on 2020+ data or use post_2023 dummy

RECOMMENDED TARGET VARIABLES:
1. ev_new_reg - For BEV demand forecasting
2. total_plugin_new_reg - For total plug-in demand (BEV + PHEV)
3. ev_share_pct - For market penetration forecasting
"""

    with open(output_dir / "ev_demand_consolidated_columns.txt", 'w') as f:
        f.write(column_desc)

    print("Column descriptions saved to: ev_demand_consolidated_columns.txt")


if __name__ == "__main__":
    df = main()

    # Display sample data
    print("\nSample of consolidated data (last 10 rows):")
    display_cols = ['month', 'ev_new_reg', 'total_plugin_new_reg', 'ev_share_pct',
                    'coe_cat_a', 'ev_rebate_max', 'eeai_active']
    print(df[display_cols].tail(10).to_string())
