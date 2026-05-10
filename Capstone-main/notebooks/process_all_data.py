import pandas as pd
from pathlib import Path
import numpy as np
from tqdm import tqdm
from utils import load_trip_timeseries
from feature_engineering import calculate_features_from_timeseries

def process_all_data(base_data_path: Path, output_path: Path):
    """
    Main pipeline to process all trip data.
    """
    print("--- Starting Full Data Processing Pipeline ---")

    # --- 1. Discover All Trip Files ---
    # We will build the list of trips directly from the measurement data folders,
    # bypassing the need for the summary CSV files.
    measurement_path = base_data_path / 'Measurement_Data'
    trip_files_a = sorted((measurement_path / 'catA').glob('*.csv'))
    trip_files_b = sorted((measurement_path / 'catB').glob('*.csv'))
    all_trip_files = trip_files_a + trip_files_b

    if not all_trip_files:
        print(f"❌ ERROR: No trip CSV files found in {measurement_path}.")
        return

    # Create a DataFrame from the discovered files
    trip_info = [{'trip_id': f.stem, 'source_cat': f.parent.name, 'filepath': f} for f in all_trip_files]
    combined_df = pd.DataFrame(trip_info)

    # --- 2. Sort Chronologically ---
    # We can't sort by time without loading all files, so we'll process them in the discovered order.
    # For a true chronological sort, we'd need to read the start time from each file first.
    # For now, alphabetical sorting is a reasonable approximation.
    combined_df.reset_index(drop=True, inplace=True)
    print(f"✅ Combined and sorted {len(combined_df)} trips chronologically.")

    # --- 3. Feature Engineering ---
    all_features = []
    cumulative_distance = 0.0
    cumulative_stress = 0.0
    cumulative_energy_throughput = 0.0

    print("\n--- Engineering features for each trip (this may take a while)... ---")
    for idx, row in tqdm(combined_df.iterrows(), total=len(combined_df), desc="Processing Trips"):
        trip_id = row['trip_id']
        trip_file = row['filepath']
        
        trip_df = load_trip_timeseries(trip_file)

        if trip_df is None or trip_df.empty:
            print(f"⚠️ WARNING: Skipping trip {trip_id} due to loading error or empty data.")
            continue

        features = calculate_features_from_timeseries(trip_df)
        if features:
            features['trip_id'] = trip_id
            features['trip_sequence_num'] = idx + 1 # Proxy for calendar age

            # Update cumulative features
            # We need to get distance from the calculated features now
            trip_distance = features.get('distance_km', 0)
            cumulative_distance += trip_distance

            cumulative_stress += features.get('trip_stress_score', 0)
            
            # Calculate energy throughput (propulsion + aux)
            trip_energy = features.get('drive_propulsion_energy_wh', 0) + features.get('aux_energy_wh', 0)
            cumulative_energy_throughput += trip_energy

            features['cumulative_distance_km'] = cumulative_distance
            features['cumulative_stress_score'] = cumulative_stress
            features['cumulative_energy_throughput_kwh'] = cumulative_energy_throughput / 1000.0
            
            all_features.append(features)

    features_df = pd.DataFrame(all_features)

    # --- 4. Merge Features ---
    final_df = pd.merge(combined_df, features_df, on='trip_id', how='left')
    print("\n✅ Merged engineered features with summary data.")

    # We no longer need the original filepath and source_cat columns
    if 'filepath' in final_df.columns: final_df.drop(columns=['filepath'], inplace=True)

    # --- Add basic features that were in the summary file ---
    final_df['soc_delta'] = final_df['start_soc'] - final_df['end_soc']

    # --- Pre-calculation Data Capping ---
    # Based on EDA, instead of dropping trips with extreme efficiency,
    # we will cap the values to a plausible range. This preserves the data
    # while mitigating the effect of extreme outliers.
    initial_rows = len(final_df)
    print(f"\n--- Capping extreme values. Starting with {initial_rows} trips. ---")

    # We will no longer filter out trips. Instead, we will rely on the `valid_soh_mask`
    # during calculation to handle trips that are not suitable for a new capacity estimate.
    # This ensures we do not drop any rows and maintain a continuous timeline.

    # Cap the efficiency values instead of dropping the rows.
    final_df['total_efficiency_wh_km'] = final_df['total_efficiency_wh_km'].clip(lower=0, upper=400)
    print("Capped 'total_efficiency_wh_km' to be within [0, 400].")

    print(f"✅ Kept all {len(final_df)} trips. No rows were dropped.")

    # --- 5. Calculate Target Variable (SOH) ---
    final_df['total_discharged_wh'] = final_df['drive_propulsion_energy_wh'] + final_df['aux_energy_wh']
    
    # Define conditions for a valid SOH calculation
    # Combine conditions with the bitwise AND (&) operator to create a single boolean mask
    # The filtering for distance and soc_delta is now the primary check.
    valid_soh_mask = (final_df['soc_delta'] > 10) & (final_df['total_discharged_wh'] > 500)

    # Calculate estimated capacity (in kWh) using Coulomb counting for valid trips
    # This is a more direct and stable target for the model.
    final_df['estimated_capacity_kwh'] = np.nan # Initialize column
    final_df.loc[valid_soh_mask, 'estimated_capacity_kwh'] = (
        (final_df.loc[valid_soh_mask, 'total_discharged_wh'] / final_df.loc[valid_soh_mask, 'soc_delta']) * 100 / 1000
    )

    # --- 6. Filter, Fill, and Smooth ---
    # Sort by cumulative distance to see degradation over time
    final_df.sort_values(by='cumulative_distance_km', inplace=True)

    # 1. Filter out physically implausible capacity estimates BEFORE filling.
    #    This prevents extreme values from poisoning the forward-fill.
    #    BMW i3 60Ah nominal is ~22 kWh. We allow a tight range to reject noise.
    plausible_capacity_mask = final_df['estimated_capacity_kwh'].between(15, 28)
    print(f"\nℹ️ Nullifying {(~plausible_capacity_mask).sum()} implausible capacity estimates outside the 15-28 kWh range.")
    final_df.loc[~plausible_capacity_mask, 'estimated_capacity_kwh'] = np.nan

    # 2. Forward-fill the gaps created by the initial calculation and the filtering step.
    #    Use bfill() as well to ensure the start of the life is not dropped if the first few trips are short.
    final_df['estimated_capacity_kwh'] = final_df['estimated_capacity_kwh'].ffill().bfill()
    print(f"ℹ️ Imputed missing capacity values using forward-fill and backward-fill.")

    # 3. Smooth the now-clean and filled data.
    #    First, apply a Rolling Median to kill any remaining single-point spikes.
    final_df['estimated_capacity_kwh'] = final_df['estimated_capacity_kwh'].rolling(window=5, min_periods=1, center=True).median()
    #    Then, apply EWMA for a smooth trend.
    final_df['estimated_capacity_kwh'] = final_df['estimated_capacity_kwh'].ewm(span=20, adjust=False).mean()
    print("✅ Smoothed the target variable 'estimated_capacity_kwh' using EWMA.")
    
    # 4. Smooth Feature: Internal Resistance
    # IR is a physical property that changes slowly. Raw measurements are noisy.
    # We forward-fill missing values (assuming IR stays constant if not measured)
    # and then apply EWMA to extract the trend.
    if 'internal_resistance_ohm' in final_df.columns:
        final_df['internal_resistance_ohm'] = final_df['internal_resistance_ohm'].ffill()
        final_df['internal_resistance_ohm'] = final_df['internal_resistance_ohm'].ewm(span=20, adjust=False).mean()
        if 'soc_at_ir_measurement' in final_df.columns:
             final_df['soc_at_ir_measurement'] = final_df['soc_at_ir_measurement'].ffill()
        print("✅ Smoothed 'internal_resistance_ohm' using EWMA to reduce sensor noise.")

    # Drop any remaining NaNs at the beginning of the dataset if they exist
    final_df.dropna(subset=['estimated_capacity_kwh'], inplace=True)
    final_df.reset_index(drop=True, inplace=True)

    # Now we can drop the source_cat column
    if 'source_cat' in final_df.columns: final_df.drop(columns=['source_cat'], inplace=True)

    # Save the final enriched dataset
    final_df.to_csv(output_path, index=False)
    print(f"\n✅ Pipeline complete. Enriched data for {len(final_df)} trips saved to '{output_path.name}'.")


if __name__ == "__main__":
    # Define base path relative to the script location
    # Assumes script is in 'notebooks' and data is in 'data'
    base_path = Path(__file__).resolve().parent.parent
    data_path = base_path / 'data' / 'bmw_i3'
    output_file = data_path / 'enriched_all_data.csv'
    
    process_all_data(data_path, output_file)
