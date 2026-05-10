import pandas as pd
import numpy as np

def calculate_internal_resistance(trip_df: pd.DataFrame) -> tuple[float | None, float | None]:
    """
    Calculates the internal resistance from a trip's time-series data.
    Finds the largest voltage drop associated with a significant current change.
    """
    if trip_df.empty or len(trip_df) < 2:
        return None, None

    # Calculate differences
    trip_df['voltage_diff'] = trip_df['voltage_v'].diff()
    trip_df['current_diff'] = trip_df['current_a'].diff()

    # Filter for significant discharge events (current increase)
    discharge_events = trip_df[(trip_df['current_diff'] < -1) & (trip_df['voltage_diff'] < 0)].copy()

    if discharge_events.empty:
        return None, None

    # Calculate resistance for these events (R = dV/dI)
    discharge_events['resistance'] = discharge_events['voltage_diff'] / discharge_events['current_diff']
    
    # Filter out unrealistic resistance values (e.g., > 1 Ohm or < 0)
    realistic_resistance = discharge_events[(discharge_events['resistance'] > 0) & (discharge_events['resistance'] < 1)]

    if realistic_resistance.empty:
        return None, None
        
    # Get the median resistance and the SoC at that point
    median_ir = realistic_resistance['resistance'].median()
    
    # Take the median SoC of the valid resistance events (more robust than matching the exact float value)
    soc_at_measurement = realistic_resistance['soc_percent'].median()

    return median_ir, soc_at_measurement


def calculate_trip_stress_score(trip_df: pd.DataFrame) -> float:
    """
    Calculates a 'stress' score for a trip based on current and temperature.
    Higher scores indicate more stressful conditions for the battery.
    """
    if trip_df.empty:
        return 0.0

    # Normalize features to a 0-1 scale for scoring
    # C-rate: Use current as a proxy. Assume 60Ah battery -> 1C = 60A.
    # We'll use absolute current for stress calculation.
    c_rate_stress = (trip_df['current_a'].abs() / 60).clip(0, 5) / 5 # Clip at 5C and normalize

    # Temperature stress: Assume optimal is 25C, stress increases away from it.
    temp_stress = (abs(trip_df['temp_battery_c'].fillna(25) - 25) / 25).clip(0, 1) # Normalize deviation from 25C

    # Combine scores - Use Non-Linear Interaction (Critique 3)
    # Battery degradation is non-linear. High current at high temperature is worse than the sum of parts.
    # We use a multiplicative interaction term: Stress = A + B + (A * B)
    # A = c_rate_stress, B = temp_stress
    stress_score = (c_rate_stress + temp_stress + (c_rate_stress * temp_stress)).mean()

    return stress_score * 100 # Scale to a more intuitive 0-100 range


def calculate_features_from_timeseries(trip_df: pd.DataFrame) -> dict:
    """
    Orchestrates the calculation of all engineered features for a single trip.
    """
    features = {}

    # --- 1. Internal Resistance Calculation ---
    ir, soc = calculate_internal_resistance(trip_df.copy())
    features['internal_resistance_ohm'] = ir
    features['soc_at_ir_measurement'] = soc

    # --- 2. Summary-like features calculated from time-series ---
    # Add a time column in seconds from the start
    if not trip_df.empty:
        # Create a time column in seconds from the start, assuming 0.1s intervals
        trip_df['time_s'] = trip_df.index * 0.1
        features['duration_s'] = trip_df['time_s'].iloc[-1] - trip_df['time_s'].iloc[0]

    if not trip_df.empty:
        features['start_soc'] = trip_df['soc_percent'].iloc[0]
        features['end_soc'] = trip_df['soc_percent'].iloc[-1]

        # Calculate auxiliary energy consumption first
        aux_power_w = 0
        if 'aircon_power_kw' in trip_df.columns:
            aux_power_w += trip_df['aircon_power_kw'].fillna(0).mean() * 1000
        if 'heating_power_kw' in trip_df.columns:
            aux_power_w += trip_df['heating_power_kw'].fillna(0).mean() * 1000
        features['aux_energy_wh'] = (aux_power_w * features.get('duration_s', 0)) / 3600

        # Calculate energy from power over time (assuming 0.1s intervals)
        power_w = trip_df['voltage_v'] * trip_df['current_a']
        energy_ws = power_w * 0.1 # Joules
        energy_wh = energy_ws / 3600
        
        # Split into propulsion and regeneration
        features['drive_propulsion_energy_wh'] = abs(energy_wh[energy_wh < 0].sum())
        features['drive_regen_energy_wh'] = energy_wh[energy_wh > 0].sum()

        # Now, calculate Net Energy using the pre-calculated aux energy
        features['net_energy_wh'] = features['drive_propulsion_energy_wh'] + features['aux_energy_wh'] - features['drive_regen_energy_wh']

        # Calculate other summary stats if speed is available
        if 'speed_kmh' in trip_df.columns:
            features['distance_km'] = (trip_df['speed_kmh'] * (0.1 / 3600)).sum()
            features['avg_speed_kmh'] = trip_df['speed_kmh'].mean()
            # More accurate aggressiveness score
            features['aggressiveness_score'] = trip_df['speed_kmh'].diff().abs().mean()
        else:
            # Fallback if speed is not available
            features['distance_km'] = 0
            features['avg_speed_kmh'] = 0
            features['aggressiveness_score'] = trip_df['current_a'].diff().std()

        
        # Average Temperature
        if 'temp_battery_c' in trip_df.columns:
            features['avg_temp_battery_c'] = trip_df['temp_battery_c'].mean()
        else:
            features['avg_temp_battery_c'] = None

        # --- 3. Advanced Driving Behavior and Condition Features ---
        features['trip_stress_score'] = calculate_trip_stress_score(trip_df)

        # Efficiency calculation (Wh per km)
        if features.get('distance_km', 0) > 0.1: # Avoid division by zero for very short trips
            features['total_efficiency_wh_km'] = features['net_energy_wh'] / features['distance_km']
            features['drive_efficiency_wh_km'] = features['drive_propulsion_energy_wh'] / features['distance_km']
        else:
            features['total_efficiency_wh_km'] = 0
            features['drive_efficiency_wh_km'] = 0
            
    return features
