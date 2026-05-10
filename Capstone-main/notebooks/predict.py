import pandas as pd
from pathlib import Path
import joblib
from feature_engineering import calculate_features_from_timeseries
from utils import load_trip_timeseries
import numpy as np

def predict_soh_for_trip(trip_filepath: Path, model_path: Path, current_odometer_km: float, cumulative_stress: float, cumulative_throughput: float, trip_sequence_num: int) -> float | None:
    """
    Predicts the State of Health (SOH) for a single new trip file.
    Requires cumulative vehicle stats (odometer, history) to be passed in.

    Args:
        trip_filepath: Path to the new raw trip CSV file.
        model_path: Path to the saved 'soh_model.joblib' file.
        current_odometer_km: The vehicle's total distance traveled.
        cumulative_stress: The vehicle's total historical stress score.
        cumulative_throughput: The vehicle's total energy throughput (kWh).
        trip_sequence_num: The sequential number of the trip (proxy for calendar age).

    Returns:
        The predicted SOH (in kWh), or None if prediction fails.
    """
    if not model_path.exists():
        print(f"❌ ERROR: Model file not found at {model_path}")
        return None

    # --- 1. Load Model and Feature List ---
    model_data = joblib.load(model_path)
    model = model_data['model']
    expected_features = model_data['features']
    print(f"✅ Model loaded. Expecting {len(expected_features)} features: {expected_features}")

    # --- 2. Load and Engineer Features for the New Trip ---
    print(f"\n--- Processing new trip: {trip_filepath.name} ---")
    trip_df = load_trip_timeseries(trip_filepath)
    if trip_df is None or trip_df.empty:
        print("❌ ERROR: Could not load or process trip data.")
        return None

    # Use our unified function to calculate all necessary features from the raw trip data.
    trip_features = calculate_features_from_timeseries(trip_df)
    
    # Inject the cumulative features (simulating reading from vehicle history database)
    trip_features['cumulative_distance_km'] = current_odometer_km
    trip_features['cumulative_stress_score'] = cumulative_stress
    trip_features['cumulative_energy_throughput_kwh'] = cumulative_throughput
    trip_features['trip_sequence_num'] = trip_sequence_num

    # --- 3. Prepare DataFrame for Prediction ---
    # Create a single-row DataFrame and ensure columns match the model's expectations
    try:
        prediction_df = pd.DataFrame([trip_features])
        prediction_df = prediction_df[expected_features]
    except KeyError as e:
        print(f"❌ ERROR: A required feature is missing from the calculation: {e}")
        return None

    # --- 4. Predict ---
    predicted_soh = model.predict(prediction_df)[0]
    
    print(f"\n--- Prediction Results ---")
    print(f"✅ Predicted Current Full Capacity: {predicted_soh:.4f} kWh")

    # --- 5. Convert to Formal SOH Percentage ---
    # The original total capacity of the 60Ah BMW i3 battery is approx. 22 kWh.
    NOMINAL_CAPACITY_KWH = 22.0
    soh_percentage = (predicted_soh / NOMINAL_CAPACITY_KWH) * 100
    print(f"✅ Predicted State of Health (SOH): {soh_percentage:.2f}%")

    return predicted_soh, soh_percentage

if __name__ == '__main__':
    base_path = Path(__file__).parent.parent.resolve()
    # Use TripB38 as an example of a new, unseen trip
    new_trip_file = base_path / 'data' / 'bmw_i3' / 'Measurement_Data' / 'catB' / 'TripB25.csv'
    model_file = base_path / 'data' / 'pipeline' / 'soh_model.joblib'
    
    # Example values for cumulative stats (in a real app, these come from a DB)
    example_odometer = 524.97
    example_stress = 342.59
    example_throughput = 85.0 # estimated
    example_trip_seq = 25
    predict_soh_for_trip(new_trip_file, model_file, example_odometer, example_stress, example_throughput, example_trip_seq)