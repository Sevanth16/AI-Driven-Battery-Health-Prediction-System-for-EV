import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from pathlib import Path
import random

def validate_on_holdout(data_path: Path):
    print("--- Validation on 'Unseen' Data (Hold-Out Test) ---")
    
    if not data_path.exists():
        print(f"❌ ERROR: Data file not found at {data_path}")
        return

    df = pd.read_csv(data_path)
    df.dropna(subset=['estimated_capacity_kwh'], inplace=True)
    
    # Features (Best Model Configuration)
    features = [
        'cumulative_distance_km', 
        'cumulative_stress_score', 
        'internal_resistance_ohm', 
        'trip_stress_score', 
        'total_efficiency_wh_km',
        'avg_temp_battery_c',
        'soc_at_ir_measurement',
        'cumulative_energy_throughput_kwh',
        'trip_sequence_num'
    ]
    target = 'estimated_capacity_kwh'
    
    # Select 5 random trips to "hide" from the model
    random.seed(42) # Fixed seed for reproducibility
    holdout_indices = random.sample(list(df.index), 5)
    
    train_df = df.drop(holdout_indices)
    test_df = df.loc[holdout_indices].sort_values('cumulative_distance_km')
    
    print(f"Training on {len(train_df)} trips.")
    print(f"Testing on {len(test_df)} 'unseen' trips (Indices: {holdout_indices}).")
    
    # Train
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(train_df[features], train_df[target])
    
    # Predict
    predictions = model.predict(test_df[features])
    
    # Show Results
    # Include physical features to verify the "why" behind the prediction
    cols_to_show = ['trip_sequence_num', 'cumulative_distance_km', 'internal_resistance_ohm', 'cumulative_energy_throughput_kwh', target]
    results = test_df[cols_to_show].copy()
    results['Predicted'] = predictions
    results['Error'] = results[target] - results['Predicted']
    results['Error %'] = (results['Error'].abs() / results[target]) * 100
    
    print("\n--- Results on Unseen Data ---")
    print(results.to_string(index=False, float_format="%.4f"))
    
    mae = mean_absolute_error(test_df[target], predictions)
    print(f"\nMean Absolute Error on Hold-Out Set: {mae:.4f} kWh")

    print("\n--- 🔍 How to Verify Physical Legitimacy ---")
    print("1. CHECK ACCURACY: Look at 'Error %'. If it is low (e.g., < 2%), the model works on new data.")
    print("2. CHECK PHYSICS: Compare the rows in the table above.")
    print("   -> Find a trip with HIGHER 'internal_resistance_ohm'.")
    print("   -> Does it have a LOWER 'Predicted' capacity?")
    print("   -> If YES, the model is physically valid (it knows that High Resistance = Bad Health).")

if __name__ == "__main__":
    base_path = Path(__file__).resolve().parent.parent
    data_file = base_path / 'data' / 'bmw_i3' / 'enriched_all_data.csv'
    validate_on_holdout(data_file)