import pandas as pd
from pathlib import Path
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

def train_soh_model(enriched_filepath: Path):
    """
    Trains a Gradient Boosting model to predict battery State of Health (SOH).
    """
    if not enriched_filepath.exists():
        print(f"❌ ERROR: Enriched data file not found at {enriched_filepath}")
        return

    df = pd.read_csv(enriched_filepath)

    df.dropna(subset=['estimated_capacity_kwh'], inplace=True)
    print(f"DataFrame shape after dropping NaNs for target: {df.shape}")

    target = 'estimated_capacity_kwh'

    # --- Feature Selection for Small Dataset ---
    # We use the full set of engineered features that proved effective in the comparison script.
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

    print("\n--- Features selected for training ---")
    print(features)
    print("------------------------------------")

    X = df[features]
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("--- Model Training ---")
    # Using Gradient Boosting as it achieved the highest accuracy (R2 ~0.95)
    # in our model comparison.
    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=3,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Model Performance ---")
    print(f"Mean Absolute Error (MAE): {mae:.4f} kWh")
    print(f"R-squared (R²): {r2:.4f}")
    print("MAE Interpretation: On average, the model's capacity prediction is off by ~{:.2f} Wh.".format(mae*1000))

    model_dir = enriched_filepath.parent.parent / 'pipeline'
    model_dir.mkdir(exist_ok=True)
    joblib.dump({'model': model, 'features': features}, model_dir / 'soh_model.joblib')
    print(f"\n✅ Model and feature list saved to: {model_dir / 'soh_model.joblib'}")

    print("\n--- Data for 'Actual vs. Predicted' Plot ---")
    actual_vs_pred_df = pd.DataFrame({
        'Actual Capacity (kWh)': y_test,
        'Predicted Capacity (kWh)': y_pred
    }).reset_index(drop=True)
    print(actual_vs_pred_df.to_string())

    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, edgecolors='k')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], '--', color='red', lw=2)
    plt.xlabel('Actual Capacity (kWh)')
    plt.ylabel('Predicted Capacity (kWh)')
    plt.title('Model Performance: Actual vs. Predicted Battery Capacity')
    plt.grid(True)
    plt.show()

    if hasattr(model, 'feature_importances_'):
        importance_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).reset_index(drop=True)
        
        print("\n--- Feature Importance ---")
        print(importance_df.to_string())
    else:
        print("\nSkipping feature importance plot.")

if __name__ == "__main__":
    base_path = Path(__file__).parent.parent
    # Point to the correct, fully processed dataset
    enriched_file = (base_path / 'data' / 'bmw_i3' / 'enriched_all_data.csv').resolve()
    train_soh_model(enriched_file)
