import pandas as pd
from pathlib import Path
import lightgbm as lgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib

def train_soh_model(enriched_filepath: Path):
    """
    Trains a LightGBM model to predict battery State of Health (SOH).
    """
    if not enriched_filepath.exists():
        print(f"❌ ERROR: Enriched data file not found at {enriched_filepath}")
        return

    df = pd.read_csv(enriched_filepath)

    df.dropna(subset=['estimated_capacity_kwh'], inplace=True)
    print(f"DataFrame shape after dropping NaNs for target: {df.shape}")

    target = 'estimated_capacity_kwh'

    features_to_exclude = [
        'trip_id', 'vehicle_id',
        'start_time', 'end_time',
        'duration_min', 'distance_km', 'avg_speed_kmh',
        target,
        'estimated_capacity_wh',
        'total_discharged_wh',
        'total_energy_wh', 'drive_propulsion_energy_wh', 'aux_energy_wh', 'soc_delta', 'total_efficiency_wh_km',
        'avg_temp_battery_c', 'internal_resistance_mohms', 'ir_temp_interaction',
        'std_temp_battery_c', 'max_current_a', 'trip_number',
        'capacity_ah', 'soh_ah'
    ]
    
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    features = [col for col in numeric_cols if col not in features_to_exclude]

    print("\n--- Features selected for training ---")
    print(features)
    print("------------------------------------")

    assert all(item not in features for item in features_to_exclude), "Data leakage detected! Excluded feature found in training features."
    
    if not features:
        print("❌ ERROR: No features selected for training.")
        raise ValueError("No features available for training after exclusion.")
    
    X = df[features]
    y = df[target]

    assert X.isnull().sum().sum() == 0, "Found unexpected NaN values in features. Please run feature_engineering.py again."

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("--- Hyperparameter Tuning and Model Training ---")
    
    param_grid = {
        'n_estimators': [50, 100, 150],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [7, 15, 31],
        'max_depth': [-1, 5, 10],
        'min_child_samples': [1, 5]
    }

    lgbm = lgb.LGBMRegressor(random_state=42)

    grid_search = GridSearchCV(estimator=lgbm, param_grid=param_grid, cv=3, scoring='neg_mean_absolute_error', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)

    model = grid_search.best_estimator_
    print(f"\nBest Hyperparameters found: {grid_search.best_params_}")
    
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

    if hasattr(model, 'feature_importances_') and model.feature_importances_.sum() > 0:
        gain_importances = model.booster_.feature_importance(importance_type='gain')
        importance_df = pd.DataFrame({
            'Feature': model.feature_name_,
            'Importance (Gain)': gain_importances
        }).sort_values(by='Importance (Gain)', ascending=False).reset_index(drop=True)
        
        print("\n--- Data for 'Feature Importance' Plot (Gain) ---")
        print(importance_df.to_string())

        plt.figure(figsize=(10, 8))
        lgb.plot_importance(model, importance_type='gain', max_num_features=15, title='Feature Importance (Gain)')
        plt.tight_layout()
        plt.show()
    else:
        print("\nSkipping feature importance plot: Model has no feature importances.")

if __name__ == "__main__":
    base_path = Path(__file__).parent.parent
    enriched_file = base_path / 'data' / 'bmw_i3' / 'enriched_summary_catB.csv'
    train_soh_model(enriched_file)
