import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

def check_data_compatibility(data_path: Path):
    print(f"--- Checking Data Compatibility for ML Models ---")
    print(f"File: {data_path}")
    
    if not data_path.exists():
        print("❌ File not found. Please run 'process_all_data.py' first to generate the dataset.")
        return

    df = pd.read_csv(data_path)
    print(f"✅ Loaded {len(df)} rows.")

    # 1. Define Features and Target (Must match training script)
    features = [
        'cumulative_distance_km', 
        'cumulative_stress_score', 
        'internal_resistance_ohm', 
        'trip_stress_score', 
        'total_efficiency_wh_km',
        'avg_temp_battery_c',
        'soc_at_ir_measurement',
        'cumulative_energy_throughput_kwh'
    ]
    target = 'estimated_capacity_kwh'
    
    # Check if columns exist
    missing_cols = [c for c in features + [target] if c not in df.columns]
    if missing_cols:
        print(f"❌ Critical Error: Missing columns in dataset: {missing_cols}")
        return

    subset = df[features + [target]]

    # 2. Missing Value Check
    print("\n--- 1. Missing Value Check ---")
    missing = subset.isnull().sum()
    if missing.sum() == 0:
        print("✅ No missing values found. Dataset is clean.")
    else:
        print("⚠️ Missing values detected (ML models like Random Forest may fail):")
        print(missing[missing > 0])
        print("   -> Recommendation: Impute these in the pipeline or drop rows.")

    # 3. Data Type & Infinity Check
    print("\n--- 2. Data Type & Quality Check ---")
    non_numeric = subset.select_dtypes(exclude=['number']).columns
    if len(non_numeric) > 0:
        print(f"❌ Non-numeric columns found: {list(non_numeric)}")
    
    if np.isinf(subset.select_dtypes(include=np.number)).values.sum() > 0:
        print("⚠️ Infinite values detected!")
    else:
        print("✅ No infinite values found.")

    # 4. Correlation Analysis
    print("\n--- 3. Correlation with Target (Pearson) ---")
    corr_matrix = subset.corr()
    target_corr = corr_matrix[target].sort_values(ascending=False)
    print(target_corr)
    
    # --- Text-Based Visualizations for AI Review ---
    print("\n--- [Text-Based Heatmap] Full Correlation Matrix ---")
    print(corr_matrix.round(2).to_string())

    print("\n--- [Text-Based Scatter] Degradation Trend (Binned) ---")
    # Bin cumulative distance to see the trend of Capacity and IR over time
    try:
        df['dist_bin'] = pd.cut(df['cumulative_distance_km'], bins=5)
        trend = df.groupby('dist_bin', observed=False)[[target, 'internal_resistance_ohm']].agg(['mean', 'count'])
        print(trend.to_string())
    except Exception as e:
        print(f"Could not generate text trend: {e}")

    # 5. Visualizations
    plt.figure(figsize=(15, 10))
    
    # Heatmap
    plt.subplot(2, 2, 1)
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
    plt.title("Feature Correlation Matrix")
    
    # Degradation Curve (The most important plot)
    plt.subplot(2, 1, 2)
    plt.scatter(df['cumulative_distance_km'], df[target], alpha=0.6, s=15, c=df['cumulative_stress_score'], cmap='viridis')
    plt.colorbar(label='Cumulative Stress Score')
    plt.title("Battery Degradation Curve (Target vs Distance)")
    plt.xlabel("Cumulative Distance (km)")
    plt.ylabel("Estimated Capacity (kWh)")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    base_path = Path(__file__).resolve().parent.parent
    data_file = base_path / 'data' / 'bmw_i3' / 'enriched_all_data.csv'
    check_data_compatibility(data_file)