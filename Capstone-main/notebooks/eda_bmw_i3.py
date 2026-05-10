import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def perform_eda(summary_filepath: Path):
    """
    Loads the processed summary data and performs exploratory data analysis.
    """
    if not summary_filepath.exists():
        print(f"❌ ERROR: Summary file not found at {summary_filepath}")
        print("Please ensure you have run the data ingestion notebook first.")
        return

    print(f"--- Loading summary data from: {summary_filepath.name} ---")
    summary_df = pd.read_csv(summary_filepath)

    print("\n--- Performing Exploratory Data Analysis (EDA) ---")
    
    # Set the aesthetic style of the plots
    sns.set_style("whitegrid")
    
    # 1. Distribution of Key Metrics
    print("Generating distribution plots...")
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 2, 1)
    sns.histplot(summary_df['total_efficiency_wh_km'], kde=True, bins=15)
    plt.title('Distribution of Trip Efficiency (Wh/km)')
    plt.xlabel('Total Efficiency (Wh/km)')
    plt.ylabel('Frequency')

    plt.subplot(2, 2, 2)
    sns.histplot(summary_df['avg_temp_battery_c'], kde=True, bins=15)
    plt.title('Distribution of Average Battery Temperature (°C)')
    plt.xlabel('Average Battery Temperature (°C)')
    
    plt.subplot(2, 2, 3)
    sns.histplot(summary_df['distance_km'], kde=True, bins=15)
    plt.title('Distribution of Trip Distances (km)')
    plt.xlabel('Distance (km)')

    plt.subplot(2, 2, 4)
    sns.histplot(summary_df['aggressiveness_score'], kde=True, bins=15)
    plt.title('Distribution of Driving Aggressiveness')
    plt.xlabel('Aggressiveness Score (Std. of Acceleration)')

    plt.tight_layout()
    plt.show()

    # 2. Relationship between Temperature, Aggressiveness, and Efficiency
    print("Generating relationship scatter plot...")
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=summary_df,
        x='avg_temp_battery_c',
        y='total_efficiency_wh_km',
        hue='aggressiveness_score',
        size='distance_km',
        palette='viridis',
        sizes=(20, 200)
    )
    plt.title('Efficiency vs. Battery Temperature')
    plt.xlabel('Average Battery Temperature (°C)')
    plt.ylabel('Total Efficiency (Wh/km) - Lower is Better')
    plt.legend(title='Aggressiveness / Distance', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.axhline(summary_df['total_efficiency_wh_km'].mean(), color='r', linestyle='--', label=f"Mean Eff: {summary_df['total_efficiency_wh_km'].mean():.2f}")
    plt.show()

    # 3. Correlation Heatmap
    print("Generating correlation heatmap...")
    plt.figure(figsize=(12, 8))
    corr_cols = summary_df.select_dtypes(include=np.number).columns
    correlation_matrix = summary_df[corr_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", annot_kws={"size": 7})
    plt.title('Correlation Matrix of Key Trip Metrics')
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    # The script assumes the processed file is in the parent 'data' directory
    processed_file = Path(__file__).parent.parent / 'data' / 'bmw_i3' / 'processed_summary_catB.csv'
    perform_eda(processed_file)