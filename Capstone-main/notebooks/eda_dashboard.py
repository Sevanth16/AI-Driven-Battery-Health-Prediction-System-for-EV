import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import io
from sklearn.linear_model import LinearRegression

# --- Page Configuration ---
st.set_page_config(
    page_title="Battery SOH EDA Dashboard",
    page_icon="🔋",
    layout="wide"
)

# --- Data Loading ---
@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    """Loads the enriched data from the specified path."""
    if not path.exists():
        st.error(f"Data file not found at: {path}")
        return None
    df = pd.read_csv(path)
    return df

# --- Plotting Functions ---
def plot_degradation(df: pd.DataFrame):
    """Plots estimated capacity vs. cumulative distance."""
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(data=df, x='cumulative_distance_km', y='estimated_capacity_kwh', alpha=0.7, s=60, ax=ax)
    sns.regplot(data=df, x='cumulative_distance_km', y='estimated_capacity_kwh', scatter=False, color='red', line_kws={'ls':'--'}, ax=ax)
    ax.set_title('Estimated Battery Capacity vs. Cumulative Distance', fontsize=16)
    ax.set_xlabel('Cumulative Distance (km)', fontsize=12)
    ax.set_ylabel('Estimated Full Capacity (kWh)', fontsize=12)
    st.pyplot(fig)
    st.text(df[['cumulative_distance_km', 'estimated_capacity_kwh']].to_string())

def plot_target_distribution(df: pd.DataFrame):
    """Plots the distribution of the target variable."""
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.histplot(df['estimated_capacity_kwh'].dropna(), kde=True, bins=30, ax=ax)
    ax.set_title('Distribution of Estimated Battery Capacity', fontsize=16)
    ax.set_xlabel('Estimated Full Capacity (kWh)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    st.pyplot(fig)
    st.text(df['estimated_capacity_kwh'].dropna().to_string())

def plot_feature_distribution(df: pd.DataFrame, feature: str):
    """Plots the distribution of a selected feature."""
    if feature not in df.columns:
        st.warning(f"Feature '{feature}' not found in DataFrame.")
        return
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.histplot(df[feature].dropna(), kde=True, bins=30, ax=ax)
    ax.set_title(f'Distribution of {feature}', fontsize=16)
    ax.set_xlabel(feature, fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    st.pyplot(fig)
    st.text(df[feature].dropna().to_string())

def plot_correlation_heatmap(df: pd.DataFrame):
    """Plots the correlation heatmap."""
    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(18, 15))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', annot_kws={'size': 8}, ax=ax)
    ax.set_title('Feature Correlation Matrix', fontsize=16)
    st.pyplot(fig)
    st.dataframe(corr_matrix)

def plot_ir_over_time(df: pd.DataFrame):
    """Plots internal resistance vs. cumulative distance."""
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(data=df, x='cumulative_distance_km', y='internal_resistance_ohm', alpha=0.7, ax=ax)
    sns.regplot(data=df, x='cumulative_distance_km', y='internal_resistance_ohm', scatter=False, color='red', line_kws={'ls':'--'}, ax=ax)
    ax.set_title('Internal Resistance vs. Cumulative Distance', fontsize=14)
    ax.set_ylabel('Internal Resistance (Ohm)')
    ax.set_xlabel('Cumulative Distance (km)')
    st.pyplot(fig)
    st.text(df[['cumulative_distance_km', 'internal_resistance_ohm']].to_string())

def plot_residuals(df: pd.DataFrame):
    """Plots residuals of estimated capacity vs. cumulative distance."""
    X_reg = df[['cumulative_distance_km']]
    y_reg = df['estimated_capacity_kwh']

    # Drop NaNs for regression fitting
    valid_indices = X_reg.notna().all(axis=1) & y_reg.notna()
    X_reg = X_reg[valid_indices]
    y_reg = y_reg[valid_indices]

    if X_reg.empty:
        st.warning("Not enough valid data to plot residuals for outlier analysis.")
        return

    lr = LinearRegression()
    lr.fit(X_reg, y_reg)
    predictions = lr.predict(X_reg)
    residuals = y_reg - predictions

    fig, ax = plt.subplots(figsize=(12, 7))
    sns.scatterplot(x=predictions, y=residuals, alpha=0.7, s=60, ax=ax)
    ax.axhline(0, color='red', linestyle='--', lw=2)
    ax.set_title('Residuals of Estimated Capacity vs. Predicted Capacity', fontsize=16)
    ax.set_xlabel('Predicted Capacity (kWh)', fontsize=12)
    ax.set_ylabel('Residual (Actual - Predicted) (kWh)', fontsize=12)
    st.pyplot(fig)
    residual_df = pd.DataFrame({
        'Predicted_Capacity': predictions,
        'Residual': residuals
    })
    st.text(residual_df.to_string())

# --- Main App ---
def main():
    st.title("🔋 Exploratory Data Analysis for Battery State of Health")

    st.markdown("""
    **Objective:** To explore the `enriched_all_data.csv` dataset, understand the relationships between features, and validate the data before model training.
    This dashboard provides an interactive way to visualize the key findings from the EDA process.
    """)

    # Load data
    # Construct a robust, absolute path to the data file
    script_dir = Path(__file__).parent.resolve()
    data_path = script_dir.parent / 'data' / 'bmw_i3' / 'enriched_all_data.csv'
    df = load_data(data_path)

    if df is None:
        return

    # --- 1. Initial Data Inspection ---
    st.header("1. Initial Data Inspection")
    st.markdown("A first look at the dataset's structure, data types, and summary statistics.")
    
    st.subheader("Data Preview")
    st.dataframe(df.head())

    st.subheader("Data Schema")
    buffer = io.StringIO()
    df.info(buf=buffer)
    st.text(buffer.getvalue())

    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().T)

    # --- 2. Target Variable Analysis ---
    st.header("2. Target Variable Analysis: `estimated_capacity_kwh`")
    st.markdown("""
    This is the most important section to validate our target variable. We expect to see capacity decrease as the vehicle is used more.
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Degradation Trend")
        plot_degradation(df)
        st.markdown("""
        **Observation:** The plot shows a clear, albeit noisy, downward trend. As cumulative distance increases, the estimated capacity decreases. This confirms the degradation behavior we expect to model. The noise suggests other factors (temperature, driving style) also play a role.
        """)
    with col2:
        st.subheader("Distribution of Capacity")
        plot_target_distribution(df)
        st.markdown("""
        **Observation:** The capacity values are not perfectly normal, showing several clusters. This is fine for modeling and indicates the data captures a variety of battery health states.
        """)
        
    # --- Outlier Investigation ---
    st.header("3. Outlier and Scattering Investigation")
    st.markdown("""
    You've observed that points are "far away" from the general trend. This section helps us understand that scattering.
    First, we visualize the **residuals** (the difference between actual capacity and what a simple linear trend line would predict). This shows how much each point deviates from the overall degradation pattern.
    Then, we'll look at the specific data for the most extreme outliers.
    """)

    st.subheader("Residual Plot: Understanding the Scattering")
    plot_residuals(df)
    st.markdown("""
    **Interpretation of Residuals:**
    - Points far from the red zero line (either positive or negative) indicate a larger "scattering" or deviation from the linear degradation trend.
    - Positive residuals mean the actual capacity was higher than predicted by the trend.
    - Negative residuals mean the actual capacity was lower than predicted by the trend.
    - A random scatter of points around zero is ideal. Any clear patterns (like a funnel shape or a curve) could indicate that the linear model is not a good fit, or that there's heteroscedasticity (the variance of errors is not constant).
    """)

    # Identify outliers by finding points with the largest residuals from a simple linear regression
    X_reg = df[['cumulative_distance_km']]
    y_reg = df['estimated_capacity_kwh']
    
    # Drop NaNs for regression fitting
    valid_indices = X_reg.notna().all(axis=1) & y_reg.notna()
    X_reg = X_reg[valid_indices]
    y_reg = y_reg[valid_indices]

    if not X_reg.empty:
        lr = LinearRegression()
        lr.fit(X_reg, y_reg)
        predictions = lr.predict(X_reg)
        
        residuals = y_reg - predictions
        
        # Add a slider to let the user choose how many outliers to see
        num_outliers = st.slider("Select number of outlier points to inspect:", min_value=1, max_value=len(df), value=10)
        
        outlier_indices = np.abs(residuals).nlargest(num_outliers).index
        
        st.subheader(f"Top {num_outliers} Outlier Data Points (sorted by deviation from trend)")
        # Display as text for easy copying
        st.text(df.loc[outlier_indices].to_string())
        st.markdown("""
        **How to Interpret:** Look for unusual values in the outlier rows.
        - **High `total_efficiency_wh_km`**: An inefficient trip (e.g., uphill, strong headwind) might consume more energy than expected for the SoC drop, leading to a lower capacity estimate.
        - **Low or Negative `total_efficiency_wh_km`**: A trip with significant downhill sections and high regeneration can lead to an artificially high capacity estimate.
        - **Extreme `avg_temp_battery_c`**: Very cold or hot temperatures can temporarily affect battery performance, skewing the capacity calculation.
        - **Very short `distance_km` or low `soc_delta`**: Capacity estimates from very short trips are often unreliable.
        """)

    # --- 3. Feature Distribution Analysis ---
    st.header("4. Feature Distribution and Outlier Analysis")
    st.markdown("Explore the distributions of key engineered features. This helps us understand their characteristics and spot potential outliers.")
    
    features_to_plot = [
        'internal_resistance_ohm',
        'trip_stress_score',
        'total_efficiency_wh_km',
        'aggressiveness_score',
        'avg_temp_battery_c'
    ]
    selected_feature = st.selectbox("Select a feature to view its distribution:", features_to_plot)
    plot_feature_distribution(df, selected_feature)

    # --- 4. Correlation Analysis ---
    st.header("5. Correlation Analysis")
    st.markdown("Investigating which features are most strongly related to battery capacity degradation.")

    # Calculate correlation matrix
    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr()
    corr_with_target = corr_matrix['estimated_capacity_kwh'].sort_values(ascending=False)

    col3, col4 = st.columns([1, 2])
    with col3:
        st.subheader("Correlation with Target")
        st.dataframe(corr_with_target)
        st.markdown("""
        **Key Insights:**
        - `cumulative_distance_km` and `internal_resistance_ohm` show the strongest negative correlations, making them excellent predictors.
        - `cumulative_stress_score` also has a good negative correlation.
        - This confirms our engineered features are capturing signals related to battery aging.
        """)
    with col4:
        st.subheader("Full Correlation Heatmap")
        plot_correlation_heatmap(df)

    # --- 6. Deeper Dive: Internal Resistance ---
    st.header("6. Deeper Dive: Internal Resistance (IR)")
    st.markdown("""
    Internal Resistance is a key physical indicator of battery health. We expect it to increase as the battery ages. Let's verify this trend against cumulative distance.
    """)
    plot_ir_over_time(df)
    st.markdown("""
    **Observation:** The plot clearly shows an **upward trend** in internal resistance as the cumulative distance increases. This is a fantastic secondary signal of battery aging, reinforcing its value as a predictive feature.
    """)

    # --- 7. EDA Summary ---
    st.header("7. EDA Summary & Next Steps")
    st.markdown("""
    1.  **Target Variable is Viable:** The `estimated_capacity_kwh` shows a clear degradation trend against `cumulative_distance_km`, making it a suitable target for our SOH prediction model.
    
    2.  **Key Predictive Features Identified:** The most promising features for the model are:
        - `cumulative_distance_km` (very strong negative correlation)
        - `internal_resistance_ohm` (strong negative correlation and clear upward trend over time)
        - `cumulative_stress_score` (moderate negative correlation)
    
    3.  **Feature Selection for Modeling:** Based on the high correlation between `cumulative_distance_km` and `cumulative_stress_score`, we might choose to use only `cumulative_distance_km` to avoid multicollinearity in simpler models. However, tree-based models like LightGBM are robust to this, so we can start by including both.
    
    **Next Step:** Proceed to `train_model.py`. We have validated our data and have a good idea of which features will be important.
    """)

if __name__ == "__main__":
    main()