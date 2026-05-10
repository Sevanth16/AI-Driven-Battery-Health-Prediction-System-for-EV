# Battery Health Predictor 🚗🔋

A real-time system for predicting State of Health (SoH) and Remaining Useful Life (RUL) of EV batteries using BMW i3 and NASA datasets. Originally designed as a hybrid simulation-augmented system, it evolved into a pure data-centric solution.

## Features
- Real-world + lab-based battery data ingestion
- Physics-aware ML model (Gradient Boosting) for SoH prediction
- "Filter, Fill, Smooth" data preprocessing pipeline
- Dashboard for monitoring battery health

## Folder Structure
- `/data`: Raw datasets
- `/notebooks`: Dashboards, exploratory analysis, and model training

## Getting Started
```bash
pip install -r requirements.txt

# Run the Streamlit Dashboard
streamlit run notebooks/final_dashboard.py