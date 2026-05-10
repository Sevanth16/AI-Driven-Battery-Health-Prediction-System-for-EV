import streamlit as st
import pandas as pd
from pathlib import Path
import random
import streamlit.components.v1 as components

# Page Config
st.set_page_config(page_title="BMS Live Monitor", page_icon="⚡", layout="wide")

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'bmw_i3' / 'enriched_all_data.csv'

# Load Data
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        st.error(f"Data not found at {DATA_PATH}")
        return None
    return pd.read_csv(DATA_PATH)

def calculate_rul(current_soh, current_odo):
    # Smart RUL: Weighted average of actual vs. nominal degradation
    # Nominal: Lose 30% (100->70) over 200,000 km
    nominal_degradation_per_km = 30.0 / 200000.0
    
    # Actual degradation rate
    if current_odo > 1000:
        actual_degradation_per_km = (100 - current_soh) / current_odo
        # If actual is negative (impossible) or zero, use nominal
        if actual_degradation_per_km <= 0: actual_degradation_per_km = nominal_degradation_per_km
    else:
        actual_degradation_per_km = nominal_degradation_per_km
    
    # Weighting: Trust actual more as mileage increases
    # At 0km: 100% Nominal. At 50,000km: 100% Actual.
    weight_actual = min(1.0, current_odo / 50000.0)
    final_degradation_rate = (actual_degradation_per_km * weight_actual) + (nominal_degradation_per_km * (1.0 - weight_actual))
    
    remaining_soh = max(0, current_soh - 70.0)
    rul_km = remaining_soh / final_degradation_rate
    return rul_km

def calculate_driving_score(efficiency, stress):
    # Score: 100 if eff <= 120, 0 if eff >= 220
    eff_score = max(0, min(100, 100 - ((efficiency - 120) / 100 * 100)))
    stress_score_inv = max(0, min(100, 100 - stress))
    return (eff_score * 0.6) + (stress_score_inv * 0.4)

def main():
    # Load Data
    df = load_data()

    if df is None or df.empty:
        st.error("Data not found. Please run the pipeline first.")
        return

    # --- CSS Styling (React-like Design) ---
    st.markdown("""
    <style>
        /* Global Reset */
        .stApp {
            background-color: #f8fafc; /* slate-50 */
        }
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 80rem;
        }
        
        /* Card Styles */
        .dashboard-card {
            background-color: white;
            border-radius: 1.5rem; /* rounded-3xl */
            padding: 1.5rem;
            box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
            margin-bottom: 1.5rem;
        }
        
        /* Typography */
        h1, h2, h3 {
            color: #1e293b; /* slate-800 */
            font-family: sans-serif;
        }
        
        /* Custom Stat Cards */
        .stat-card {
            border-radius: 0.75rem;
            padding: 1rem;
            text-align: center;
        }
        .bg-blue-50 { background-color: #eff6ff; }
        .bg-orange-50 { background-color: #fff7ed; }
        .bg-green-50 { background-color: #f0fdf4; }
        .bg-purple-50 { background-color: #faf5ff; }
        
        .text-blue-600 { color: #2563eb; }
        .text-orange-600 { color: #ea580c; }
        .text-green-600 { color: #16a34a; }
        .text-purple-600 { color: #9333ea; }
        
        /* Progress Bar */
        .progress-bg {
            background-color: #f1f5f9;
            border-radius: 9999px;
            height: 1.5rem;
            overflow: hidden;
            border: 4px solid #e2e8f0;
        }
        .progress-fill {
            height: 100%;
            transition: width 1s ease-in-out;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 0.5rem;
            color: white;
            font-weight: bold;
            font-size: 0.75rem;
        }
        
        /* Button Styling Override */
        .stButton button {
            width: 100%;
            border-radius: 0.75rem;
            font-weight: 600;
        }
    </style>
    """, unsafe_allow_html=True)

    # --- Session State Initialization for Simulation ---
    if 'sim_odo' not in st.session_state:
        latest = df.iloc[-1]
        st.session_state.sim_odo = latest['cumulative_distance_km']
        st.session_state.sim_capacity = latest['estimated_capacity_kwh']
        
        raw_temp = latest['avg_temp_battery_c']
        if raw_temp < 15:
            st.session_state.sim_temp = 25.0
            st.session_state.sim_stress = 50.0 # Reset stress to nominal
        else:
            st.session_state.sim_temp = raw_temp
            st.session_state.sim_stress = latest['trip_stress_score']
            
        st.session_state.sim_ir = latest['internal_resistance_ohm']
        st.session_state.sim_delta_km = latest['distance_km']
        st.session_state.prev_temp = 25.0 # Baseline for initial delta
        
        raw_eff = latest.get('total_efficiency_wh_km', 150)
        st.session_state.sim_eff = 150.0 if raw_eff < 10 else raw_eff
        
        # Initialize cumulative score stats
        if not df.empty:
            hist_eff = df['total_efficiency_wh_km'].clip(lower=120, upper=220)
            hist_stress = df['trip_stress_score'].clip(lower=0, upper=100)
            st.session_state.avg_score = calculate_driving_score(hist_eff.mean(), hist_stress.mean())
            st.session_state.trip_count = len(df)
        else:
            st.session_state.avg_score = 85.0
            st.session_state.trip_count = 0
    
    # Key Metrics Calculation
    current_odo = st.session_state.sim_odo
    nominal_capacity = 27.2 # kWh (BMW i3 94Ah usable capacity)
    current_capacity = st.session_state.sim_capacity
    current_soh = (current_capacity / nominal_capacity) * 100
    
    rul_km = calculate_rul(current_soh, current_odo)
    
    # Hazards
    stress_score = st.session_state.sim_stress
    temp = st.session_state.sim_temp
    eff_val = st.session_state.sim_eff
    
    hazard_status = "All Systems Nominal"
    hazard_color = "#10b981" # green
    hazard_icon = "✅"
    
    if temp > 40:
        hazard_status = "Critical: Overheat Risk"
        hazard_color = "#ef4444" # red
        hazard_icon = "🔥"
    elif temp < 10:
        hazard_status = "Advisory: Low Temp / Regen Limited"
        hazard_color = "#3b82f6" # blue
        hazard_icon = "❄️"
    elif stress_score > 80:
        hazard_status = "Critical: High Stress"
        hazard_color = "#ef4444"
        hazard_icon = "⚠️"
    elif stress_score > 50:
        hazard_status = "Warning: Moderate Load"
        hazard_color = "#f59e0b" # orange
        hazard_icon = "⚡"

    # Determine SOH Colors
    if current_soh > 90:
        soh_color = "#10b981"
        soh_text = "Excellent"
    elif current_soh > 80:
        soh_color = "#f59e0b"
        soh_text = "Good"
    else:
        soh_color = "#ef4444"
        soh_text = "Critical"

    # Determine Temp Colors
    if temp > 35:
        temp_class = "text-orange-600"
        temp_bg = "bg-orange-50"
    elif temp < 10:
        temp_class = "text-blue-600"
        temp_bg = "bg-blue-50"
    else:
        temp_class = "text-green-600"
        temp_bg = "bg-green-50"

    # --- Header ---
    st.markdown("""
    <div style="margin-bottom: 2rem;">
        <h1 style="font-size: 2.5rem; font-weight: 800; margin-bottom: 0.5rem; color: #1e293b;">EV Battery Dashboard</h1>
        <p style="color: #64748b; font-size: 1.1rem;">Real-time health monitoring and predictive analytics</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Main Grid ---
    col_left, col_right = st.columns([2, 1], gap="large")

    with col_left:
        # --- Driving Score Calculation ---
        # Efficiency: 120 (Best) to 200 (Worst)
        trip_score = calculate_driving_score(eff_val, stress_score)
        overall_score = st.session_state.avg_score
        
        def get_grade_props(score):
            if score >= 90: return 'A+', '#10b981'
            elif score >= 80: return 'A', '#10b981'
            elif score >= 70: return 'B', '#3b82f6'
            elif score >= 60: return 'C', '#f59e0b'
            else: return 'D', '#ef4444'
            
        grade_trip, color_trip = get_grade_props(trip_score)
        grade_overall, color_overall = get_grade_props(overall_score)
        
        # For progress bar
        eff_score_pct = max(0, min(100, 100 - ((eff_val - 120) / 100 * 100)))

        # --- 1. Battery SOH Card (The "Hero" Component) ---
        st.markdown(f"""
        <div class="dashboard-card">
            <div style="display: flex; justify-content: space-between; align-items: center; mb-6;">
                <div style="display: flex; align-items: center; gap: 1rem;">
                    <div style="width: 3.5rem; height: 3.5rem; background-color: #dbeafe; border-radius: 1rem; display: flex; align-items: center; justify-content: center;">
                        <span style="font-size: 1.75rem;">🔋</span>
                    </div>
                    <div>
                        <h2 style="font-size: 1.25rem; font-weight: 700; margin: 0;">State of Health</h2>
                        <p style="color: #64748b; font-size: 0.875rem; margin: 0;">Real-time Capacity</p>
                    </div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 3.5rem; font-weight: 800; color: {soh_color}; line-height: 1;">{current_soh:.1f}%</div>
                    <div style="display: inline-block; padding: 0.25rem 0.75rem; background-color: {soh_color}20; color: {soh_color}; border-radius: 9999px; font-size: 0.875rem; font-weight: 600; margin-top: 0.25rem;">{soh_text}</div>
                </div>
            </div>
            
            <div style="margin-bottom: 2rem; margin-top: 1.5rem;">
                <div class="progress-bg">
                    <div class="progress-fill" style="width: {current_soh}%; background-color: {soh_color};">
                        {f"{current_soh:.0f}%" if current_soh > 15 else ""}
                    </div>
                </div>
                <div style="display: flex; justify-content: space-between; margin-top: 0.5rem; font-size: 0.75rem; color: #94a3b8; padding: 0 0.25rem;">
                    <span>0%</span><span>50%</span><span>100%</span>
                </div>
            </div>
            
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem;">
                <div class="stat-card bg-blue-50">
                    <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🛣️</div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: #1e293b;">{current_odo:,.0f}</div>
                    <div style="font-size: 0.75rem; color: #475569;">km Odometer</div>
                </div>
                <div class="stat-card {temp_bg}">
                    <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">🌡️</div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: #1e293b;">{temp:.1f}°</div>
                    <div style="font-size: 0.75rem; color: #475569;">Battery Temp</div>
                </div>
                <div class="stat-card bg-green-50">
                    <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">⏳</div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: #1e293b;">{rul_km:,.0f}</div>
                    <div style="font-size: 0.75rem; color: #475569;">km to 70% Health</div>
                </div>
                <div class="stat-card bg-purple-50">
                    <div style="font-size: 1.5rem; margin-bottom: 0.5rem;">⚡</div>
                    <div style="font-size: 1.5rem; font-weight: 700; color: #1e293b;">{st.session_state.sim_ir:.3f}</div>
                    <div style="font-size: 0.75rem; color: #475569;">Ω Resistance</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # --- 2. Degradation Chart Card ---
        chart_data = df[['cumulative_distance_km', 'estimated_capacity_kwh']].copy()
        
        # Append current simulated state to chart data for visualization
        new_row = pd.DataFrame({
            'cumulative_distance_km': [current_odo],
            'estimated_capacity_kwh': [current_capacity]
        })
        chart_data = pd.concat([chart_data, new_row], ignore_index=True)
        chart_data = chart_data.set_index('cumulative_distance_km')
        
        # Normalize to SOH % for better viewing
        chart_data['SOH %'] = (chart_data['estimated_capacity_kwh'] / nominal_capacity) * 100
        
        # --- Custom HTML/JS Chart (Robust to Python Env Issues) ---
        # Prepare data for JavaScript
        chart_clean = chart_data.dropna()
        
        # Downsample if needed to keep performance high
        if len(chart_clean) > 500:
            chart_clean = chart_clean.iloc[::len(chart_clean)//500]
            
        js_labels = [round(x, 1) for x in chart_clean.index.tolist()]
        js_data = [round(x, 1) for x in chart_clean['SOH %'].tolist()]
        
        # Embed Chart in a styled card container
        html_code = f"""
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <div style="background-color: white; border-radius: 1.5rem; padding: 1.5rem; box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1);">
            <h3 style="color: #1e293b; font-family: sans-serif; font-weight: 700; margin-top: 0;">Degradation Profile</h3>
            <div style="height: 300px; width: 100%;">
                <canvas id="sohChart"></canvas>
            </div>
        </div>
        <script>
            const ctx = document.getElementById('sohChart').getContext('2d');
            new Chart(ctx, {{
                type: 'line',
                data: {{
                    labels: {js_labels},
                    datasets: [{{
                        label: 'SOH %',
                        data: {js_data},
                        borderColor: '#00CC96',
                        backgroundColor: 'rgba(0, 204, 150, 0.1)',
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: true,
                        tension: 0.2
                    }}]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {{ legend: {{ display: false }} }},
                    scales: {{
                        x: {{ display: true, title: {{ display: true, text: 'Odometer (km)' }}, ticks: {{ maxTicksLimit: 6 }} }},
                        y: {{ display: true, title: {{ display: true, text: 'SOH %' }} }}
                    }}
                }}
            }});
        </script>
        """
        components.html(html_code, height=380)

    with col_right:
        # --- 3. Driving Performance Card ---
        st.markdown(f"""
        <div class="dashboard-card">
            <div style="display: flex; gap: 1rem; align-items: center; margin-bottom: 1rem;">
                <div style="width: 3rem; height: 3rem; background-color: #dcfce7; border-radius: 0.75rem; display: flex; align-items: center; justify-content: center; font-size: 1.5rem;">🏆</div>
                <div>
                    <h3 style="font-size: 1.125rem; font-weight: 700; margin: 0;">Driving Score</h3>
                    <p style="color: #64748b; font-size: 0.875rem; margin: 0;">Efficiency & Safety</p>
                </div>
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem;">
                <div style="background-color: #f8fafc; padding: 1rem; border-radius: 0.75rem; text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 600; color: #64748b; margin-bottom: 0.25rem;">LAST TRIP</div>
                    <div style="font-size: 2rem; font-weight: 800; color: {color_trip}; line-height: 1;">{grade_trip}</div>
                    <div style="font-size: 0.875rem; font-weight: 600; color: {color_trip};">{trip_score:.0f}/100</div>
                </div>
                <div style="background-color: #f8fafc; padding: 1rem; border-radius: 0.75rem; text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 600; color: #64748b; margin-bottom: 0.25rem;">OVERALL</div>
                    <div style="font-size: 2rem; font-weight: 800; color: {color_overall}; line-height: 1;">{grade_overall}</div>
                    <div style="font-size: 0.875rem; font-weight: 600; color: {color_overall};">{overall_score:.0f}/100</div>
                </div>
            </div>
            
            <div style="margin-bottom: 0.5rem;">
                <div style="display: flex; justify-content: space-between; font-size: 0.875rem; margin-bottom: 0.25rem;">
                    <span>Current Efficiency</span><span style="font-weight: 600;">{eff_val:.1f} Wh/km</span>
                </div>
                <div style="height: 0.5rem; background-color: #f1f5f9; border-radius: 9999px; overflow: hidden;">
                    <div style="width: {eff_score_pct}%; background-color: #3b82f6; height: 100%;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # --- 4. Alerts Card ---
        st.markdown(f"""
        <div class="dashboard-card">
            <h3 style="font-size: 1.125rem; font-weight: 700; margin-bottom: 1rem; display: flex; align-items: center; gap: 0.5rem;">
                <span>🔔</span> Active Alerts
            </h3>
            
            <div style="background-color: {hazard_color}15; border-left: 4px solid {hazard_color}; padding: 1rem; border-radius: 0.75rem;">
                <div style="display: flex; gap: 0.75rem;">
                    <div style="font-size: 1.5rem;">{hazard_icon}</div>
                    <div>
                        <div style="font-weight: 600; color: #1e293b; margin-bottom: 0.25rem;">System Status</div>
                        <div style="font-size: 0.875rem; color: #475569;">{hazard_status}</div>
                    </div>
                </div>
            </div>
            
            <div style="margin-top: 1.5rem;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span style="font-size: 0.875rem; font-weight: 500; color: #334155;">Stress Level</span>
                    <span style="font-size: 0.875rem; font-weight: 700; color: #1e293b;">{min(stress_score, 100):.0f}/100</span>
                </div>
                <div style="height: 0.5rem; background-color: #f1f5f9; border-radius: 9999px; overflow: hidden;">
                    <div style="height: 100%; width: {min(stress_score, 100)}%; background-color: {hazard_color}; transition: width 0.5s;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # --- 5. Smart Tips ---
        tips = []
        
        # Temperature Context
        if temp < 10:
            tips.append("❄️ <b>Cold Weather:</b> Precondition battery while plugged in to restore range.")
            if stress_score > 60:
                tips.append("⚠️ <b>Cold Stress:</b> Avoid hard acceleration until battery warms up (>15°C).")
        elif temp > 35:
            tips.append("🔥 <b>High Temp:</b> Park in shade or use active cooling if available.")
            if stress_score > 60:
                tips.append("⚠️ <b>Heat Stress:</b> Drive gently to prevent thermal throttling.")

        # Efficiency Context
        if eff_val > 180:
            tips.append("⚡ <b>High Consumption:</b> Switch to 'Eco Pro+' mode and check tire pressure.")
        elif eff_val > 160:
            tips.append("🚗 <b>Efficiency:</b> Reduce highway speed by 10 km/h to gain ~15% range.")
        
        # Driving Style Context
        if stress_score > 80 and not any("Stress" in t for t in tips):
            tips.append("🛑 <b>High Load:</b> Avoid harsh braking and rapid acceleration.")
        elif stress_score > 50 and not any("Stress" in t for t in tips):
            tips.append("📈 <b>Driving Style:</b> Anticipate traffic flow to maintain momentum.")

        if not tips:
            tips.append("🌟 <b>Great Driving:</b> Your driving style is optimizing battery health and range!")
        
        tips_html = "".join([f"<div style='margin-bottom: 0.25rem; font-size: 0.9rem;'>{t}</div>" for t in tips])
        st.markdown(f"""
        <div class="dashboard-card" style="background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%); color: white;">
            <h3 style="font-size: 1.125rem; font-weight: 700; margin-bottom: 0.75rem; color: white;">💡 Smart Tips</h3>
            {tips_html}
        </div>
        """, unsafe_allow_html=True)

        # --- 6. Simulation Controls (Styled) ---
        st.markdown('<div class="dashboard-card">', unsafe_allow_html=True)
        st.markdown('<h3 style="font-size: 1.125rem; font-weight: 700; margin-bottom: 1rem;">🎮 Simulation</h3>', unsafe_allow_html=True)
        
        if st.button("🔄 Simulate Trip (+50km)"):
            # Store previous state for deltas
            st.session_state.prev_temp = st.session_state.sim_temp

            # Update State
            dist_add = 50.0
            st.session_state.sim_odo += dist_add
            st.session_state.sim_delta_km = dist_add
            
            # Simulate Degradation (Randomized for demo)
            drop = random.uniform(0.001, 0.005)
            st.session_state.sim_capacity = max(0, st.session_state.sim_capacity - drop)
            
            # Randomize Hazards
            st.session_state.sim_stress = random.uniform(20, 95)
            st.session_state.sim_temp = random.uniform(15, 35) # Optimal range for demo
            st.session_state.sim_ir = random.uniform(0.12, 0.18)
            st.session_state.sim_eff = 140 + (st.session_state.sim_stress - 50) * 0.5 + random.uniform(-10, 10)
            
            # Update cumulative score
            trip_score = calculate_driving_score(st.session_state.sim_eff, st.session_state.sim_stress)
            current_total = st.session_state.avg_score * st.session_state.trip_count
            st.session_state.trip_count += 1
            st.session_state.avg_score = (current_total + trip_score) / st.session_state.trip_count
            
            st.rerun()
            
        if st.button("Reset Simulation"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()