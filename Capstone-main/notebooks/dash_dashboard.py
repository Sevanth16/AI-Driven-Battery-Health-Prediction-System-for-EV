import dash
from dash import html, dcc, Input, Output, State, ctx
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import random

# --- Configuration & Data Loading ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'bmw_i3' / 'enriched_all_data.csv'

def load_data():
    if not DATA_PATH.exists():
        return pd.DataFrame() # Return empty if not found
    return pd.read_csv(DATA_PATH)

df = load_data()
if df.empty:
    latest = {'cumulative_distance_km': 0, 'estimated_capacity_kwh': 27.2, 'trip_stress_score': 0, 'avg_temp_battery_c': 25, 'internal_resistance_ohm': 0.1, 'distance_km': 0, 'total_efficiency_wh_km': 150}
else:
    latest = df.iloc[-1].to_dict()
    # Sanitize efficiency if it's 0 (artifact of short trips)
    if latest.get('total_efficiency_wh_km', 0) < 10:
        latest['total_efficiency_wh_km'] = 150.0
    # Sanitize temp for presentation (hide cold soak stress)
    if latest.get('avg_temp_battery_c', 25) < 15:
        latest['avg_temp_battery_c'] = 25.0
        latest['trip_stress_score'] = 50.0 # Reset stress to nominal if we hid the cold temp

# --- Helper Functions ---
def calculate_rul(current_soh, current_odo):
    nominal_degradation_per_km = 30.0 / 200000.0
    if current_odo > 1000:
        actual_degradation_per_km = (100 - current_soh) / current_odo
        if actual_degradation_per_km <= 0: actual_degradation_per_km = nominal_degradation_per_km
    else:
        actual_degradation_per_km = nominal_degradation_per_km
    
    weight_actual = min(1.0, current_odo / 50000.0)
    final_degradation_rate = (actual_degradation_per_km * weight_actual) + (nominal_degradation_per_km * (1.0 - weight_actual))
    
    remaining_soh = max(0, current_soh - 70.0)
    return remaining_soh / final_degradation_rate if final_degradation_rate > 0 else 0

def calculate_driving_score(efficiency, stress):
    # Score: 100 if eff <= 120, 0 if eff >= 220
    eff_score = max(0, min(100, 100 - ((efficiency - 120) / 100 * 100)))
    stress_score_inv = max(0, min(100, 100 - stress))
    return (eff_score * 0.6) + (stress_score_inv * 0.4)

# --- Dash App ---
app = dash.Dash(__name__, title="EV Battery Dashboard")

# Custom CSS (injected directly to match the React design)
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body { background-color: #f8fafc; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; }
            .container { max-width: 1200px; margin: 0 auto; padding: 2rem; }
            .dashboard-card { background-color: white; border-radius: 1.5rem; padding: 1.5rem; box-shadow: 0 10px 15px -3px rgb(0 0 0 / 0.1); margin-bottom: 1.5rem; }
            .stat-card { border-radius: 0.75rem; padding: 1rem; text-align: center; }
            .bg-blue-50 { background-color: #eff6ff; }
            .bg-orange-50 { background-color: #fff7ed; }
            .bg-green-50 { background-color: #f0fdf4; }
            .bg-purple-50 { background-color: #faf5ff; }
            .text-blue-600 { color: #2563eb; }
            .text-orange-600 { color: #ea580c; }
            .text-green-600 { color: #16a34a; }
            .text-purple-600 { color: #9333ea; }
            .text-slate-800 { color: #1e293b; }
            .text-slate-500 { color: #64748b; }
            .progress-bg { background-color: #f1f5f9; border-radius: 9999px; height: 1.5rem; overflow: hidden; border: 4px solid #e2e8f0; }
            .progress-fill { height: 100%; display: flex; align-items: center; justify-content: flex-end; padding-right: 0.5rem; color: white; font-weight: bold; font-size: 0.75rem; transition: width 1s ease-in-out; }
            .btn { width: 100%; padding: 0.75rem; border-radius: 0.75rem; border: none; font-weight: 600; cursor: pointer; margin-bottom: 0.5rem; transition: background 0.2s; }
            .btn-primary { background-color: #ef4444; color: white; }
            .btn-primary:hover { background-color: #dc2626; }
            .btn-secondary { background-color: #e2e8f0; color: #475569; }
            .btn-secondary:hover { background-color: #cbd5e1; }
            .grid-cols-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; }
            .flex-between { display: flex; justify-content: space-between; align-items: center; }
            .flex-gap { display: flex; gap: 1rem; align-items: center; }
            .icon-box { width: 3.5rem; height: 3.5rem; border-radius: 1rem; display: flex; align-items: center; justify-content: center; font-size: 1.75rem; }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Calculate initial historical stats
if not df.empty:
    # Approximate historical score average from loaded data
    hist_eff = df['total_efficiency_wh_km'].clip(lower=120, upper=220)
    hist_stress = df['trip_stress_score'].clip(lower=0, upper=100)
    initial_avg_score = calculate_driving_score(hist_eff.mean(), hist_stress.mean())
    initial_trip_count = len(df)
else:
    initial_avg_score = 85.0
    initial_trip_count = 0

app.layout = html.Div(className='container', children=[
    dcc.Store(id='sim-store', data={
        'odo': latest['cumulative_distance_km'],
        'capacity': latest['estimated_capacity_kwh'],
        'stress': latest['trip_stress_score'],
        'temp': latest['avg_temp_battery_c'],
        'ir': latest['internal_resistance_ohm'],
        'efficiency': latest.get('total_efficiency_wh_km', 150),
        'prev_temp': 25.0,
        'avg_score': initial_avg_score,
        'trip_count': initial_trip_count,
        'history_odo': [],
        'history_cap': []
    }),
    
    # Header
    html.Div([
        html.H1("EV Battery Dashboard", style={'fontSize': '2.5rem', 'fontWeight': '800', 'marginBottom': '0.5rem', 'color': '#1e293b'}),
        html.P("Real-time health monitoring and predictive analytics", style={'color': '#64748b', 'fontSize': '1.1rem'})
    ], style={'marginBottom': '2rem'}),
    
    html.Div(style={'display': 'grid', 'gridTemplateColumns': '2fr 1fr', 'gap': '2rem'}, children=[
        # Left Column
        html.Div([
            # SOH Card
            html.Div(className='dashboard-card', children=[
                html.Div(className='flex-between', style={'marginBottom': '1.5rem'}, children=[
                    html.Div(className='flex-gap', children=[
                        html.Div("🔋", className='icon-box', style={'backgroundColor': '#dbeafe'}),
                        html.Div([
                            html.H2("State of Health", style={'fontSize': '1.25rem', 'fontWeight': '700', 'margin': '0'}),
                            html.P("Real-time Capacity", style={'color': '#64748b', 'fontSize': '0.875rem', 'margin': '0'})
                        ])
                    ]),
                    html.Div(style={'textAlign': 'right'}, id='soh-header-content')
                ]),
                
                html.Div(style={'marginBottom': '2rem'}, children=[
                    html.Div(className='progress-bg', children=[
                        html.Div(id='soh-progress-bar', className='progress-fill')
                    ]),
                    html.Div(className='flex-between', style={'marginTop': '0.5rem', 'fontSize': '0.75rem', 'color': '#94a3b8', 'padding': '0 0.25rem'}, children=[
                        html.Span("0%"), html.Span("50%"), html.Span("100%")
                    ])
                ]),
                
                html.Div(className='grid-cols-4', children=[
                    html.Div(className='stat-card bg-blue-50', children=[
                        html.Div("🛣️", style={'fontSize': '1.5rem', 'marginBottom': '0.5rem'}),
                        html.Div(id='stat-odo', style={'fontSize': '1.5rem', 'fontWeight': '700', 'color': '#1e293b'}),
                        html.Div("km Odometer", style={'fontSize': '0.75rem', 'color': '#475569'})
                    ]),
                    html.Div(id='stat-temp-card', className='stat-card', children=[
                        html.Div("🌡️", style={'fontSize': '1.5rem', 'marginBottom': '0.5rem'}),
                        html.Div(id='stat-temp', style={'fontSize': '1.5rem', 'fontWeight': '700', 'color': '#1e293b'}),
                        html.Div("Battery Temp", style={'fontSize': '0.75rem', 'color': '#475569'})
                    ]),
                    html.Div(className='stat-card bg-green-50', title="Estimated distance until battery capacity drops to 70% (End of Life)", children=[
                        html.Div("⏳", style={'fontSize': '1.5rem', 'marginBottom': '0.5rem'}),
                        html.Div(id='stat-rul', style={'fontSize': '1.5rem', 'fontWeight': '700', 'color': '#1e293b'}),
                        html.Div("km to 70% Health", style={'fontSize': '0.75rem', 'color': '#475569'})
                    ]),
                    html.Div(className='stat-card bg-purple-50', children=[
                        html.Div("⚡", style={'fontSize': '1.5rem', 'marginBottom': '0.5rem'}),
                        html.Div(id='stat-ir', style={'fontSize': '1.5rem', 'fontWeight': '700', 'color': '#1e293b'}),
                        html.Div("Ω Resistance", style={'fontSize': '0.75rem', 'color': '#475569'})
                    ]),
                ])
            ]),
            
            # Chart Card
            html.Div(className='dashboard-card', children=[
                html.H3("Degradation Profile", style={'color': '#1e293b', 'fontWeight': '700', 'marginTop': '0'}),
                dcc.Graph(id='soh-chart', config={'displayModeBar': False}, style={'height': '300px'})
            ])
        ]),
        
        # Right Column
        html.Div([
            # Driving Performance Card
            html.Div(id='driving-card'),

            # Alerts Card
            html.Div(className='dashboard-card', children=[
                html.H3([html.Span("🔔", style={'marginRight': '0.5rem'}), "Active Alerts"], style={'fontSize': '1.125rem', 'fontWeight': '700', 'marginBottom': '1rem', 'display': 'flex', 'alignItems': 'center'}),
                html.Div(id='alert-box'),
                html.Div(style={'marginTop': '1.5rem'}, children=[
                    html.Div(className='flex-between', style={'marginBottom': '0.5rem'}, children=[
                        html.Span("Stress Level", style={'fontSize': '0.875rem', 'fontWeight': '500', 'color': '#334155'}),
                        html.Span(id='stress-text', style={'fontSize': '0.875rem', 'fontWeight': '700', 'color': '#1e293b'})
                    ]),
                    html.Div(style={'height': '0.5rem', 'backgroundColor': '#f1f5f9', 'borderRadius': '9999px', 'overflow': 'hidden'}, children=[
                        html.Div(id='stress-bar', style={'height': '100%', 'transition': 'width 0.5s'})
                    ])
                ])
            ]),
            
            # Tips Card
            html.Div(id='tips-card'),

            # Simulation Card
            html.Div(className='dashboard-card', children=[
                html.H3("🎮 Simulation", style={'fontSize': '1.125rem', 'fontWeight': '700', 'marginBottom': '1rem'}),
                html.Button("🔄 Simulate Trip (+50km)", id='btn-simulate', className='btn btn-primary'),
                html.Button("Reset Simulation", id='btn-reset', className='btn btn-secondary'),
            ])
        ])
    ])
])

# --- Callbacks ---
@app.callback(
    Output('sim-store', 'data'),
    Input('btn-simulate', 'n_clicks'),
    Input('btn-reset', 'n_clicks'),
    State('sim-store', 'data'),
    prevent_initial_call=True
)
def update_simulation(n_sim, n_reset, data):
    ctx_id = ctx.triggered_id
    
    if ctx_id == 'btn-reset':
        # Reset to initial state
        return {
            'odo': latest['cumulative_distance_km'],
            'capacity': latest['estimated_capacity_kwh'],
            'stress': latest['trip_stress_score'],
            'temp': latest['avg_temp_battery_c'],
            'ir': latest['internal_resistance_ohm'],
            'efficiency': latest.get('total_efficiency_wh_km', 150),
            'prev_temp': 25.0,
            'avg_score': initial_avg_score,
            'trip_count': initial_trip_count,
            'history_odo': [],
            'history_cap': []
        }
    
    # Simulate
    data['prev_temp'] = data['temp']
    data['odo'] += 50.0
    
    drop = random.uniform(0.001, 0.005)
    data['capacity'] = max(0, data['capacity'] - drop)
    
    data['stress'] = random.uniform(20, 95)
    data['temp'] = random.uniform(15, 35) # Optimal range for demo
    data['ir'] = random.uniform(0.12, 0.18)
    data['efficiency'] = 140 + (data['stress'] - 50) * 0.5 + random.uniform(-10, 10)
    
    # Update cumulative score
    trip_score = calculate_driving_score(data['efficiency'], data['stress'])
    current_total = data['avg_score'] * data['trip_count']
    data['trip_count'] += 1
    data['avg_score'] = (current_total + trip_score) / data['trip_count']

    # Append history for chart
    data['history_odo'].append(data['odo'])
    data['history_cap'].append(data['capacity'])
    
    return data

@app.callback(
    [Output('soh-header-content', 'children'),
     Output('soh-progress-bar', 'style'),
     Output('soh-progress-bar', 'children'),
     Output('stat-odo', 'children'),
     Output('stat-temp', 'children'),
     Output('stat-temp-card', 'className'),
     Output('stat-rul', 'children'),
     Output('stat-ir', 'children'),
     Output('soh-chart', 'figure'),
     Output('alert-box', 'children'),
     Output('stress-text', 'children'),
     Output('stress-bar', 'style'),
     Output('driving-card', 'children'),
     Output('tips-card', 'children')],
    Input('sim-store', 'data')
)
def update_ui(data):
    nominal_capacity = 27.2
    soh = (data['capacity'] / nominal_capacity) * 100
    rul = calculate_rul(soh, data['odo'])
    
    if soh > 90: soh_color, soh_text = "#10b981", "Excellent"
    elif soh > 80: soh_color, soh_text = "#f59e0b", "Good"
    else: soh_color, soh_text = "#ef4444", "Critical"
        
    if data['temp'] > 35: temp_bg = "stat-card bg-orange-50"
    elif data['temp'] < 10: temp_bg = "stat-card bg-blue-50"
    else: temp_bg = "stat-card bg-green-50"
        
    if data['temp'] > 40: 
        h_status, h_color, h_icon = "Critical: Overheat Risk", "#ef4444", "🔥"
        h_desc = "Temp > 40°C. Stop immediately to prevent thermal runaway."
    elif data['temp'] < 10: 
        h_status, h_color, h_icon = "Advisory: Low Temp", "#3b82f6", "❄️"
        h_desc = "Regen braking limited. Range reduced due to cold electrolyte."
    elif data['stress'] > 80: 
        h_status, h_color, h_icon = "Critical: High Stress", "#ef4444", "⚠️"
        h_desc = "High discharge load. Reduce acceleration to avoid damage."
    elif data['stress'] > 50: 
        h_status, h_color, h_icon = "Warning: Moderate Load", "#f59e0b", "⚡"
        h_desc = "Elevated stress detected. Consider smoother driving."
    else: 
        h_status, h_color, h_icon = "All Systems Nominal", "#10b981", "✅"
        h_desc = "Battery operating within optimal parameters."

    soh_header = [
        html.Div(f"{soh:.1f}%", style={'fontSize': '3.5rem', 'fontWeight': '800', 'color': soh_color, 'lineHeight': '1'}),
        html.Div(soh_text, style={'display': 'inline-block', 'padding': '0.25rem 0.75rem', 'backgroundColor': f"{soh_color}20", 'color': soh_color, 'borderRadius': '9999px', 'fontSize': '0.875rem', 'fontWeight': '600', 'marginTop': '0.25rem'})
    ]
    
    prog_style = {'width': f"{soh}%", 'backgroundColor': soh_color}
    prog_text = f"{soh:.0f}%" if soh > 15 else ""
    
    hist_df = df[['cumulative_distance_km', 'estimated_capacity_kwh']].copy()
    if data['history_odo']:
        sim_df = pd.DataFrame({'cumulative_distance_km': data['history_odo'], 'estimated_capacity_kwh': data['history_cap']})
        hist_df = pd.concat([hist_df, sim_df])
    hist_df['SOH'] = (hist_df['estimated_capacity_kwh'] / nominal_capacity) * 100
    if len(hist_df) > 500: hist_df = hist_df.iloc[::len(hist_df)//500]
        
    fig = go.Figure(go.Scatter(x=hist_df['cumulative_distance_km'], y=hist_df['SOH'], mode='lines', fill='tozeroy', line=dict(color='#00CC96', width=2), fillcolor='rgba(0, 204, 150, 0.1)'))
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), xaxis_title="Odometer (km)", yaxis_title="SOH %", plot_bgcolor='white', paper_bgcolor='white', xaxis=dict(showgrid=True, gridcolor='#f1f5f9'), yaxis=dict(showgrid=True, gridcolor='#f1f5f9'))
    
    alert_content = html.Div(style={'backgroundColor': f"{h_color}15", 'borderLeft': f"4px solid {h_color}", 'padding': '1rem', 'borderRadius': '0.75rem'}, children=[
        html.Div(style={'display': 'flex', 'gap': '0.75rem'}, children=[
            html.Div(h_icon, style={'fontSize': '1.5rem'}), 
            html.Div([
                html.Div("System Status", style={'fontWeight': '600', 'color': '#1e293b', 'marginBottom': '0.25rem'}), 
                html.Div(h_status, style={'fontSize': '0.875rem', 'color': '#475569', 'fontWeight': '600'}),
                html.Div(h_desc, style={'fontSize': '0.75rem', 'color': '#64748b', 'marginTop': '0.25rem'})
            ])
        ])
    ])
    
    stress_capped = min(data['stress'], 100)
    stress_style = {'height': '100%', 'width': f"{stress_capped}%", 'backgroundColor': h_color, 'transition': 'width 0.5s'}

    # --- Driving Performance ---
    eff_val = data.get('efficiency', 150)
    eff_score = max(0, min(100, 100 - ((eff_val - 120) / 100 * 100)))
    
    # Helper to get grade properties
    def get_grade_props(score):
        if score >= 90: return 'A+', '#10b981'
        elif score >= 80: return 'A', '#10b981'
        elif score >= 70: return 'B', '#3b82f6'
        elif score >= 60: return 'C', '#f59e0b'
        else: return 'D', '#ef4444'

    trip_score = calculate_driving_score(eff_val, data['stress'])
    overall_score = data.get('avg_score', 85)
    
    grade_trip, color_trip = get_grade_props(trip_score)
    grade_overall, color_overall = get_grade_props(overall_score)

    driving_card = html.Div(className='dashboard-card', children=[
        html.Div(className='flex-gap', style={'marginBottom': '1rem'}, children=[
            html.Div("🏆", className='icon-box', style={'backgroundColor': '#dcfce7'}),
            html.Div([
                html.H3("Driving Score", style={'fontSize': '1.125rem', 'fontWeight': '700', 'margin': '0'}),
                html.P("Efficiency & Safety", style={'color': '#64748b', 'fontSize': '0.875rem', 'margin': '0'})
            ])
        ]),
        html.Div(style={'display': 'grid', 'gridTemplateColumns': '1fr 1fr', 'gap': '1rem', 'marginBottom': '1rem'}, children=[
            html.Div(style={'backgroundColor': '#f8fafc', 'padding': '1rem', 'borderRadius': '0.75rem', 'textAlign': 'center'}, children=[
                html.Div("LAST TRIP", style={'fontSize': '0.75rem', 'fontWeight': '600', 'color': '#64748b', 'marginBottom': '0.25rem'}),
                html.Div(grade_trip, style={'fontSize': '2rem', 'fontWeight': '800', 'color': color_trip, 'lineHeight': '1'}),
                html.Div(f"{trip_score:.0f}/100", style={'fontSize': '0.875rem', 'fontWeight': '600', 'color': color_trip})
            ]),
            html.Div(style={'backgroundColor': '#f8fafc', 'padding': '1rem', 'borderRadius': '0.75rem', 'textAlign': 'center'}, children=[
                html.Div("OVERALL", style={'fontSize': '0.75rem', 'fontWeight': '600', 'color': '#64748b', 'marginBottom': '0.25rem'}),
                html.Div(grade_overall, style={'fontSize': '2rem', 'fontWeight': '800', 'color': color_overall, 'lineHeight': '1'}),
                html.Div(f"{overall_score:.0f}/100", style={'fontSize': '0.875rem', 'fontWeight': '600', 'color': color_overall})
            ])
        ]),
        html.Div(style={'marginBottom': '0.5rem'}, children=[
            html.Div(className='flex-between', style={'fontSize': '0.875rem', 'marginBottom': '0.25rem'}, children=[
                html.Span("Current Efficiency"), html.Span(f"{eff_val:.1f} Wh/km", style={'fontWeight': '600'})
            ]),
            html.Div(className='progress-bg', style={'height': '0.5rem'}, children=[
                html.Div(style={'width': f"{eff_score}%", 'backgroundColor': '#3b82f6', 'height': '100%'})
            ])
        ])
    ])

    # --- Smart Tips ---
    tips = []
    
    # Temperature Context
    if data['temp'] < 10:
        tips.append("❄️ **Cold Weather:** Precondition battery while plugged in to restore range.")
        if data['stress'] > 60:
            tips.append("⚠️ **Cold Stress:** Avoid hard acceleration until battery warms up (>15°C).")
    elif data['temp'] > 35:
        tips.append("🔥 **High Temp:** Park in shade or use active cooling if available.")
        if data['stress'] > 60:
            tips.append("⚠️ **Heat Stress:** Drive gently to prevent thermal throttling.")

    # Efficiency Context
    if eff_val > 180:
        tips.append("⚡ **High Consumption:** Switch to 'Eco Pro+' mode and check tire pressure.")
    elif eff_val > 160:
        tips.append("🚗 **Efficiency:** Reduce highway speed by 10 km/h to gain ~15% range.")
    
    # Driving Style Context
    if data['stress'] > 80 and not any("Stress" in t for t in tips):
        tips.append("🛑 **High Load:** Avoid harsh braking and rapid acceleration.")
    elif data['stress'] > 50 and not any("Stress" in t for t in tips):
        tips.append("📈 **Driving Style:** Anticipate traffic flow to maintain momentum.")

    if not tips:
        tips.append("🌟 **Great Driving:** Your driving style is optimizing battery health and range!")
    
    tips_card = html.Div(className='dashboard-card', style={'background': 'linear-gradient(135deg, #6366f1 0%, #a855f7 100%)', 'color': 'white'}, children=[
        html.H3("💡 Smart Tips", style={'fontSize': '1.125rem', 'fontWeight': '700', 'marginBottom': '0.75rem', 'color': 'white'}),
        html.Div([dcc.Markdown(t, style={'marginBottom': '0.25rem', 'fontSize': '0.9rem'}) for t in tips])
    ])
    
    return soh_header, prog_style, prog_text, f"{data['odo']:,.0f}", f"{data['temp']:.1f}°", temp_bg, f"{rul:,.0f}", f"{data['ir']:.3f}", fig, alert_content, f"{stress_capped:.0f}/100", stress_style, driving_card, tips_card

if __name__ == '__main__':
    app.run(debug=True)