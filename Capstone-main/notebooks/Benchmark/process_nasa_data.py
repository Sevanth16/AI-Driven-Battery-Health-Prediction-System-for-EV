import pandas as pd
import numpy as np
from pathlib import Path
import scipy.io

def process_nasa_data(mat_file_path: Path, output_path: Path):
    """
    Adapter script to convert NASA Battery Data (.mat) into the 
    enriched CSV format required by our training pipeline.
    """
    print(f"--- Processing NASA Battery Data: {mat_file_path.name} ---")
    
    try:
        mat = scipy.io.loadmat(str(mat_file_path))
    except Exception as e:
        print(f"❌ Error loading .mat file: {e}")
        print("   (Make sure you have 'scipy' installed: pip install scipy)")
        return

    # NASA structure is nested. We need to find the battery ID key (e.g., 'B0005')
    battery_id = [key for key in mat.keys() if key.startswith('B')][0]
    print(f"   Found Battery ID: {battery_id}")
    
    # Access the cycle structure
    cycles = mat[battery_id][0, 0]['cycle'][0]
    
    processed_cycles = []
    cumulative_throughput = 0.0
    
    for i, cycle in enumerate(cycles):
        # We only care about discharge cycles for capacity benchmarking
        cycle_type = str(cycle['type'][0])
        
        if cycle_type != 'discharge':
            continue
            
        data = cycle['data']
        
        # Extract raw arrays
        try:
            voltage = data[0,0]['Voltage_measured'][0]
            current = data[0,0]['Current_measured'][0]
            temp = data[0,0]['Temperature_measured'][0]
            # NASA provides the Ground Truth Capacity directly
            capacity_ah = data[0,0]['Capacity'][0][0] 
        except IndexError:
            continue

        # --- Feature Engineering (Mapping Lab Data to Driving Features) ---
        
        # 1. Internal Resistance (Pseudo-IR)
        # In lab constant-current discharge, IR is V_drop / I_load at the start.
        # Index 0 is usually rest, Index 1 is load applied.
        if len(voltage) > 5:
            v_start = voltage[0]
            v_load = voltage[1]
            i_load = current[1]
            # Avoid division by zero
            if abs(i_load) > 0.1:
                ir = abs((v_start - v_load) / i_load)
            else:
                ir = 0.0
        else:
            ir = 0.0

        # 2. Throughput (Ah)
        # We approximate energy throughput since voltage varies.
        # Throughput += Capacity (Ah) * Nominal Voltage (3.7V) / 1000 to get kWh
        cycle_energy_kwh = (capacity_ah * 3.7) / 1000.0
        cumulative_throughput += cycle_energy_kwh

        # 3. Temperature
        avg_temp = np.mean(temp)

        # Map to our pipeline's expected columns
        processed_cycles.append({
            'trip_sequence_num': i + 1,
            # Proxy: Use Cycle Number as Distance
            'cumulative_distance_km': i + 1, 
            'cumulative_stress_score': 0, # Lab conditions are constant
            'internal_resistance_ohm': ir,
            'trip_stress_score': 0,
            'total_efficiency_wh_km': 0,
            'avg_temp_battery_c': avg_temp,
            'soc_at_ir_measurement': 100, # Discharge always starts at 100%
            'cumulative_energy_throughput_kwh': cumulative_throughput,
            # TARGET: We use the actual Capacity (Ah) but name it 'kwh' to fit the pipeline.
            # NOTE: The values will be ~2.0 (Ah), not ~22.0 (kWh).
            'estimated_capacity_kwh': capacity_ah 
        })

    df = pd.DataFrame(processed_cycles)
    
    # Save
    df.to_csv(output_path, index=False)
    print(f"✅ Processed {len(df)} discharge cycles.")
    print(f"   Saved to {output_path}")

if __name__ == "__main__":
    base_path = Path(__file__).resolve().parent.parent.parent
    # Assumes you have downloaded B0005.mat to data/nasa/
    nasa_file = base_path / 'data' / 'nasa' / 'B0005.mat'
    output_file = base_path / 'data' / 'nasa' / 'enriched_nasa_data.csv'
    
    output_file.parent.mkdir(parents=True, exist_ok=True)
    process_nasa_data(nasa_file, output_file)