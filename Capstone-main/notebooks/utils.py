import pandas as pd
from pathlib import Path

def load_trip_timeseries(file_path: Path) -> pd.DataFrame | None:
    """
    Loads and preprocesses a single trip's time-series data from a CSV file.
    - Renames columns to a consistent format.
    - Converts data types.
    - Handles missing values.
    """
    try:
        df = pd.read_csv(file_path, sep=';', encoding='latin1')
        
        # Define a mapping from original column names to new, cleaner names
        rename_map = {
            'Time [s]': 'time_s',
            'Velocity [km/h]': 'speed_kmh',
            'Battery Voltage [V]': 'voltage_v',
            'Battery Current [A]': 'current_a',
            'SoC [%]': 'soc_percent',
            'Battery Temperature [°C]': 'temp_battery_c',
            'AirCon Power [kW]': 'aircon_power_kw',
            'Heating Power CAN [kW]': 'heating_power_kw'
        }
        
        cols_to_rename = {k: v for k, v in rename_map.items() if k in df.columns}
        df.rename(columns=cols_to_rename, inplace=True)

        # Set time as index
        if 'time_s' in df.columns:
            df.set_index('time_s', inplace=True)

        # Convert columns to numeric, coercing errors
        if 'temp_battery_c' in df.columns:
            df['temp_battery_c'] = pd.to_numeric(df['temp_battery_c'], errors='coerce')
        
        if 'speed_kmh' in df.columns:
            df['speed_kmh'] = pd.to_numeric(df['speed_kmh'], errors='coerce')

        if 'aircon_power_kw' in df.columns:
            df['aircon_power_kw'] = pd.to_numeric(df['aircon_power_kw'], errors='coerce')

        if 'heating_power_kw' in df.columns:
            df['heating_power_kw'] = pd.to_numeric(df['heating_power_kw'], errors='coerce')

        df.dropna(subset=['voltage_v', 'current_a', 'soc_percent'], inplace=True)
        return df
    except FileNotFoundError:
        print(f"❌ ERROR: Trip file not found at {file_path}")
        return None
    except Exception as e:
        print(f"❌ ERROR: Failed to load or process {file_path}. Reason: {e}")
        return None
