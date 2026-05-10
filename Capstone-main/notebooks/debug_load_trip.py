from pathlib import Path
import pandas as pd
from utils import load_trip_timeseries

def verify_trip_loading(trip_filepath: Path):
    """
    Loads a single trip file using the utility function and prints
    its structure for verification.
    """
    print(f"--- Verifying data loading for: {trip_filepath.name} ---")
    
    # Call the function we want to test
    trip_df = load_trip_timeseries(trip_filepath)

    # Check the result
    if trip_df is None:
        print("\n❌ VERIFICATION FAILED: The function returned None.")
        print("   This indicates an exception occurred during file processing.")
        print("   Check the console for a detailed error traceback from utils.py.")
    elif trip_df.empty:
        print("\n❌ VERIFICATION FAILED: The function returned an empty DataFrame.")
        print("   This means all rows were likely dropped by the 'dropna' step.")
        print("   Possible causes:")
        print("     - Column rename logic in utils.py is incorrect.")
        print("     - pd.to_numeric failed for all rows due to incorrect decimal/sep format.")
    else:
        print("\n✅ VERIFICATION SUCCESSFUL: DataFrame loaded.")
        print("\n--- DataFrame Info ---")
        trip_df.info()
        print("\n--- DataFrame Head ---")
        print(trip_df.head())

# --- Main Execution ---
if __name__ == "__main__":
    # Define the path to the file you want to test
    base_path = Path(__file__).parent.parent
    # .resolve() creates a canonical, absolute path, which is more robust.
    base_path = Path(__file__).parent.parent.resolve()
    trip_to_test = base_path / 'data' / 'bmw_i3' / 'Measurement_Data' / 'catB' / 'TripB01.csv'
    print(f"--- Attempting to load file from absolute path: {trip_to_test.resolve()} ---")

    verify_trip_loading(trip_to_test)