import pandas as pd
import sys

# --- Hard-coded filenames ---
# The original dataset you want to fix
input_filename = "synthetic_residential_battery_schedule_dataset.csv"
# The new, fixed dataset that will be created
output_filename = "synthetic_battery_data_FIXED.csv"
# ------------------------------

# Columns to fix
columns_to_fix = [
    'Battery capacity (kWh)',
    'Max charge/discharge rate (kW)',
    'Efficiency (round-trip)'
]

try:
    # Load the original dataset
    df = pd.read_csv(input_filename)
    print(f"Successfully loaded '{input_filename}'")

    # Calculate the mean for the battery properties
    mean_values = {}
    for col in columns_to_fix:
        if col in df.columns:
            mean_values[col] = df[col].mean()
            print(f"Calculated mean for '{col}': {mean_values[col]:.4f}")
        else:
            print(f"Warning: Column '{col}' not found in dataset.")
    
    # Overwrite the columns with the fixed mean values
    for col, mean_val in mean_values.items():
        df[col] = mean_val
    
    print("\nSuccessfully replaced column values with their means.")

    # Save the modified data to a new file
    df.to_csv(output_filename, index=False)
    
    print(f"\nSuccessfully created the new, fixed dataset: '{output_filename}'")
    print(f"You can now update Cell 2 in your notebook to use this new file.")

except FileNotFoundError:
    print(f"Error: The file '{input_filename}' was not found.")
    print("Please make sure this script is in the same folder as your dataset.")
except Exception as e:
    print(f"An error occurred: {e}")

