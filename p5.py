import pandas as pd
import warnings

def calculate_moving_averages(filename, value_column, window_sizes=[10, 50]):
    print(f"\n--- Processing file: {filename} ---")
    try:
        data = pd.read_csv(filename)
        print(f"Successfully loaded '{filename}'. Found {len(data)} rows.")
    except FileNotFoundError:
        print(f"Error: '{filename}' not found.")
        print("Please make sure the file is in the same directory as this script.")
        return
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return
    
    if value_column not in data.columns:
        print(f"Error: Value column '{value_column}' not found in '{filename}'.")
        print(f"Available columns are: {list(data.columns)}")
        return
    
    if not pd.api.types.is_numeric_dtype(data[value_column]):
        print(f"Warning: Column '{value_column}' is not numeric. Attempting to convert.")
        try:
            data[value_column] = pd.to_numeric(data[value_column].astype(str).str.replace(',', ''), errors='coerce')
        except Exception as e:
            print(f"Could not convert '{value_column}' to numeric. Error: {e}")
            return
            
    data = data.dropna(subset=[value_column])
    if data.empty:
        print("No valid data remaining after cleaning. Exiting.")
        return
    print(f"Cleaned non-numeric data from '{value_column}'.")

    for window in window_sizes:
        if len(data) >= window:
            sma_col = f'SMA_{window}'
            data[sma_col] = data[value_column].rolling(window=window).mean()
            ema_col = f'EMA_{window}'
            data[ema_col] = data[value_column].ewm(span=window, adjust=False).mean()
            print(f"Calculated SMA_{window} and EMA_{window}.")
        else:
            print(f"Skipping window {window}: not enough data (need {window}, have {len(data)}).")
            
    print(f"\nData preview for '{filename}' (last 5 rows):")
    print(data.tail())
    print("--------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    ts_filename = 'Datasets/datasets.csv'
    ts_value_column = 'Value' 
    calculate_moving_averages(ts_filename, ts_value_column, window_sizes=[20, 50])
    
    btc_filename = 'Datasets/btcusd_1-min_data.csv'
    btc_value_column = 'Close'
    calculate_moving_averages(btc_filename, btc_value_column, window_sizes=[50, 200])
