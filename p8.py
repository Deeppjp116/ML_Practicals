import pandas as pd
import warnings
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tools.sm_exceptions import ConvergenceWarning

def perform_arima_analysis(filename, value_column, arima_order=(1, 1, 1)):
    print(f"\n--- Processing file for ARIMA: {filename} ---")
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

    if len(data) < 10:
        print("Not enough data to perform ARIMA. Skipping.")
        return
    
    try:
        print(f"Fitting ARIMA{arima_order} model...")
        model_data = data[value_column].astype(float)
        model = ARIMA(model_data, order=arima_order)
        model_fit = model.fit()
        
        print(f"\nModel Summary for '{filename}':")
        print(model_fit.summary())
        
        forecast_steps = 10
        print(f"\nGenerating {forecast_steps}-step forecast...")
        forecast = model_fit.forecast(steps=forecast_steps)
        print(forecast)
        
    except ValueError as ve:
        print(f"A ValueError occurred during ARIMA modeling: {ve}")
        print("This can happen if data is not stationary or has issues.")
    except Exception as e:
        print(f"An error occurred during ARIMA modeling: {e}")
        
    print("------------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter('ignore', ConvergenceWarning)
    warnings.simplefilter('ignore', UserWarning)
    warnings.simplefilter('ignore', FutureWarning)
    
    arima_params = (10, 5, 2)
    
    ts_filename = 'Datasets/datasets.csv'
    ts_value_column = 'Value' 
    perform_arima_analysis(ts_filename, ts_value_column, arima_order=arima_params)
    
    btc_filename = 'Datasets/btcusd_1-min_data.csv'
    btc_value_column = 'Close'
    perform_arima_analysis(btc_filename, btc_value_column, arima_order=arima_params)

