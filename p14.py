import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

def perform_random_forest(filename, n_estimators=100):
    print(f"\n--- Processing file for Random Forest Classification: {filename} ---")
    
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
        
    numeric_data = data.select_dtypes(include=['number'])
    
    if numeric_data.empty:
        print("Error: No numeric columns found in the dataset.")
        return
        
    cleaned_data = numeric_data.dropna()
    
    if len(cleaned_data) < 2:
        print("Error: Not enough data to perform classification.")
        return
        
    if cleaned_data.shape[1] < 2:
        print("Error: Need at least one feature column and one target column.")
        return

    X_data = cleaned_data.iloc[:, :-1]
    y_data = cleaned_data.iloc[:, -1]
    
    print(f"Using features: {list(X_data.columns)}")
    print(f"Assuming target variable: {y_data.name}")
    
    X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training Random Forest model with {n_estimators} estimators...")
    
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train_scaled, y_train)
    
    print("Evaluating model...")
    y_pred = rf.predict(X_test_scaled)
    
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    
    print(f"\nModel Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)
    print("------------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    
    perform_random_forest('Datasets/heart - heart.csv', n_estimators=100)
