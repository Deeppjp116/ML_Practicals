import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings

def run_diabetes_logistic_regression():
    try:
        data = pd.read_csv('Datasets/Dataset of Diabetes  - Dataset of Diabetes .csv')
        print(f"Successfully loaded 'diabetes.csv'. Found {len(data)} rows.")
    except FileNotFoundError:
        print("Error: 'diabetes.csv' not found.")
        print("Please make sure the file is in the same directory as this script.")
        return
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return
    
    if 'CLASS' not in data.columns:
        print("Error: Target column 'CLASS' not found in the CSV.")
        print(f"Available columns are: {list(data.columns)}")
        return

    if 'Gender' in data.columns:
        data = pd.get_dummies(data, columns=['Gender'], drop_first=True)
        print("Processed 'Gender' column into numeric format.")

    data['CLASS'] = data['CLASS'].str.strip().str.upper()
    class_map = {'N': 0, 'P': 1, 'Y': 1}
    data['Target'] = data['CLASS'].map(class_map)
    
    original_rows = len(data)
    data = data.dropna(subset=['Target'])
    new_rows = len(data)
    if original_rows > new_rows:
        print(f"Dropped {original_rows - new_rows} rows with unknown 'CLASS' values.")
    
    data['Target'] = data['Target'].astype(int)
    
    y = data['Target']
    
    cols_to_drop = ['ID', 'No_Pation', 'CLASS', 'Target']
    X = data.drop([col for col in cols_to_drop if col in data.columns], axis=1)
    
    print(f"Using features: {list(X.columns)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    param_grid = [
        {
            'solver': ['liblinear'],
            'penalty': ['l1', 'l2'],
            'C': [0.01, 0.1, 1, 10, 100]
        },
        {
            'solver': ['lbfgs', 'saga'],
            'penalty': ['l2'],
            'C': [0.01, 0.1, 1, 10, 100]
        },
        {
            'solver': ['saga'],
            'penalty': ['l1'],
            'C': [0.01, 0.1, 1, 10, 100]
        }
    ]
    print("Starting hyperparameter tuning with GridSearchCV...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log_reg = LogisticRegression(random_state=42, max_iter=1000)
        grid_search = GridSearchCV(estimator=log_reg, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)
        grid_search.fit(X_train_scaled, y_train)
    print("Model training and tuning complete.")
    best_model = grid_search.best_estimator_
    print(f"\nBest parameters found: {grid_search.best_params_}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_ * 100:.2f}%")
    y_pred = best_model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Diabetes (0)', 'Diabetes (1)']))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("------------------------\n")
    try:
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Coefficient': best_model.coef_[0]
        }).sort_values(by='Coefficient', ascending=False)
        print("\nFeature Importance (Coefficients from Best Model):")
        print(feature_importance)
        print("\n(Positive coefficients increase the likelihood of 'Diabetes (1)',")
        print("Negative coefficients decrease the likelihood.)")
    except Exception as e:
        print(f"Could not display feature importance: {e}")

if __name__ == "__main__":
    run_diabetes_logistic_regression()

