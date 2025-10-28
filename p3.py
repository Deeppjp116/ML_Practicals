import pandas as pd
from sklearn.model_selection import train_test_split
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
        print("You can download a common version from: https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database")
        return
    except Exception as e:
        print(f"An error occurred while loading the data: {e}")
        return

    if 'Outcome' not in data.columns:
        print("Error: Target column 'Outcome' not found in the CSV.")
        print(f"Available columns are: {list(data.columns)}")
        return
        
    X = data.drop('Outcome', axis=1)
    y = data['Outcome']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = LogisticRegression(solver='liblinear', random_state=42)
        model.fit(X_train_scaled, y_train)

    print("Model training complete.")

    y_pred = model.predict(X_test_scaled)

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
            'Coefficient': model.coef_[0]
        }).sort_values(by='Coefficient', ascending=False)
        
        print("\nFeature Importance (Coefficients):")
        print(feature_importance)
        print("\n(Positive coefficients increase the likelihood of 'Diabetes (1)',")
        print("Negative coefficients decrease the likelihood.)")
    except Exception as e:
        print(f"Could not display feature importance: {e}")

if __name__ == "__main__":
    run_diabetes_logistic_regression()

