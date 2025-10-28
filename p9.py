import pandas as pd
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

def perform_kmeans(filename, k_clusters=3):
    print(f"\n--- Processing file for K-Means: {filename} ---")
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
        print("Error: No numeric columns found in the dataset for clustering.")
        return
        
    print(f"Using numeric columns: {list(numeric_data.columns)}")
    
    cleaned_data = numeric_data.dropna()
    
    if cleaned_data.empty:
        print("Error: No data remaining after dropping rows with missing values.")
        return
        
    if len(cleaned_data) < k_clusters:
        print(f"Error: Not enough data points ({len(cleaned_data)}) for {k_clusters} clusters.")
        return
        
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cleaned_data)
    
    print(f"Fitting K-Means model with {k_clusters} clusters...")
    kmeans = KMeans(n_clusters=k_clusters, init='k-means++', random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled_data)
    
    data_with_clusters = cleaned_data.copy()
    data_with_clusters['Cluster'] = clusters
    
    print("\nCluster assignment counts:")
    print(data_with_clusters['Cluster'].value_counts().sort_index())
    
    print(f"\nData preview with clusters (last 10 rows):")
    print(data_with_clusters.tail(10))
    print("------------------------------------------")

if __name__ == "__main__":
    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=UserWarning)
    
    perform_kmeans('Datasets/datasets.csv', k_clusters=3)
