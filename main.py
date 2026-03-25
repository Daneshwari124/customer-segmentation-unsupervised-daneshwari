from src.preprocessing import preprocess
from src.feature_engineering import create_rfm
from src.clustering import scale_data, run_kmeans, run_dbscan, run_gmm
from sklearn.metrics import silhouette_score

def main():
    print("Loading data...")
    path = "data/raw/dataset.csv"

    df = preprocess(path)

    print("Creating RFM...")
    rfm = create_rfm(df)

    print("Scaling...")
    scaled = scale_data(rfm)

    print("\nKMeans...")
    kmeans_labels = run_kmeans(scaled)
    print("KMeans Score:", silhouette_score(scaled, kmeans_labels))

    print("\nDBSCAN...")
    dbscan_labels = run_dbscan(scaled)
    if len(set(dbscan_labels)) > 1:
        print("DBSCAN Score:", silhouette_score(scaled, dbscan_labels))
    else:
        print("DBSCAN could not form clusters")

    print("\nGMM...")
    gmm_labels = run_gmm(scaled)
    print("GMM Score:", silhouette_score(scaled, gmm_labels))


if __name__ == "__main__":
    main()