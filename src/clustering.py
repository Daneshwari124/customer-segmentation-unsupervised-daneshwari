from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def scale_data(data):
    # Keep only numeric values
    data = data.select_dtypes(include=['int64', 'float64'])

    # Safety check (VERY IMPORTANT)
    if data.shape[0] == 0:
        raise ValueError("No data available after preprocessing")

    scaler = StandardScaler()
    scaled = scaler.fit_transform(data)

    return scaled


def run_kmeans(data, k=4):
    model = KMeans(n_clusters=k, random_state=42)
    return model.fit_predict(data)


def run_dbscan(data):
    model = DBSCAN(eps=0.5, min_samples=5)
    return model.fit_predict(data)


def run_gmm(data, k=4):
    model = GaussianMixture(n_components=k, random_state=42)
    return model.fit_predict(data)