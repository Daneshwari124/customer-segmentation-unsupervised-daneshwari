from sklearn.metrics import silhouette_score

def evaluate(data, labels):
    if len(set(labels)) <= 1:
        return -1
    return silhouette_score(data, labels)
