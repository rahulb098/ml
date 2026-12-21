import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, accuracy_score

data = load_breast_cancer()
X_scaled = StandardScaler().fit_transform(data.data)
y = data.target

labels = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X_scaled)
X_pca = PCA(n_components=2).fit_transform(X_scaled)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='Set1', s=40)
plt.title('K-Means Clustering Results')

plt.subplot(1, 2, 2)
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='Set2', s=40)
plt.title('Actual Breast Cancer Labels')

plt.tight_layout()
plt.show()

acc = max(accuracy_score(y, labels), accuracy_score(y, 1 - labels))
print(f"Clustering Accuracy (best match): {acc:.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y, labels))
