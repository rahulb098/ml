import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, accuracy_score

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
kmeans.fit(X_scaled)

X['Cluster'] = kmeans.labels_

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

df_pca = pd.DataFrame(X_pca, columns=['PCA1', 'PCA2'])
df_pca['Cluster'] = kmeans.labels_
df_pca['True Label'] = y

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='Cluster', palette='Set1', s=60)
plt.title('K-Means Clustering Results')

plt.subplot(1, 2, 2)
sns.scatterplot(data=df_pca, x='PCA1', y='PCA2', hue='True Label', palette='Set2', s=60)
plt.title('Actual Breast Cancer Labels')

plt.tight_layout()
plt.show()

labels = kmeans.labels_
acc1 = accuracy_score(y, labels)
acc2 = accuracy_score(y, 1 - labels)

print(f"Clustering Accuracy (best match): {max(acc1, acc2):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y, labels))
