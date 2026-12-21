import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = StandardScaler().fit_transform(iris.data)
X_pca = PCA(n_components=2).fit_transform(X)

for i, (name, color) in enumerate(zip(iris.target_names, ["red", "green", "blue"])):
    plt.scatter(X_pca[iris.target == i, 0], X_pca[iris.target == i, 1], color=color, label=name, alpha=0.7)

plt.title("PCA on Iris Dataset (4 features to 2 features)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Species")
plt.grid()
plt.show()
