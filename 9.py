import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

np.random.seed(42)
values = np.random.rand(100)
labels = ["Class1" if x <= 0.5 else "Class2" for x in values[:50]] + [None] * 50

df = pd.DataFrame({"Point": [f"x{i+1}" for i in range(100)], "Value": values, "Label": labels})
print(df.head(), "\nShape:", df.shape, "\nMissing:\n", df.isnull().sum())

plt.hist(df["Value"], bins=10, alpha=0.6, edgecolor='black')
plt.title("Histogram for Value")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.show()

train, test = df[df["Label"].notna()], df[df["Label"].isna()].copy()
X_train, y_train, X_test = train[["Value"]], train["Label"], test[["Value"]]
y_true = ["Class1" if x <= 0.5 else "Class2" for x in values[50:]]

k_values = [1, 2, 3, 4, 5, 20, 30]
accs = []
for k in k_values:
    preds = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train).predict(X_test)
    acc = accuracy_score(y_true, preds) * 100
    accs.append(acc)
    test[f"Label_k{k}"] = preds
    print(f"k={k}: {acc:.2f}%")

print("\nPredicted labels:\n", test.head())

plt.plot(k_values, accs, marker='o', color='blue')
plt.title("KNN Accuracy vs K value")
plt.xlabel("Number of Neighbors (k)")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.show()
