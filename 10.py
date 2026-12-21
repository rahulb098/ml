import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

iris = datasets.load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target
print(X.head(), "\nClasses:", iris.target_names)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
sc = StandardScaler()
X_train_s, X_test_s = sc.fit_transform(X_train), sc.transform(X_test)

model = SVC(kernel='rbf', C=1, gamma='auto', random_state=42).fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
cm = confusion_matrix(y_test, y_pred)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("Confusion Matrix:\n", cm)
print(classification_report(y_test, y_pred, target_names=iris.target_names))

sns.heatmap(cm, annot=True, cmap='Blues', fmt='d', xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.title("SVM Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

X_vis = X_train_s[:, :2]
svm_vis = SVC(kernel='rbf', C=1, gamma='auto').fit(X_vis, y_train)
xx, yy = np.meshgrid(np.arange(X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1, 0.02),
                     np.arange(X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1, 0.02))
Z = svm_vis.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
sns.scatterplot(x=X_vis[:, 0], y=X_vis[:, 1], hue=y_train, palette='coolwarm', s=50)
plt.title("SVM Decision Boundary")
plt.xlabel("Sepal Length (scaled)")
plt.ylabel("Sepal Width (scaled)")
plt.show()
