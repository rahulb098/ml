import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score
from sklearn.preprocessing import label_binarize

data = fetch_olivetti_faces()
print("Data Shape:", data.data.shape, "Target Shape:", data.target.shape)
print("Unique persons:", len(np.unique(data.target)), "Size: 64x64")

fig, axes = plt.subplots(20, 20, figsize=(12, 12))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(data.images[i], cmap='bone')
    ax.axis('off')
plt.show()

fig, axes = plt.subplots(4, 10, figsize=(15, 6))
for i, ax in enumerate(axes.ravel()):
    ax.imshow(data.images[10 * i + 9], cmap='gray')
    ax.set_title(f"Person {i + 1}", fontsize=8)
    ax.axis('off')
plt.suptitle("40 distinct persons")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.3, random_state=46)
print("x_train:", X_train.shape, "x_test:", X_test.shape)

gnb = GaussianNB().fit(X_train, y_train)
y_pred = gnb.predict(X_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(f"Naive Bayes Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

mnb = MultinomialNB().fit(X_train, y_train)
y_pred = mnb.predict(X_test)
print(f"Multinomial Naive Bayes Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

mis = np.where(y_pred != y_test)[0]
print(f"Misclassified: {len(mis)} / {len(y_test)}")

plt.figure(figsize=(10, 3))
for i, idx in enumerate(mis[:5]):
    plt.subplot(1, min(len(mis), 5), i + 1)
    plt.imshow(X_test[idx].reshape(64, 64), cmap='gray')
    plt.title(f"T:{y_test[idx]} P:{y_pred[idx]}")
    plt.axis('off')
plt.show()

y_bin = label_binarize(y_test, classes=np.unique(y_test))
probs = mnb.predict_proba(X_test)
for i in range(y_bin.shape[1]):
    print(f"Class {i} AUC: {roc_auc_score(y_bin[:, i], probs[:, i]):.2f}")
