import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline

np.random.seed(0)


def plot_fit(x, y, y_pred, title, label):
    plt.scatter(x, y, label='Data')
    plt.plot(x, y_pred, color='red', label=label)
    plt.title(title)
    plt.legend()
    plt.show()


X1 = np.linspace(0, 10, 100).reshape(-1, 1)
y1 = 2 * X1.ravel() + 1 + np.random.normal(0, 2, 100)
plot_fit(X1, y1, LinearRegression().fit(X1, y1).predict(X1), "Linear Regression", "Linear")

X2 = np.linspace(0, 10, 100)
y2 = np.sin(X2) + np.random.normal(0, 0.1, 100)
Xb = np.c_[np.ones(len(X2)), X2]
tau = 0.5
y2_pred = []
for x in X2:
    W = np.diag(np.exp(-((X2 - x) ** 2) / (2 * tau ** 2)))
    theta = np.linalg.pinv(Xb.T @ W @ Xb) @ (Xb.T @ W @ y2)
    y2_pred.append(np.array([1, x]) @ theta)
plot_fit(X2, y2, y2_pred, "Locally Weighted Regression", "LWR")

X3 = np.linspace(-3, 3, 100).reshape(-1, 1)
y3 = 0.5 * X3.ravel()**3 - X3.ravel()**2 + X3.ravel() + np.random.normal(0, 1, 100)
poly = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(X3, y3)
plot_fit(X3, y3, poly.predict(X3), "Polynomial Regression", "Poly (deg=3)")
