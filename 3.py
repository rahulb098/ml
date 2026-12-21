import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from scipy.spatial.distance import cdist

np.random.seed(0)
X_linear = np.linspace(0, 10, 100)
y_linear = 2 * X_linear + 1 + np.random.normal(0, 2, size=100)
df_linear = pd.DataFrame({'X': X_linear, 'Y': y_linear})

X_lwr = np.linspace(0, 10, 100)
y_lwr = np.sin(X_lwr) + np.random.normal(0, 0.1, size=100)
df_lwr = pd.DataFrame({'X': X_lwr, 'Y': y_lwr})

X_poly = np.linspace(-3, 3, 100)
y_poly = 0.5 * X_poly**3 - X_poly**2 + X_poly + np.random.normal(0, 1, size=100)
df_poly = pd.DataFrame({'X': X_poly, 'Y': y_poly})


def linear_regression(df):
    X, y = df[['X']], df['Y']
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    plt.scatter(X, y, label='Data')
    plt.plot(X, y_pred, color='red', label='Linear Regression')
    plt.legend()
    plt.title("Linear Regression")
    plt.show()


linear_regression(df_linear)


def gaussian_kernel(x, X, tau):
    return np.exp(-cdist([[x]], X, 'sqeuclidean') / (2 * tau**2))


def locally_weighted_regression(X_train, y_train, tau=0.5):
    X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    X_range = np.linspace(X_train[:, 1].min(), X_train[:, 1].max(), 100)
    y_pred = []

    for x in X_range:
        x_vec = np.array([1, x])
        weights = gaussian_kernel(x, X_train[:, 1:], tau).flatten()
        W = np.diag(weights)

        theta = np.linalg.pinv(X_train.T @ W @ X_train) @ (X_train.T @ W @ y_train)
        y_pred.append(x_vec @ theta)

    plt.scatter(X_train[:, 1], y_train, label='Data')
    plt.plot(X_range, y_pred, color='red', label='LWR')
    plt.legend()
    plt.title("Locally Weighted Regression")
    plt.show()


locally_weighted_regression(df_lwr[['X']].values, df_lwr['Y'].values)


def polynomial_regression(df, degree=3):
    X, y = df[['X']], df['Y']
    model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
    model.fit(X, y)
    y_pred = model.predict(X)
    plt.scatter(X, y, label='Data')
    plt.plot(X, y_pred, color='red', label=f'Polynomial Regression (deg={degree})')
    plt.legend()
    plt.title("Polynomial Regression")
    plt.show()


polynomial_regression(df_poly, degree=3)
