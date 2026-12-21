import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

url = 'https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv'
df = pd.read_csv(url)
df = df.fillna({
    'crim': df['crim'].mean(), 'zn': df['zn'].mean(), 'chas': df['chas'].mode()[0],
    'indus': df['indus'].mean(), 'age': df['age'].median(), 'lstat': df['lstat'].median()
})
df['chas'] = df['chas'].astype(int)

for col in df.columns:
    plt.figure(figsize=(6, 3))
    plt.subplot(1, 2, 1)
    df[col].hist(bins=20, edgecolor='black')
    plt.title(f'Histogram of {col}')
    plt.subplot(1, 2, 2)
    plt.boxplot(df[col], orientation='horizontal')
    plt.title(f'Boxplot of {col}')
    plt.show()

plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Matrix Heatmap")
plt.show()

X = StandardScaler().fit_transform(df.drop('medv', axis=1))
y = df['medv']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

y_pred = LinearRegression().fit(X_train, y_train).predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(y_pred)
print(f"Mean Squared Error: {mse}")
print(f"Root Mean Squared Error: {np.sqrt(mse)}")
print(f"R-squared: {r2_score(y_test, y_pred)}")
