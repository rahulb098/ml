import pandas as pd

df = pd.read_csv("training_data.csv")
X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values

h = X[y == "Yes"][0].copy()
for row in X[y == "Yes"][1:]:
    for j in range(len(h)):
        if h[j] != row[j]:
            h[j] = '?'

print("Most Specific Hypothesis:", h)
