import pandas as pd

data = pd.read_csv("training_data.csv")


def find_s(data):
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    h = None

    for i in range(len(y)):
        if y[i] == "Yes":
            if h is None:
                h = X[i].copy()
            else:
                for j in range(len(h)):
                    if h[j] != X[i][j]:
                        h[j] = '?'
    return h


print("Most Specific Hypothesis:", find_s(data))
