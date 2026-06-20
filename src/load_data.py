from sklearn.datasets import load_iris
import pandas as pd


def load_dataset():
    iris = load_iris()

    data = pd.DataFrame(
        iris.data,
        columns=iris.feature_names
    )

    data["species"] = iris.target_names[iris.target]

    return data