import json
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import MinMaxScaler

def naive_bayes():
    # Read in the UrbanSound8K_features_small.csv dataset to a data frame
    df = pd.read_csv("urbansound8k_features_small.csv")

    # Use the feature 'classID' as the target
    X = df.drop(columns=["classID", "class"])
    y = df["classID"]

    # Split the dataset into training (80%) 'X_train' and test (20%)
    # 'X_test' sets using the stratification strategy
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=77, shuffle=True
    )

    # Train a 'GaussianNB' classifier
    gnb = GaussianNB()
    gnb.fit(X_train, y_train)

    # Report its accuracy on the unscaled test set
    y_pred = gnb.predict(X_test)
    accuracy = round(accuracy_score(y_test, y_pred), 2)

    # Output to json file called task5_summary.json
    data = {  
        "The accuracy of GaussianNB (unscaled data)": accuracy
    }

    with open('task5_summary.json', 'w') as f:
        json.dump(data, f, indent=4)

    return

