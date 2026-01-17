import json
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def knn_baseline():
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

    # Train a KNeighboursClassifier with n_neighbours=5 using the
    # unscaled training data ('X_train')
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)

    # Test the model's accuracy on the unscaled test data ('X_test') 
    y_pred = knn.predict(X_test)
    accuracy = round(accuracy_score(y_test, y_pred), 2)

    # Output to json file called task3_summary.json
    data = {
        "The accuracy of KNN (unscaled data, n_neighbors=5)": accuracy
    }
    
    with open('task3_summary.json', 'w') as f:
        json.dump(data, f, indent=4)

    return

