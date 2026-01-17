import json
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def decision_tree():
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

    # Train a 'DecisionTreeClassifier'
    dt = DecisionTreeClassifier(criterion="entropy", random_state=77)
    dt.fit(X_train, y_train)

    # Report its accuracy on the test set using the unscaled data
    y_pred = dt.predict(X_test)
    accuracy = round(accuracy_score(y_test, y_pred), 2)

    # Depth of the trained decision tree
    depth = dt.get_depth()

    # Identify the feature at the root node
    feature_root = X_train.columns[dt.feature_importances_.argmax()]
    
    # Output to json file called task6_summary.json
    data = {  
        "The accuracy of Decision Tree (default max_depth)": accuracy,
        "The depth of trained Decision Tree": depth,
        "The feature at the root of the tree": feature_root
    }

    with open('task6_summary.json', 'w') as f:
        json.dump(data, f, indent=4)

    # Draw a plot to visualise the top three levels of the trained tree. 
    plt.figure(figsize=(45, 20))
    plot_tree(dt, max_depth=2, fontsize=20, feature_names=X.columns, filled=True, class_names=df['class'].unique())
    plt.title("Top Three Levels of the Trained Decision Tree", fontsize=30)
    
    # Output to a pngfile called task6_plot.png
    plt.savefig("task6_plot.png", bbox_inches="tight")

    return

