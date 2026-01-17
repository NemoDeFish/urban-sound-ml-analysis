import pandas as pd
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

def svm_c_analysis():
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

    # Define different values of C for comparison
    C_values = [0.01, 0.1, 0.5]
    acc_values = []

    for C in C_values:
        # Train an SVM model with a linear kernel
        svm_model = SVC(kernel='linear', C=C, random_state=77)
        svm_model.fit(X_train, y_train)

        # Append its accuracy on the test set using the unscaled data
        y_pred = svm_model.predict(X_test)
        acc_values.append(accuracy_score(y_test, y_pred))

    # Draw a line plot to visualise the change in performance accuracy
    plt.plot(C_values, acc_values, marker='o')
    plt.title("Line Plot of Change in Performance Accuracy against C Values")
    plt.xlabel("C Values")
    plt.ylabel("Accuracy")

    # Output a png file called task7_plot.png
    plt.savefig("task7_plot.png")

    return

