import json
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

def evaluation_metrics():
    # Read in the UrbanSound8K_features_small.csv dataset to a data frame
    df = pd.read_csv("urbansound8k_features_small.csv")

    # Use the feature 'classID' as the target
    X = df.drop(columns=['classID', 'class'])
    y = df['classID']

    # Make dictionary mapping for classID to class_name
    class_mapping_df = df[['classID', 'class']]
    class_mapping_df = class_mapping_df.drop_duplicates()
    class_mapping_df = class_mapping_df.set_index('classID')
    class_series = class_mapping_df['class']
    mapping = class_series.to_dict()

    # Split the dataset into training (80%) 'X_train' and test (20%)
    # 'X_test' sets using the stratification strategy
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=77, shuffle=True
    )

    # Train an SVM model with the best C value
    C_value = 0.1
    svm = SVC(kernel='linear', C=C_value, random_state=77)
    svm.fit(X_train, y_train)

    # Test the model's accuracy on the unscaled test data ('X_test') 
    y_pred = svm.predict(X_test)

    # Generate and visualize the confusion matrix using a heatmap
    cm = confusion_matrix(y_test, y_pred)

    x_labels = []
    y_labels = []
    num_classes = len(mapping)

    for i in range(num_classes):
        x_labels.append(mapping[i])
        y_labels.append(mapping[i])

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=[mapping[i] for i in range(len(mapping))],
                yticklabels=[mapping[i] for i in range(len(mapping))])

    # Ensure the matrix is clearly labelled for interpretability
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title("Confusion Matrix Heatmap of SVM for C=0.1")
    plt.tight_layout()

    # Output a png file called task8_plot.png
    plt.savefig("task8_plot.png")

    # Compute and report precision, recall, and F1-score for each class
    report = classification_report(y_test, y_pred, output_dict=True)
    data = {}
    for cls, metrics in report.items():
        if cls not in ["accuracy", "macro avg", "weighted avg"]:
            data[mapping[int(cls)]] = {
                "precision": round(metrics["precision"], 2),
                "recall": round(metrics["recall"], 2),
                "f1-score": round(metrics["f1-score"], 2)
            }

    # Output a json file called task8_summary.json
    with open("task8_summary.json", "w") as f:
        json.dump(data, f, indent=4)

    return

