import pandas as pd
import json

def summary_stats():
    # Read in the UrbanSound8K_features_small.csv dataset to a data frame
    df = pd.read_csv("urbansound8k_features_small.csv")

    # Calculate the total number of rows and columns in the dataset
    rows = df.shape[0]
    cols = df.shape[1]

    # Calculate the exact number of samples for each of the 10 sound classes
    class_counts = df['class'].value_counts().to_dict()
    
    # Output to json file called task1_summary.json
    data = {  
        "Total number of rows": rows,
        "Total number of columns": cols,
        "Class counts": class_counts
    }
    
    with open('task1_summary.json', 'w') as f:
        json.dump(data, f, indent=4)

    return

