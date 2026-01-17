import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def visualisation():
    # Read in the UrbanSound8K_features_small.csv dataset to a data frame
    df = pd.read_csv("urbansound8k_features_small.csv")

    # Select the contrast0 feature for dog_bark and air_conditioner
    contrast0 = df.loc[(df["class"] == "dog_bark") | (df["class"] == "air_conditioner"), ["contrast0", "class"]]

    # Draw a violin plot showing the distribution of contrast0 values for these two classes in the dataset
    sns.violinplot(x="class", y="contrast0", data=contrast0, palette="coolwarm", hue=contrast0["class"])
    plt.title("Distribution of contrast0 Values For dog_bark and air_conditioner")
    plt.ylabel("contrast0")
    plt.xlabel("Class")

    # Output to png file called task2_violin.png
    plt.savefig("task2_violin.png")

    return

