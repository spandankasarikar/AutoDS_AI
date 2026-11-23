import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns



def get_dataset_summary(df):
    """generate summary statistics for the dataset."""
    return df.describe(include="all").T



def get_missing_values(df):
    """count missing valies in each column."""
    return df.isnull().sum()


def plot_distribution(df,column):
    """Plot the distribution of a numerical column."""
    
    

    fig, ax = plt.subplots(figsize=(8,4))


    sns.histplot(
        data = df,
        x=column,
        kde=True,
        ax=ax
    )

    ax.set_title(f"Distribution of {column}")

    fig.tight_layout()

    return fig

def plot_correlation(df):
    """Create a correlation heatmap"""


    numeric_df = df.select_dtypes(include = "number")

    if numeric_df.shape[1]<2 :
        return None

    correlation = numeric_df.corr()
    correlation = correlation.dropna(
        axis = 0,
        how = "all"

    ).dropna(
        axis = 1,
        how = "all"
    )

    if correlation.shape[0]<2 or correlation.shape[1]<2 :
        return None
    

    fig, ax = plt.subplots(figsize=(9,6))

    sns.heatmap(
        correlation,
        annot = True,
        cmap = "coolwarm",
        fmt=".2f",
        ax=ax
    )

    ax.set_title("Correlation Heatmap")
    fig.tight_layout()

    return fig

