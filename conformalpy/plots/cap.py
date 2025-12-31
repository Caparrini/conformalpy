# conformalpy/plots/cap.py

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_cap_basic(cap_series, figsize=(10, 5), title="CAP global básico por feature"):
    """
    Plot CAP scores per feature as a horizontal bar chart.

    Parameters
    ----------
    cap_series : pandas.Series
        CAP scores per feature (typically output of compute_cap_basic),
        indexed by feature name.

    figsize : tuple of float, default=(10, 5)
        Figure size (width, height).

    title : str, default="CAP global básico por feature"
        Plot title.
    """
    if not isinstance(cap_series, pd.Series):
        cap_series = pd.Series(cap_series)

    plt.figure(figsize=figsize)
    sns.barplot(x=cap_series.values, y=cap_series.index, orient="h")
    plt.title(title)
    plt.xlabel("CAP")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.show()
