"""
Data inspection and validation utilities.
"""

import pandas as pd


def check_class_balance(data, target_column="Default", name=None):
    """
    Check and print class distribution for a dataset.

    Parameters
    ----------
    data : pandas.DataFrame
        Dataset containing the target column.

    target_column : str, default="Default"
        Name of the target column to check balance for.

    name : str, optional
        Name of the dataset (for display purposes).
        If None, uses "Dataset".

    Returns
    -------
    pandas.Series
        Normalized value counts (proportions) for each class.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"Default": [0, 0, 0, 1]})
    >>> check_class_balance(df, name="Train")
    Train set class distribution:
    Default
    0    0.75
    1    0.25
    Name: proportion, dtype: float64
    """
    if name is None:
        name = "Dataset"

    counts = data[target_column].value_counts(normalize=True)
    print(f"{name} set class distribution:")
    print(counts)
    return counts
