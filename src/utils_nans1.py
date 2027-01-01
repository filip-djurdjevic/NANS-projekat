import matplotlib
import matplotlib.pyplot as plt
import seaborn as sb
import pandas as pd
import numpy as np

matplotlib.rcParams['figure.figsize'] = (8, 4)
sb.set(font_scale=1.)

def perfect_collinearity_assumption(features: pd.DataFrame, plot=True):
    '''
    Perfect collinearity: assumes no perfect correlation between two or more features.
    Testing perfect collinearity between exactly two features using correlation matrix.

    Returns:
    - `has_perfect_collinearity`: A boolean indicating if perfect collinearity was found.
    '''
    correlation_matrix = features.corr() # racunamo matricu korelacije

    if plot:
        sb.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.1)
        plt.title('Matrica korelacije')
        plt.show()

    corr = correlation_matrix.to_numpy(copy=True)
    np.fill_diagonal(corr, np.nan)
    pos_perfect_collinearity = (corr > 0.999).any().any()
    neg_perfect_collinearity = (corr < -0.999).any().any()
    has_perfect_collinearity = pos_perfect_collinearity or neg_perfect_collinearity
    return has_perfect_collinearity

def check_for_missing_values(df): 
    '''Find missing values and return non-zero missing value counts.'''
    missing_values = df.isna().sum()
    non_zero_missing = missing_values[missing_values != 0]
    non_zero_missing_percentage = (non_zero_missing / len(df)) * 100
    return pd.DataFrame({
        'N missing': non_zero_missing,
        '% missing': non_zero_missing_percentage
    })

def visualize_column(df, col_name,  df_fixed=None):
    '''plot a single column values in a specified column.'''
    x = df.index
    plt.plot(x, df[col_name], 'bo', alpha=.2, label='original')
    if df_fixed is not None: plt.plot(x, df_fixed[col_name], 'r-', label='fixed')
    plt.legend()
    plt.show()

def plot_correlation_for_col(df, col_name): 
    plt.figure(figsize=(12, 6))

    correlation_matrix = df.corr()

    sorted_col_corr = correlation_matrix[col_name].sort_values(
        ascending=True
    )

    sorted_col_corr = sorted_col_corr.drop(col_name)

    sb.barplot(
        x=sorted_col_corr.index,
        y=sorted_col_corr.values,
        hue=sorted_col_corr.index,
        palette="RdBu",
        legend=False
    )

    plt.title("Korelacija sa ciljnom promenljivom")
    plt.xlabel("Atribut")
    plt.ylabel("Koeficijent korelacije")

    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.show()