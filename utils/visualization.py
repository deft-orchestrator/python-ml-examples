"""
Utility functions untuk visualisasi machine learning results.
Menyediakan fungsi-fungsi umum yang dapat digunakan di berbagai contoh.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.decomposition import PCA

def plot_confusion_matrix(y_true, y_pred, classes=None, normalize=False, 
                         title='Confusion Matrix', figsize=(8, 6)):
    """
    Plot confusion matrix dengan customization.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like  
        Predicted labels
    classes : list, optional
        Class names
    normalize : bool
        Whether to normalize the confusion matrix
    title : str
        Plot title
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=classes, yticklabels=classes, ax=ax)
    
    ax.set_title(title)
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    
    return fig, ax

def plot_feature_importance(importances, feature_names, title='Feature Importance', 
                           top_n=None, figsize=(10, 6)):
    """
    Plot feature importance sebagai horizontal bar chart.
    
    Parameters:
    -----------
    importances : array-like
        Feature importance values
    feature_names : list
        Names of features
    title : str
        Plot title
    top_n : int, optional
        Show only top N features
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    """
    # Create DataFrame and sort
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=True)
    
    if top_n:
        df = df.tail(top_n)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.barh(df['feature'], df['importance'], alpha=0.7)
    ax.set_xlabel('Importance')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, df['importance']):
        ax.text(value + 0.01 * max(df['importance']), bar.get_y() + bar.get_height()/2, 
                f'{value:.3f}', va='center', fontsize=8)
    
    plt.tight_layout()
    return fig, ax

def plot_learning_curve(train_scores, val_scores, train_sizes, 
                       title='Learning Curve', figsize=(8, 6)):
    """
    Plot learning curve untuk evaluasi model performance vs training size.
    
    Parameters:
    -----------
    train_scores : array-like
        Training scores for different training sizes
    val_scores : array-like
        Validation scores for different training sizes
    train_sizes : array-like
        Different training set sizes used
    title : str
        Plot title
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Calculate mean and std
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    # Plot curves
    ax.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
    ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                    alpha=0.2, color='blue')
    
    ax.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
    ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                    alpha=0.2, color='red')
    
    ax.set_xlabel('Training Set Size')
    ax.set_ylabel('Score')
    ax.set_title(title)
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    return fig, ax

def plot_2d_decision_boundary(X, y, classifier, title='Decision Boundary', 
                             resolution=0.02, figsize=(8, 6)):
    """
    Plot 2D decision boundary untuk classifier.
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, 2)
        2D feature data
    y : array-like
        Target labels
    classifier : sklearn classifier
        Trained classifier
    title : str
        Plot title
    resolution : float
        Resolution of the boundary plot
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, ax : matplotlib figure and axes
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Create a mesh
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    
    xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution),
                         np.arange(y_min, y_max, resolution))
    
    # Predict on mesh
    Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # Plot boundary
    ax.contourf(xx, yy, Z, alpha=0.4, cmap='viridis')
    
    # Plot data points
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='viridis', edgecolors='black')
    
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')
    ax.set_title(title)
    plt.colorbar(scatter, ax=ax)
    
    return fig, ax

def plot_pca_variance_explained(pca, title='PCA Explained Variance', 
                               n_components_show=20, figsize=(12, 4)):
    """
    Plot PCA explained variance dan cumulative variance.
    
    Parameters:
    -----------
    pca : sklearn.decomposition.PCA
        Fitted PCA object
    title : str
        Plot title
    n_components_show : int
        Number of components to show
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, axes : matplotlib figure and axes
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    n_components = min(n_components_show, len(pca.explained_variance_ratio_))
    components = range(1, n_components + 1)
    
    # Individual explained variance
    ax1.bar(components, pca.explained_variance_ratio_[:n_components], alpha=0.7)
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Explained Variance Ratio')
    ax1.set_title('Individual Explained Variance')
    ax1.grid(True, alpha=0.3)
    
    # Cumulative explained variance
    cumsum_var = np.cumsum(pca.explained_variance_ratio_)
    ax2.plot(components, cumsum_var[:n_components], 'bo-')
    ax2.axhline(y=0.9, color='r', linestyle='--', alpha=0.7, label='90%')
    ax2.axhline(y=0.95, color='orange', linestyle='--', alpha=0.7, label='95%')
    ax2.set_xlabel('Number of Components')
    ax2.set_ylabel('Cumulative Explained Variance')
    ax2.set_title('Cumulative Explained Variance')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig, (ax1, ax2)

def plot_clustering_results(X, labels_true, labels_pred, title='Clustering Results', 
                           figsize=(12, 5)):
    """
    Plot comparison antara true labels dan predicted clusters.
    
    Parameters:
    -----------
    X : array-like, shape (n_samples, 2)
        2D feature data
    labels_true : array-like
        True labels
    labels_pred : array-like
        Predicted cluster labels
    title : str
        Plot title
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, axes : matplotlib figure and axes
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    # True labels
    scatter1 = ax1.scatter(X[:, 0], X[:, 1], c=labels_true, 
                          cmap='viridis', alpha=0.7, s=50)
    ax1.set_title('True Labels')
    ax1.set_xlabel('Feature 1')
    ax1.set_ylabel('Feature 2')
    plt.colorbar(scatter1, ax=ax1)
    
    # Predicted clusters
    scatter2 = ax2.scatter(X[:, 0], X[:, 1], c=labels_pred, 
                          cmap='viridis', alpha=0.7, s=50)
    ax2.set_title('Predicted Clusters')
    ax2.set_xlabel('Feature 1')
    ax2.set_ylabel('Feature 2')
    plt.colorbar(scatter2, ax=ax2)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig, (ax1, ax2)

def plot_regression_diagnostics(y_true, y_pred, title='Regression Diagnostics', 
                               figsize=(12, 4)):
    """
    Plot diagnostic plots untuk regression: actual vs predicted dan residuals.
    
    Parameters:
    -----------
    y_true : array-like
        True values
    y_pred : array-like
        Predicted values
    title : str
        Plot title
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig, axes : matplotlib figure and axes
    """
    residuals = y_true - y_pred
    
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)
    
    # Actual vs Predicted
    ax1.scatter(y_true, y_pred, alpha=0.6)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    ax1.set_title('Actual vs Predicted')
    ax1.grid(True, alpha=0.3)
    
    # Residuals vs Predicted
    ax2.scatter(y_pred, residuals, alpha=0.6)
    ax2.axhline(y=0, color='r', linestyle='--')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Residuals')
    ax2.set_title('Residuals vs Predicted')
    ax2.grid(True, alpha=0.3)
    
    # Residuals distribution
    ax3.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    ax3.set_xlabel('Residuals')
    ax3.set_ylabel('Frequency')
    ax3.set_title('Residuals Distribution')
    ax3.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    return fig, (ax1, ax2, ax3)

def save_plot(fig, filename, dpi=300, bbox_inches='tight'):
    """
    Save plot dengan format yang konsisten.
    
    Parameters:
    -----------
    fig : matplotlib.figure.Figure
        Figure to save
    filename : str
        Output filename (with extension)
    dpi : int
        Resolution
    bbox_inches : str
        Bounding box setting
    """
    fig.savefig(filename, dpi=dpi, bbox_inches=bbox_inches, 
                facecolor='white', edgecolor='none')
    print(f"Plot saved as: {filename}")

# Set default style untuk semua plots
def set_plot_style():
    """Set consistent plotting style untuk semua visualisasi."""
    plt.style.use('default')
    
    # Customize parameters
    plt.rcParams.update({
        'figure.figsize': (8, 6),
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'axes.grid': True,
        'grid.alpha': 0.3
    })

# Initialize style saat module di-import
set_plot_style()