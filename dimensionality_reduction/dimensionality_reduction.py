# Program Dimensionality Reduction menggunakan PCA dan t-SNE
# Dataset: Digits dataset dari scikit-learn (64D -> 2D/3D)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE, MDS, Isomap
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import time
import warnings
warnings.filterwarnings('ignore')

def plot_2d_scatter(X_2d, y, title, ax=None):
    """Plot 2D scatter dengan color coding berdasarkan labels"""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='tab10', alpha=0.7, s=30)
    ax.set_title(title)
    ax.set_xlabel('Component 1')
    ax.set_ylabel('Component 2')
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Digit')
    
    return ax

def evaluate_clustering(X_reduced, y_true, n_clusters=10):
    """Evaluasi kualitas clustering pada data yang sudah di-reduce"""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_reduced)
    
    ari = adjusted_rand_score(y_true, cluster_labels)
    sil = silhouette_score(X_reduced, cluster_labels)
    
    return ari, sil, cluster_labels

def main():
    print("=== PROGRAM DIMENSIONALITY REDUCTION: PCA & t-SNE ===\n")
    
    # 1. Load dataset
    print("1. Loading dataset Digits...")
    digits = load_digits()
    X = digits.data      # 64 dimensions (8x8 pixels)
    y = digits.target    # 10 classes (0-9)
    
    print(f"Original data shape: {X.shape}")
    print(f"Number of samples: {X.shape[0]:,}")
    print(f"Original dimensions: {X.shape[1]} (8x8 pixels)")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Data range: [{X.min():.1f}, {X.max():.1f}]")
    
    # 2. Data preprocessing
    print("\n2. Preprocessing data...")
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"Scaled data - Mean: {X_scaled.mean():.4f}, Std: {X_scaled.std():.4f}")
    
    # 3. Principal Component Analysis (PCA)
    print("\n3. Principal Component Analysis (PCA):")
    
    # Full PCA untuk analisis variance
    print("   a. Analisis Explained Variance...")
    pca_full = PCA()
    X_pca_full = pca_full.fit_transform(X_scaled)
    
    # Explained variance ratio
    explained_var = pca_full.explained_variance_ratio_
    cumsum_var = np.cumsum(explained_var)
    
    print(f"   Top 10 components explain {cumsum_var[9]:.3f} ({cumsum_var[9]*100:.1f}%) of variance")
    
    # Find components for different variance thresholds
    n_90 = np.argmax(cumsum_var >= 0.90) + 1
    n_95 = np.argmax(cumsum_var >= 0.95) + 1
    n_99 = np.argmax(cumsum_var >= 0.99) + 1
    
    print(f"   Components needed:")
    print(f"     90% variance: {n_90}/64 components")
    print(f"     95% variance: {n_95}/64 components") 
    print(f"     99% variance: {n_99}/64 components")
    
    # PCA ke berbagai dimensi
    dimensions = [2, 3, 10, 20, 30]
    pca_results = {}
    
    print("   b. PCA ke berbagai dimensi...")
    for n_comp in dimensions:
        pca = PCA(n_components=n_comp, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        
        # Evaluasi clustering quality
        ari, sil, _ = evaluate_clustering(X_pca, y)
        
        # Explained variance
        var_explained = pca.explained_variance_ratio_.sum()
        
        pca_results[n_comp] = {
            'data': X_pca,
            'explained_variance': var_explained,
            'ari_score': ari,
            'silhouette_score': sil,
            'pca_obj': pca
        }
        
        print(f"     PCA {n_comp}D: {var_explained:.3f} variance, "
              f"ARI: {ari:.3f}, Silhouette: {sil:.3f}")
    
    # 4. t-Distributed Stochastic Neighbor Embedding (t-SNE)
    print("\n4. t-SNE (t-Distributed Stochastic Neighbor Embedding):")
    
    # t-SNE dengan berbagai perplexity
    perplexities = [5, 30, 50]
    tsne_results = {}
    
    print("   Testing different perplexities...")
    for perp in perplexities:
        print(f"   Running t-SNE dengan perplexity={perp}...")
        start_time = time.time()
        
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42, 
                   max_iter=1000, learning_rate='auto', init='pca')
        X_tsne = tsne.fit_transform(X_scaled)
        
        elapsed = time.time() - start_time
        
        # Evaluasi clustering
        ari, sil, _ = evaluate_clustering(X_tsne, y)
        
        tsne_results[perp] = {
            'data': X_tsne,
            'ari_score': ari,
            'silhouette_score': sil,
            'time': elapsed
        }
        
        print(f"     Perplexity {perp}: ARI={ari:.3f}, Silhouette={sil:.3f}, "
              f"Time={elapsed:.1f}s")
    
    # 5. Perbandingan metode lain
    print("\n5. Perbandingan metode Dimensionality Reduction lainnya:")
    
    other_methods = {
        'Truncated SVD': TruncatedSVD(n_components=2, random_state=42),
        'MDS': MDS(n_components=2, random_state=42),
        'Isomap': Isomap(n_components=2, n_neighbors=10)
    }
    
    other_results = {}
    
    for name, method in other_methods.items():
        print(f"   Running {name}...")
        start_time = time.time()
        
        try:
            X_reduced = method.fit_transform(X_scaled)
            elapsed = time.time() - start_time
            
            # Evaluasi clustering
            ari, sil, _ = evaluate_clustering(X_reduced, y)
            
            other_results[name] = {
                'data': X_reduced,
                'ari_score': ari,
                'silhouette_score': sil,
                'time': elapsed
            }
            
            print(f"     {name}: ARI={ari:.3f}, Silhouette={sil:.3f}, Time={elapsed:.1f}s")
            
        except Exception as e:
            print(f"     {name}: Error - {str(e)}")
    
    # 6. Evaluasi impact pada classification
    print("\n6. Impact pada Classification Performance:")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Baseline: klasifikasi pada data original
    svm_original = SVC(kernel='rbf', C=10, gamma=0.001, random_state=42)
    svm_original.fit(X_train, y_train)
    y_pred_original = svm_original.predict(X_test)
    accuracy_original = accuracy_score(y_test, y_pred_original)
    
    print(f"   Baseline (64D): {accuracy_original:.4f} ({accuracy_original*100:.1f}%)")
    
    # Test pada berbagai dimensi PCA
    classification_results = {}
    
    for n_comp in [2, 5, 10, 20, 30]:
        pca = PCA(n_components=n_comp, random_state=42)
        X_train_pca = pca.fit_transform(X_train)
        X_test_pca = pca.transform(X_test)
        
        svm_pca = SVC(kernel='rbf', C=10, gamma=0.001, random_state=42)
        svm_pca.fit(X_train_pca, y_train)
        y_pred_pca = svm_pca.predict(X_test_pca)
        accuracy_pca = accuracy_score(y_test, y_pred_pca)
        
        var_explained = pca.explained_variance_ratio_.sum()
        
        classification_results[n_comp] = {
            'accuracy': accuracy_pca,
            'variance_explained': var_explained,
            'accuracy_loss': accuracy_original - accuracy_pca
        }
        
        print(f"   PCA {n_comp}D: {accuracy_pca:.4f} ({accuracy_pca*100:.1f}%), "
              f"Loss: {accuracy_original - accuracy_pca:.4f}, Variance: {var_explained:.3f}")
    
    # 7. Analisis Principal Components
    print("\n7. Analisis Principal Components:")
    
    pca_2d = PCA(n_components=2, random_state=42)
    pca_2d.fit(X_scaled)
    
    print("   First 2 Principal Components:")
    print(f"   PC1 explains {pca_2d.explained_variance_ratio_[0]:.3f} ({pca_2d.explained_variance_ratio_[0]*100:.1f}%) variance")
    print(f"   PC2 explains {pca_2d.explained_variance_ratio_[1]:.3f} ({pca_2d.explained_variance_ratio_[1]*100:.1f}%) variance")
    print(f"   Together: {pca_2d.explained_variance_ratio_.sum():.3f} ({pca_2d.explained_variance_ratio_.sum()*100:.1f}%)")
    
    # Visualisasi principal components sebagai images
    print("   Visualizing principal components as 8x8 images...")
    
    # 8. Comprehensive Visualization
    print("\n8. Creating comprehensive visualizations...")
    
    try:
        # Figure 1: Explained Variance Analysis
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Plot 1: Scree plot (explained variance)
        axes[0, 0].plot(range(1, 21), explained_var[:20], 'bo-')
        axes[0, 0].set_xlabel('Principal Component')
        axes[0, 0].set_ylabel('Explained Variance Ratio')
        axes[0, 0].set_title('Scree Plot (First 20 Components)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Cumulative explained variance
        axes[0, 1].plot(range(1, 65), cumsum_var, 'ro-')
        axes[0, 1].axhline(y=0.9, color='g', linestyle='--', label='90%')
        axes[0, 1].axhline(y=0.95, color='orange', linestyle='--', label='95%')
        axes[0, 1].axhline(y=0.99, color='purple', linestyle='--', label='99%')
        axes[0, 1].set_xlabel('Number of Components')
        axes[0, 1].set_ylabel('Cumulative Explained Variance')
        axes[0, 1].set_title('Cumulative Explained Variance')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: PCA 2D
        scatter1 = axes[0, 2].scatter(pca_results[2]['data'][:, 0], 
                                     pca_results[2]['data'][:, 1], 
                                     c=y, cmap='tab10', alpha=0.7, s=20)
        axes[0, 2].set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.2%})')
        axes[0, 2].set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.2%})')
        axes[0, 2].set_title('PCA 2D Projection')
        
        # Plot 4: t-SNE comparison
        best_tsne = max(tsne_results.keys(), key=lambda x: tsne_results[x]['ari_score'])
        scatter2 = axes[1, 0].scatter(tsne_results[best_tsne]['data'][:, 0],
                                     tsne_results[best_tsne]['data'][:, 1],
                                     c=y, cmap='tab10', alpha=0.7, s=20)
        axes[1, 0].set_xlabel('t-SNE 1')
        axes[1, 0].set_ylabel('t-SNE 2')
        axes[1, 0].set_title(f't-SNE (perplexity={best_tsne})')
        
        # Plot 5: Method comparison (ARI scores)
        methods = ['PCA 2D', f't-SNE (p={best_tsne})'] + list(other_results.keys())
        ari_scores = [pca_results[2]['ari_score'], tsne_results[best_tsne]['ari_score']]
        ari_scores.extend([other_results[name]['ari_score'] for name in other_results.keys()])
        
        axes[1, 1].bar(methods, ari_scores, alpha=0.7)
        axes[1, 1].set_ylabel('ARI Score')
        axes[1, 1].set_title('Method Comparison (ARI)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Plot 6: Classification accuracy vs dimensions
        dims = list(classification_results.keys())
        accs = [classification_results[d]['accuracy'] for d in dims]
        
        axes[1, 2].plot(dims, accs, 'go-', label='PCA Accuracy')
        axes[1, 2].axhline(y=accuracy_original, color='r', linestyle='--', 
                          label=f'Original ({accuracy_original:.3f})')
        axes[1, 2].set_xlabel('PCA Dimensions')
        axes[1, 2].set_ylabel('Classification Accuracy')
        axes[1, 2].set_title('Accuracy vs Dimensionality')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Figure 2: Principal Components as Images
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        
        # Show first 8 principal components as 8x8 images
        components = pca_full.components_[:8]  # First 8 PCs
        
        for i in range(8):
            ax = axes[i//4, i%4]
            # Reshape component to 8x8 and plot
            component_image = components[i].reshape(8, 8)
            im = ax.imshow(component_image, cmap='RdBu_r')
            ax.set_title(f'PC{i+1}\n({explained_var[i]:.2%} var)')
            ax.axis('off')
            
        plt.suptitle('Principal Components as 8x8 Images')
        plt.tight_layout()
        plt.show()
        
        # Figure 3: Sample reconstruction
        fig, axes = plt.subplots(3, 6, figsize=(12, 6))
        
        # Original vs reconstructed with different PCA dimensions
        sample_idx = 42  # Sample digit to reconstruct
        original_sample = X[sample_idx].reshape(8, 8)
        
        pca_dims = [1, 2, 5, 10, 20, 64]
        
        for i, n_dim in enumerate(pca_dims):
            if n_dim == 64:
                reconstructed = X[sample_idx]
            else:
                pca_recon = PCA(n_components=n_dim, random_state=42)
                X_recon = pca_recon.fit_transform(X_scaled)
                reconstructed_scaled = pca_recon.inverse_transform(X_recon[sample_idx:sample_idx+1])
                reconstructed = scaler.inverse_transform(reconstructed_scaled)[0]
            
            # Original
            axes[0, i].imshow(original_sample, cmap='gray')
            axes[0, i].set_title(f'Original\n(Digit {y[sample_idx]})')
            axes[0, i].axis('off')
            
            # Reconstructed
            axes[1, i].imshow(reconstructed.reshape(8, 8), cmap='gray')
            axes[1, i].set_title(f'{n_dim}D PCA')
            axes[1, i].axis('off')
            
            # Difference
            diff = np.abs(original_sample - reconstructed.reshape(8, 8))
            axes[2, i].imshow(diff, cmap='Reds')
            axes[2, i].set_title(f'|Difference|')
            axes[2, i].axis('off')
        
        plt.suptitle('PCA Reconstruction Quality')
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Visualization error: {e}")
    
    # 9. Clustering analysis pada reduced data
    print("\n9. Clustering Analysis pada Reduced Data:")
    
    # Bandingkan clustering pada different representations
    clustering_comparison = {
        'Original (64D)': X_scaled,
        'PCA 2D': pca_results[2]['data'],
        'PCA 10D': pca_results[10]['data'],
        'PCA 30D': pca_results[30]['data'],
        f't-SNE (p={best_tsne})': tsne_results[best_tsne]['data']
    }
    
    print("   Clustering quality comparison:")
    for name, data in clustering_comparison.items():
        ari, sil, cluster_labels = evaluate_clustering(data, y)
        print(f"   {name:15s}: ARI={ari:.3f}, Silhouette={sil:.3f}")
    
    # 10. Optimal dimensionality analysis
    print("\n10. Optimal Dimensionality Analysis:")
    
    # Find elbow point for PCA
    dimensions_range = range(1, 51)
    explained_variances = []
    
    for n_dim in dimensions_range:
        pca_temp = PCA(n_components=n_dim, random_state=42)
        pca_temp.fit(X_scaled)
        explained_variances.append(pca_temp.explained_variance_ratio_.sum())
    
    # Calculate elbow using second derivative
    explained_variances = np.array(explained_variances)
    second_derivative = np.diff(explained_variances, 2)
    elbow_point = np.argmax(second_derivative) + 2  # +2 because of diff
    
    print(f"   Elbow point analysis:")
    print(f"   Suggested optimal dimensions: {elbow_point}")
    print(f"   Variance explained at elbow: {explained_variances[elbow_point-1]:.3f}")
    
    # 11. Computational efficiency analysis
    print("\n11. Computational Efficiency Analysis:")
    
    print("   Method execution times:")
    print(f"   PCA 2D: <1s (very fast)")
    for perp in tsne_results:
        print(f"   t-SNE (p={perp}): {tsne_results[perp]['time']:.1f}s")
    for name in other_results:
        print(f"   {name}: {other_results[name]['time']:.1f}s")
    
    # 12. Recommendations
    print("\n12. Recommendations & Summary:")
    
    # Find best methods based on different criteria
    best_clustering_method = max(clustering_comparison.keys(), 
                                key=lambda x: evaluate_clustering(clustering_comparison[x], y)[0])
    
    best_classification_dim = max(classification_results.keys(),
                                 key=lambda x: classification_results[x]['accuracy'])
    
    print(f"   • Best for visualization: t-SNE (perplexity={best_tsne})")
    print(f"   • Best for clustering: {best_clustering_method}")
    print(f"   • Best for classification: PCA {best_classification_dim}D")
    print(f"   • Most efficient: PCA (fastest computation)")
    
    print(f"\n   Dimensionality Reduction Summary:")
    print(f"   • Original 64D can be reduced to ~{n_90}D (90% variance)")
    print(f"   • Classification works well with {best_classification_dim}+ dimensions")
    print(f"   • t-SNE excellent for 2D visualization but slow")
    print(f"   • PCA is interpretable, fast, and effective")
    
    print(f"\n   Use cases:")
    print(f"   • Data visualization → t-SNE")
    print(f"   • Feature reduction → PCA")
    print(f"   • Clustering analysis → PCA {n_90}D")
    print(f"   • Classification → PCA {best_classification_dim}D")
    
    print("\n=== PROGRAM SELESAI ===")

if __name__ == "__main__":
    main()
