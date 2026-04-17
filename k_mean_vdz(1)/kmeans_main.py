

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
import warnings
import os
import sys
warnings.filterwarnings('ignore')

# Set display options for better terminal output
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
np.set_printoptions(precision=4, suppress=True)

class KMeansProject:
    """Complete K-Means Project Implementation"""
    
    def __init__(self):
        print("\n" + "="*70)
        print("K-MEANS CLUSTERING PROJECT - VS CODE TERMINAL (WINDOWS)")
        print("="*70)
        self.X = None
        self.features = None
        self.model = None
        self.results = {}
        
    def create_sample_data(self):
        """Create synthetic dataset for demonstration"""
        print("\n[1/7] Creating sample dataset...")
        np.random.seed(42)
        n_samples = 500
        
        # Create 4 distinct clusters
        cluster1 = np.random.randn(n_samples//4, 2) * 0.5 + [2, 2]
        cluster2 = np.random.randn(n_samples//4, 2) * 0.7 + [8, 8]
        cluster3 = np.random.randn(n_samples//4, 2) * 0.6 + [2, 8]
        cluster4 = np.random.randn(n_samples//4, 2) * 0.8 + [8, 2]
        
        X = np.vstack([cluster1, cluster2, cluster3, cluster4])
        
        # Add more features
        X = np.column_stack([
            X,
            X[:, 0] * 0.3 + X[:, 1] * 0.7 + np.random.randn(n_samples) * 0.5,
            X[:, 0] * 0.6 - X[:, 1] * 0.4 + np.random.randn(n_samples) * 0.3,
            np.random.randn(n_samples) * 1.0
        ])
        
        self.features = ['Feature_1', 'Feature_2', 'Feature_3', 'Feature_4', 'Feature_5', 'Feature_6']
        self.X = X
        
        print(f"✓ Dataset created with shape: {self.X.shape}")
        print(f"✓ Features: {self.features}")
        return self.X
    
    def preprocess_data(self):
        """Preprocess and scale the data"""
        print("\n[2/7] Preprocessing data...")
        
        # Scale features
        scaler = StandardScaler()
        self.X_scaled = scaler.fit_transform(self.X)
        
        print("✓ Data scaled using StandardScaler")
        print(f"✓ Scaled data shape: {self.X_scaled.shape}")
        return self.X_scaled
    
    def determine_optimal_clusters(self, max_k=10):
        """Find optimal number of clusters using multiple methods"""
        print("\n[3/7] Determining optimal number of clusters...")
        print("-" * 50)
        
        inertias = []
        silhouette_scores = []
        davies_bouldin_scores = []
        
        K_range = range(2, max_k + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.X_scaled)
            
            inertias.append(kmeans.inertia_)
            
            if k > 1:
                labels = kmeans.labels_
                silhouette_scores.append(silhouette_score(self.X_scaled, labels))
                davies_bouldin_scores.append(davies_bouldin_score(self.X_scaled, labels))
            
            print(f"K={k}: Inertia={kmeans.inertia_:.2f}", end="")
            if k > 1:
                print(f", Silhouette={silhouette_scores[-1]:.4f}, DB={davies_bouldin_scores[-1]:.4f}")
            else:
                print()
        
        # Find optimal K using elbow method (simplified)
        diffs = np.diff(inertias)
        diff_ratios = diffs[1:] / diffs[:-1]
        optimal_k_elbow = np.argmin(diff_ratios) + 3  # Adjust for offset
        
        # Find optimal K using silhouette score
        optimal_k_silhouette = K_range[np.argmax(silhouette_scores)]
        
        print("\n" + "="*50)
        print("OPTIMAL CLUSTER ANALYSIS RESULTS:")
        print("="*50)
        print(f"Elbow Method suggests: K = {optimal_k_elbow}")
        print(f"Silhouette Method suggests: K = {optimal_k_silhouette}")
        print(f"Davies-Bouldin Method suggests: K = {K_range[np.argmin(davies_bouldin_scores)]}")
        
        # Choose optimal K
        self.optimal_k = optimal_k_silhouette  # or use optimal_k_elbow
        print(f"\n✓ Selected K = {self.optimal_k} for clustering")
        
        return self.optimal_k
    
    def train_kmeans(self):
        """Train the K-Means model"""
        print(f"\n[4/7] Training K-Means with K={self.optimal_k}...")
        
        self.model = KMeans(
            n_clusters=self.optimal_k,
            random_state=42,
            n_init=10,
            max_iter=300,
            tol=1e-4
        )
        
        self.model.fit(self.X_scaled)
        self.labels = self.model.labels_
        self.centroids = self.model.cluster_centers_
        
        print(f"✓ Model training completed")
        print(f"✓ Cluster centroids shape: {self.centroids.shape}")
        
        return self.model
    
    def evaluate_model(self):
        """Evaluate clustering performance"""
        print("\n[5/7] Evaluating clustering performance...")
        print("-" * 50)
        
        metrics = {
            'Inertia (WCSS)': self.model.inertia_,
            'Silhouette Score': silhouette_score(self.X_scaled, self.labels),
            'Davies-Bouldin Index': davies_bouldin_score(self.X_scaled, self.labels),
            'Calinski-Harabasz Index': calinski_harabasz_score(self.X_scaled, self.labels)
        }
        
        # Display metrics in a nice table
        print("\nEVALUATION METRICS:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"{metric:25}: {value:10.4f}")
        
        # Interpretation
        print("\n" + "="*50)
        print("INTERPRETATION:")
        print("="*50)
        print("1. Inertia (WCSS): Lower is better (measures compactness)")
        print("2. Silhouette Score: Range [-1, 1], Higher is better")
        print("3. Davies-Bouldin Index: Lower is better")
        print("4. Calinski-Harabasz Index: Higher is better")
        print("-" * 50)
        
        if metrics['Silhouette Score'] > 0.7:
            print("✓ Excellent clustering structure detected!")
        elif metrics['Silhouette Score'] > 0.5:
            print("✓ Reasonable clustering structure")
        elif metrics['Silhouette Score'] > 0.25:
            print("○ Weak clustering structure")
        else:
            print("○ No substantial clustering structure")
        
        self.results['metrics'] = metrics
        return metrics
    
    def visualize_results(self):
        """Create visualizations"""
        print("\n[6/7] Creating visualizations...")
        
        # Reduce dimensions for visualization
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(self.X_scaled)
        centroids_pca = pca.transform(self.centroids)
        
        # Create figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. PCA Scatter plot
        scatter = axes[0, 0].scatter(X_pca[:, 0], X_pca[:, 1], 
                                    c=self.labels, cmap='tab10', 
                                    alpha=0.6, s=30)
        axes[0, 0].scatter(centroids_pca[:, 0], centroids_pca[:, 1],
                          marker='X', s=200, c='red', 
                          label='Centroids', edgecolors='black')
        axes[0, 0].set_title(f'K-Means Clustering (K={self.optimal_k})', fontweight='bold')
        axes[0, 0].set_xlabel('PCA Component 1')
        axes[0, 0].set_ylabel('PCA Component 2')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Cluster distribution
        unique, counts = np.unique(self.labels, return_counts=True)
        bars = axes[0, 1].bar(unique, counts, color=plt.cm.tab10(np.linspace(0, 1, len(unique))))
        axes[0, 1].set_title('Cluster Distribution', fontweight='bold')
        axes[0, 1].set_xlabel('Cluster')
        axes[0, 1].set_ylabel('Number of Points')
        axes[0, 1].set_xticks(unique)
        for bar, count in zip(bars, counts):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                           f'{count}\n({count/len(self.labels):.1%})',
                           ha='center', va='bottom', fontweight='bold')
        
        # 3. Feature importance heatmap (simplified)
        cluster_means = []
        for i in range(self.optimal_k):
            cluster_points = self.X_scaled[self.labels == i]
            cluster_means.append(cluster_points.mean(axis=0))
        
        im = axes[1, 0].imshow(cluster_means, aspect='auto', cmap='coolwarm')
        axes[1, 0].set_title('Feature Means per Cluster', fontweight='bold')
        axes[1, 0].set_xlabel('Features')
        axes[1, 0].set_ylabel('Clusters')
        axes[1, 0].set_xticks(range(len(self.features)))
        axes[1, 0].set_xticklabels([f'F{i+1}' for i in range(len(self.features))])
        plt.colorbar(im, ax=axes[1, 0])
        
        # 4. Inertia comparison for different K
        k_values = range(1, 11)
        inertias = []
        for k in k_values:
            kmeans_temp = KMeans(n_clusters=k, random_state=42)
            kmeans_temp.fit(self.X_scaled)
            inertias.append(kmeans_temp.inertia_)
        
        axes[1, 1].plot(k_values, inertias, 'bo-')
        axes[1, 1].scatter([self.optimal_k], [inertias[self.optimal_k-1]], 
                          color='red', s=100, zorder=5)
        axes[1, 1].set_title('Elbow Method: Inertia vs K', fontweight='bold')
        axes[1, 1].set_xlabel('Number of Clusters (K)')
        axes[1, 1].set_ylabel('Inertia (WCSS)')
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].annotate(f'Selected K={self.optimal_k}', 
                           xy=(self.optimal_k, inertias[self.optimal_k-1]),
                           xytext=(self.optimal_k+1, inertias[self.optimal_k-1]*1.1),
                           arrowprops=dict(arrowstyle='->', color='red'))
        
        plt.tight_layout()
        
        # Save figure
        plt.savefig('kmeans_results.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("✓ Visualizations created and saved as 'kmeans_results.png'")
    
    def generate_report(self):
        """Generate final project report"""
        print("\n[7/7] Generating final report...")
        print("="*70)
        print("\nFINAL PROJECT REPORT")
        print("="*70)
        
        report = f"""
PROJECT SUMMARY:
---------------
Dataset Information:
- Total samples: {self.X.shape[0]}
- Features: {self.X.shape[1]}
- Optimal clusters (K): {self.optimal_k}

Model Performance:
------------------
"""
        for metric, value in self.results.get('metrics', {}).items():
            report += f"- {metric}: {value:.4f}\n"
        
        report += f"""
Cluster Distribution:
--------------------
"""
        unique, counts = np.unique(self.labels, return_counts=True)
        for cluster, count in zip(unique, counts):
            report += f"- Cluster {cluster}: {count} points ({count/len(self.labels):.1%})\n"
        
        report += f"""
Interpretation:
--------------
1. Dataset successfully clustered into {self.optimal_k} distinct groups
2. Clustering quality metrics indicate {'good' if self.results.get('metrics', {}).get('Silhouette Score', 0) > 0.5 else 'moderate'} structure
3. Model is ready for further analysis or deployment

Next Steps:
----------
1. Save model using: joblib.dump(model, 'kmeans_model.pkl')
2. Use model.predict(new_data) for new predictions
3. Further analyze cluster characteristics for business insights
"""
        
        print(report)
        
        # Save report to file
        with open('kmeans_project_report.txt', 'w') as f:
            f.write(report)
        
        print("✓ Report saved as 'kmeans_project_report.txt'")
        print("="*70)
        print("\n✅ PROJECT COMPLETED SUCCESSFULLY!")
        print("="*70)
    
    def run_complete_pipeline(self):
        """Run the complete project pipeline"""
        try:
            self.create_sample_data()
            self.preprocess_data()
            self.determine_optimal_clusters()
            self.train_kmeans()
            self.evaluate_model()
            self.visualize_results()
            self.generate_report()
            
            # Save model
            import joblib
            joblib.dump(self.model, 'kmeans_model.pkl')
            print("\n✓ Model saved as 'kmeans_model.pkl'")
            
        except Exception as e:
            print(f"\n❌ Error occurred: {str(e)}")
            print("Please check your setup and try again.")

# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    # Clear screen for Windows
    os.system('cls' if os.name == 'nt' else 'clear')
    
    # Create and run project
    project = KMeansProject()
    project.run_complete_pipeline()
    
    # Ask user if they want to make predictions
    print("\n" + "="*50)
    response = input("Would you like to test predictions on new data? (yes/no): ").lower()
    
    if response == 'yes':
        print("\nGenerating test predictions...")
        
        # Create new test data
        np.random.seed(123)
        test_data = np.random.randn(10, project.X.shape[1])
        
        # Scale test data using the same scaler
        scaler = StandardScaler()
        scaler.fit(project.X)  # Fit on original data
        test_scaled = scaler.transform(test_data)
        
        # Make predictions
        predictions = project.model.predict(test_scaled)
        
        print("\nTEST PREDICTIONS:")
        print("-" * 40)
        for i, (data, pred) in enumerate(zip(test_data[:5], predictions[:5])):
            print(f"Sample {i+1}: Data[{data[0]:.2f}, {data[1]:.2f}, ...] → Cluster {pred}")
        
        print("\nPrediction test completed!")