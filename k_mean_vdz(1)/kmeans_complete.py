"""
COMPLETE K-MEANS PROJECT WITH ACCURACY METRICS
Including: Learning Rate, Convergence Tracking, Model Persistence, Hyperparameter Tuning
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score, 
                           calinski_harabasz_score, homogeneity_score,
                           completeness_score, v_measure_score, adjusted_rand_score,
                           adjusted_mutual_info_score, fowlkes_mallows_score)
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV
import warnings
import os
import sys
import time
import json
import joblib
from datetime import datetime
from tqdm import tqdm
from scipy.spatial.distance import cdist
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/kmeans_project.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')

class KMeansAdvanced:
    """Advanced K-Means implementation with accuracy metrics and learning tracking"""
    
    def __init__(self, n_clusters=3, learning_rate='adaptive', random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.learning_rate = learning_rate
        self.model = None
        self.labels = None
        self.centroids_history = []
        self.inertia_history = []
        self.training_history = []
        self.best_params = {}
        self.accuracy_metrics = {}
        self.convergence_data = {}
        
    def create_dataset_with_ground_truth(self, n_samples=1000, noise=0.1):
        """Create dataset with ground truth labels for accuracy calculation"""
        logger.info("Creating dataset with ground truth labels...")
        
        np.random.seed(self.random_state)
        
        # Create 4 distinct clusters with known labels
        cluster_params = [
            {'mean': [2, 2], 'scale': 0.5, 'label': 0},
            {'mean': [8, 8], 'scale': 0.7, 'label': 1},
            {'mean': [2, 8], 'scale': 0.6, 'label': 2},
            {'mean': [8, 2], 'scale': 0.8, 'label': 3}
        ]
        
        X_list = []
        y_true_list = []
        
        for params in cluster_params:
            n_cluster_samples = n_samples // 4
            cluster_data = np.random.randn(n_cluster_samples, 2) * params['scale'] + params['mean']
            
            # Add additional features with correlations
            additional_features = np.column_stack([
                cluster_data[:, 0] * 0.3 + cluster_data[:, 1] * 0.7 + np.random.randn(n_cluster_samples) * noise,
                cluster_data[:, 0] * 0.6 - cluster_data[:, 1] * 0.4 + np.random.randn(n_cluster_samples) * noise,
                np.random.randn(n_cluster_samples) * 1.0,
                cluster_data[:, 0] * 0.4 + cluster_data[:, 1] * 0.3 + np.random.randn(n_cluster_samples) * 0.5
            ])
            
            full_data = np.column_stack([cluster_data, additional_features])
            X_list.append(full_data)
            y_true_list.append(np.full(n_cluster_samples, params['label']))
        
        X = np.vstack(X_list)
        y_true = np.hstack(y_true_list)
        
        # Shuffle data
        indices = np.random.permutation(len(X))
        X = X[indices]
        y_true = y_true[indices]
        
        self.X = X
        self.y_true = y_true
        self.feature_names = [f'Feature_{i+1}' for i in range(X.shape[1])]
        
        logger.info(f"Dataset created: {X.shape[0]} samples, {X.shape[1]} features")
        logger.info(f"True cluster distribution: {np.unique(y_true, return_counts=True)}")
        
        return X, y_true
    
    def preprocess_data(self):
        """Preprocess data with multiple scaling options"""
        logger.info("Preprocessing data...")
        
        # Split into train/test for validation
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y_true, test_size=0.2, random_state=self.random_state
        )
        
        # Apply scaling
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train = X_train_scaled
        self.X_test = X_test_scaled
        self.y_train = y_train
        self.y_test = y_test
        
        logger.info(f"Training set: {X_train_scaled.shape}, Test set: {X_test_scaled.shape}")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def calculate_clustering_accuracy(self, y_true, y_pred, X_data):
        """
        Calculate multiple accuracy metrics for clustering
        Note: Clustering doesn't have traditional accuracy like classification
        """
        metrics = {}
        
        # External metrics (require ground truth)
        try:
            metrics['adjusted_rand_score'] = adjusted_rand_score(y_true, y_pred)
            metrics['adjusted_mutual_info_score'] = adjusted_mutual_info_score(y_true, y_pred)
            metrics['homogeneity_score'] = homogeneity_score(y_true, y_pred)
            metrics['completeness_score'] = completeness_score(y_true, y_pred)
            metrics['v_measure_score'] = v_measure_score(y_true, y_pred)
            metrics['fowlkes_mallows_score'] = fowlkes_mallows_score(y_true, y_pred)
        except:
            logger.warning("Some external metrics could not be calculated")
        
        # Internal metrics (don't require ground truth)
        metrics['silhouette_score'] = silhouette_score(X_data, y_pred) if len(np.unique(y_pred)) > 1 else -1
        metrics['davies_bouldin_score'] = davies_bouldin_score(X_data, y_pred)
        metrics['calinski_harabasz_score'] = calinski_harabasz_score(X_data, y_pred)
        
        return metrics
    
    def tune_hyperparameters(self):
        """Perform hyperparameter tuning for K-Means"""
        logger.info("Performing hyperparameter tuning...")
        
        param_grid = {
            'n_clusters': [2, 3, 4, 5, 6, 7, 8],
            'init': ['k-means++', 'random'],
            'n_init': [10, 20, 30],
            'max_iter': [100, 200, 300],
            'tol': [1e-4, 1e-3, 1e-2],
            'algorithm': ['lloyd', 'elkan']
        }
        
        # Using silhouette score as the scoring metric
        grid_search = GridSearchCV(
            KMeans(random_state=self.random_state),
            param_grid,
            cv=3,
            scoring='silhouette_score',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(self.X_train)
        
        self.best_params = grid_search.best_params_
        self.best_score = grid_search.best_score_
        
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best silhouette score: {self.best_score:.4f}")
        
        return grid_search.best_estimator_
    
    def train_with_convergence_tracking(self, n_iterations=10):
        """Train K-Means while tracking convergence and learning progress"""
        logger.info("Training K-Means with convergence tracking...")
        
        self.model = KMeans(
            n_clusters=self.n_clusters,
            init='k-means++',
            n_init=1,  # Set to 1 to track individual runs
            max_iter=1,  # One iteration at a time
            random_state=self.random_state
        )
        
        # Initialize centroids
        self.model.fit(self.X_train)
        current_centroids = self.model.cluster_centers_.copy()
        self.centroids_history.append(current_centroids)
        self.inertia_history.append(self.model.inertia_)
        
        # Track learning progress
        for iteration in tqdm(range(1, n_iterations + 1), desc="Training Progress"):
            # Calculate movement of centroids
            if len(self.centroids_history) > 1:
                centroid_movement = np.mean(
                    np.linalg.norm(
                        self.centroids_history[-1] - self.centroids_history[-2],
                        axis=1
                    )
                )
                
                # Adaptive learning rate
                if self.learning_rate == 'adaptive':
                    learning_rate = 1.0 / (1.0 + 0.1 * iteration)
                else:
                    learning_rate = 1.0
                
                self.training_history.append({
                    'iteration': iteration,
                    'inertia': self.model.inertia_,
                    'centroid_movement': centroid_movement,
                    'learning_rate': learning_rate,
                    'silhouette': silhouette_score(self.X_train, self.model.labels_) if len(np.unique(self.model.labels_)) > 1 else -1
                })
            
            # Continue training
            self.model = KMeans(
                n_clusters=self.n_clusters,
                init=current_centroids,  # Start from current centroids
                n_init=1,
                max_iter=iteration + 1,
                random_state=self.random_state
            )
            self.model.fit(self.X_train)
            
            current_centroids = self.model.cluster_centers_.copy()
            self.centroids_history.append(current_centroids)
            self.inertia_history.append(self.model.inertia_)
            
            # Check convergence
            if len(self.inertia_history) > 1:
                inertia_change = abs(self.inertia_history[-1] - self.inertia_history[-2]) / self.inertia_history[-2]
                if inertia_change < 1e-4:
                    logger.info(f"Convergence reached at iteration {iteration}")
                    break
        
        self.labels = self.model.labels_
        
        # Store convergence data
        self.convergence_data = {
            'final_iteration': iteration,
            'final_inertia': self.inertia_history[-1],
            'total_centroid_movement': np.sum([
                hist['centroid_movement'] for hist in self.training_history 
                if 'centroid_movement' in hist
            ]),
            'convergence_rate': iteration / n_iterations
        }
        
        return self.model
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        logger.info("Evaluating model performance...")
        
        # Calculate all accuracy metrics
        train_metrics = self.calculate_clustering_accuracy(self.y_train, self.labels, self.X_train)
        
        # Make predictions on test set
        test_labels = self.model.predict(self.X_test)
        test_metrics = self.calculate_clustering_accuracy(self.y_test, test_labels, self.X_test)
        
        # Combine all metrics
        self.accuracy_metrics = {
            'training': train_metrics,
            'testing': test_metrics,
            'model_parameters': self.model.get_params(),
            'convergence_info': self.convergence_data
        }
        
        # Display results
        print("\n" + "="*80)
        print("MODEL ACCURACY & PERFORMANCE METRICS")
        print("="*80)
        
        print("\nTRAINING SET METRICS:")
        print("-" * 40)
        for metric, value in train_metrics.items():
            print(f"{metric:30}: {value:10.4f}")
        
        print("\nTEST SET METRICS:")
        print("-" * 40)
        for metric, value in test_metrics.items():
            print(f"{metric:30}: {value:10.4f}")
        
        print("\nCONVERGENCE INFORMATION:")
        print("-" * 40)
        for key, value in self.convergence_data.items():
            print(f"{key:25}: {value:10.4f}")
        
        print("\nMODEL PARAMETERS:")
        print("-" * 40)
        for key, value in self.model.get_params().items():
            print(f"{key:25}: {value}")
        
        print("="*80)
        
        return self.accuracy_metrics
    
    def plot_learning_curves(self):
        """Plot learning curves and convergence metrics"""
        logger.info("Creating learning curves...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        
        # 1. Inertia over iterations
        axes[0, 0].plot(range(len(self.inertia_history)), self.inertia_history, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Iteration')
        axes[0, 0].set_ylabel('Inertia (WCSS)')
        axes[0, 0].set_title('Inertia Convergence', fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Centroid movement
        movements = [h.get('centroid_movement', 0) for h in self.training_history]
        axes[0, 1].plot(range(1, len(movements) + 1), movements, 'r-', linewidth=2)
        axes[0, 1].set_xlabel('Iteration')
        axes[0, 1].set_ylabel('Centroid Movement')
        axes[0, 1].set_title('Centroid Convergence', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Learning rate schedule
        lr_values = [h.get('learning_rate', 1.0) for h in self.training_history]
        axes[0, 2].plot(range(1, len(lr_values) + 1), lr_values, 'g-', linewidth=2)
        axes[0, 2].set_xlabel('Iteration')
        axes[0, 2].set_ylabel('Learning Rate')
        axes[0, 2].set_title('Learning Rate Schedule', fontweight='bold')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Silhouette score over iterations
        silhouette_scores = [h.get('silhouette', -1) for h in self.training_history]
        axes[1, 0].plot(range(1, len(silhouette_scores) + 1), silhouette_scores, 'm-', linewidth=2)
        axes[1, 0].set_xlabel('Iteration')
        axes[1, 0].set_ylabel('Silhouette Score')
        axes[1, 0].set_title('Quality Improvement', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Cluster visualization
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(self.X_train)
        scatter = axes[1, 1].scatter(X_2d[:, 0], X_2d[:, 1], c=self.labels, 
                                     cmap='tab10', alpha=0.6, s=30)
        axes[1, 1].set_xlabel('PCA Component 1')
        axes[1, 1].set_ylabel('PCA Component 2')
        axes[1, 1].set_title(f'Clusters (K={self.n_clusters})', fontweight='bold')
        
        # 6. Metrics comparison
        metrics_to_plot = ['silhouette_score', 'davies_bouldin_score', 'calinski_harabasz_score']
        x = np.arange(len(metrics_to_plot))
        width = 0.35
        
        train_values = [self.accuracy_metrics['training'].get(m, 0) for m in metrics_to_plot]
        test_values = [self.accuracy_metrics['testing'].get(m, 0) for m in metrics_to_plot]
        
        axes[1, 2].bar(x - width/2, train_values, width, label='Train', alpha=0.8)
        axes[1, 2].bar(x + width/2, test_values, width, label='Test', alpha=0.8)
        axes[1, 2].set_xlabel('Metrics')
        axes[1, 2].set_ylabel('Score')
        axes[1, 2].set_title('Train vs Test Performance', fontweight='bold')
        axes[1, 2].set_xticks(x)
        axes[1, 2].set_xticklabels(['Silhouette', 'Davies-B.', 'Calinski-H.'])
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('visualizations/learning_curves.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        logger.info("Learning curves saved to visualizations/learning_curves.png")
    
    def save_model_and_results(self):
        """Save model, metrics, and all results"""
        logger.info("Saving model and results...")
        
        # Save model
        model_path = 'models/kmeans_model.pkl'
        joblib.dump(self.model, model_path)
        
        # Save scaler
        scaler_path = 'models/scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        
        # Save accuracy metrics
        metrics_path = 'results/accuracy_metrics.json'
        with open(metrics_path, 'w') as f:
            # Convert numpy values to Python types for JSON serialization
            def convert(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return obj
            
            json.dump(self.accuracy_metrics, f, default=convert, indent=4)
        
        # Save training history
        history_path = 'results/training_history.csv'
        history_df = pd.DataFrame(self.training_history)
        history_df.to_csv(history_path, index=False)
        
        # Generate report
        report = self.generate_report()
        report_path = 'reports/model_report.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Metrics saved to: {metrics_path}")
        logger.info(f"Training history saved to: {history_path}")
        logger.info(f"Report saved to: {report_path}")
        
        return True
    
    def generate_report(self):
        """Generate comprehensive model report"""
        report = f"""
K-MEANS CLUSTERING PROJECT REPORT
{'='*60}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Project: Complete K-Means with Accuracy Metrics

DATASET INFORMATION:
{'-'*40}
Samples (Total): {len(self.X)}
Samples (Train): {len(self.X_train)}
Samples (Test):  {len(self.X_test)}
Features:        {self.X.shape[1]}
True Clusters:   {len(np.unique(self.y_true))}

MODEL CONFIGURATION:
{'-'*40}
Number of Clusters: {self.n_clusters}
Learning Rate Type: {self.learning_rate}
Random State:       {self.random_state}
Initialization:     k-means++

TRAINING INFORMATION:
{'-'*40}
Total Iterations:    {len(self.training_history)}
Final Inertia:       {self.convergence_data['final_inertia']:.4f}
Convergence Rate:    {self.convergence_data['convergence_rate']:.2%}
Total Centroid Movement: {self.convergence_data['total_centroid_movement']:.4f}

ACCURACY METRICS (Higher is better unless noted):
{'-'*40}
"""
        # Training metrics
        report += "\nTRAINING SET:\n"
        for metric, value in self.accuracy_metrics['training'].items():
            if 'score' in metric.lower() or metric in ['adjusted_rand_score', 'v_measure_score']:
                report += f"  {metric:30}: {value:.4f}\n"
        
        report += "\nTEST SET:\n"
        for metric, value in self.accuracy_metrics['testing'].items():
            if 'score' in metric.lower() or metric in ['adjusted_rand_score', 'v_measure_score']:
                report += f"  {metric:30}: {value:.4f}\n"
        
        report += f"""
QUALITY METRICS (Interpretation):
{'-'*40}
Silhouette Score: 
  > 0.7: Strong structure    | > 0.5: Reasonable structure
  > 0.25: Weak structure     | ≤ 0: No substantial structure

Davies-Bouldin Index (Lower is better):
  < 0.5: Excellent separation | < 1.0: Good separation
  < 2.0: Acceptable separation

Calinski-Harabasz Index (Higher is better):
  Higher values indicate better defined clusters

PERFORMANCE SUMMARY:
{'-'*40}
"""
        silhouette_train = self.accuracy_metrics['training'].get('silhouette_score', -1)
        silhouette_test = self.accuracy_metrics['testing'].get('silhouette_score', -1)
        
        if silhouette_train > 0.7 and silhouette_test > 0.7:
            report += "✅ EXCELLENT: Strong clustering structure detected in both train and test sets\n"
        elif silhouette_train > 0.5 and silhouette_test > 0.5:
            report += "✅ GOOD: Reasonable clustering structure with good generalization\n"
        elif silhouette_train > 0.25:
            report += "⚠️ MODERATE: Weak clustering structure, consider feature engineering\n"
        else:
            report += "❌ POOR: No substantial clustering structure detected\n"
        
        report += f"""
RECOMMENDATIONS:
{'-'*40}
1. Model shows {'good' if silhouette_train > 0.5 else 'moderate'} clustering capability
2. {'Generalization is good' if abs(silhouette_train - silhouette_test) < 0.1 else 'Potential overfitting detected'}
3. Consider {'increasing' if self.n_clusters < 5 else 'decreasing'} number of clusters
4. {'Feature engineering may improve results' if silhouette_train < 0.5 else 'Current features work well'}
5. Next steps: Try DBSCAN or hierarchical clustering for comparison

FILES GENERATED:
{'-'*40}
1. models/kmeans_model.pkl     - Trained model
2. models/scaler.pkl           - Data scaler
3. results/accuracy_metrics.json - All accuracy metrics
4. results/training_history.csv - Training convergence data
5. visualizations/learning_curves.png - All plots
6. logs/kmeans_project.log     - Execution log

{'='*60}
PROJECT COMPLETED SUCCESSFULLY
{'='*60}
"""
        return report

def main():
    """Main execution function"""
    print("\n" + "="*80)
    print("COMPLETE K-MEANS PROJECT WITH ACCURACY METRICS")
    print("="*80)
    
    try:
        # Initialize project
        start_time = time.time()
        project = KMeansAdvanced(n_clusters=4, learning_rate='adaptive')
        
        # Step 1: Create dataset
        logger.info("Step 1: Creating dataset")
        project.create_dataset_with_ground_truth(n_samples=800)
        
        # Step 2: Preprocess data
        logger.info("Step 2: Preprocessing data")
        project.preprocess_data()
        
        # Step 3: Hyperparameter tuning (optional)
        logger.info("Step 3: Hyperparameter tuning")
        # best_model = project.tune_hyperparameters()
        # project.model = best_model
        # project.n_clusters = best_model.n_clusters
        
        # Step 4: Train with convergence tracking
        logger.info("Step 4: Training model")
        project.train_with_convergence_tracking(n_iterations=15)
        
        # Step 5: Evaluate model
        logger.info("Step 5: Evaluating model")
        metrics = project.evaluate_model()
        
        # Step 6: Create visualizations
        logger.info("Step 6: Creating visualizations")
        project.plot_learning_curves()
        
        # Step 7: Save results
        logger.info("Step 7: Saving results")
        project.save_model_and_results()
        
        # Display report
        print("\n" + "="*80)
        print("FINAL REPORT SUMMARY")
        print("="*80)
        print(project.generate_report())
        
        # Performance summary
        end_time = time.time()
        execution_time = end_time - start_time
        
        print(f"\nExecution Time: {execution_time:.2f} seconds")
        print(f"Final Training Silhouette Score: {metrics['training'].get('silhouette_score', -1):.4f}")
        print(f"Final Testing Silhouette Score: {metrics['testing'].get('silhouette_score', -1):.4f}")
        print(f"Model Accuracy (Adjusted Rand Score): {metrics['testing'].get('adjusted_rand_score', -1):.4f}")
        
        # Test model loading
        print("\n" + "="*80)
        print("MODEL LOADING TEST")
        print("="*80)
        
        loaded_model = joblib.load('models/kmeans_model.pkl')
        test_prediction = loaded_model.predict(project.X_test[:5])
        print(f"Test predictions on first 5 samples: {test_prediction}")
        print("✅ Model loading test successful!")
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}", exc_info=True)
        print(f"\n❌ Error occurred: {str(e)}")
        return False
    
    return True

if __name__ == "__main__":
    # Clear screen
    os.system('cls' if os.name == 'nt' else 'clear')
    
    # Run project
    success = main()
    
    if success:
        print("\n" + "="*80)
        print("✅ PROJECT EXECUTED SUCCESSFULLY!")
        print("="*80)
        print("\nFiles created:")
        print("1. models/kmeans_model.pkl - Trained K-Means model")
        print("2. models/scaler.pkl - Data scaler")
        print("3. results/accuracy_metrics.json - All accuracy metrics")
        print("4. visualizations/learning_curves.png - Learning curves")
        print("5. logs/kmeans_project.log - Execution logs")
        print("6. reports/model_report.txt - Complete report")
        print("\nTo load and use the model:")
        print("  import joblib")
        print("  model = joblib.load('models/kmeans_model.pkl')")
        print("  predictions = model.predict(new_data)")
    else:
        print("\n❌ Project execution failed. Check logs/kmeans_project.log for details.")