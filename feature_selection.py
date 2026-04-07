import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns

class ImperialistCompetitiveAlgorithm:
    """
    Simplified implementation of Imperialist Competitive Algorithm for feature selection
    Based on the research paper by Carreno & Qiu
    """
    
    def __init__(self, n_countries=60, n_imperialists=15, n_epochs=30, selection_ratio=0.3):
        self.n_countries = n_countries
        self.n_imperialists = n_imperialists
        self.n_epochs = n_epochs
        self.selection_ratio = selection_ratio
        self.selected_features = None
        
    def _initialize_countries(self, n_features):
        """Initialize countries (feature subsets) randomly"""
        countries = []
        for _ in range(self.n_countries):
            # Each country represents a binary feature selection
            n_selected = max(1, int(n_features * self.selection_ratio))
            country = np.zeros(n_features, dtype=bool)
            selected_indices = np.random.choice(n_features, n_selected, replace=False)
            country[selected_indices] = True
            countries.append(country)
        return np.array(countries)
    
    def _evaluate_country(self, country, X, y):
        """Evaluate a country (feature subset) using cross-validation"""
        if not np.any(country):
            return 0.0
        
        X_selected = X[:, country]
        if X_selected.shape[1] == 0:
            return 0.0
            
        # Use SVM for evaluation as in the paper
        clf = SVC(kernel='linear', random_state=42)
        try:
            scores = cross_val_score(clf, X_selected, y, cv=3, scoring='accuracy')
            return np.mean(scores)
        except:
            return 0.0
    
    def _compete_and_evolve(self, countries, costs, X, y):
        """Implement competition and evolution mechanism"""
        # Sort countries by cost (fitness)
        sorted_indices = np.argsort(costs)[::-1]
        countries = countries[sorted_indices]
        costs = costs[sorted_indices]
        
        # Select imperialists (best countries)
        imperialists = countries[:self.n_imperialists].copy()
        colonies = countries[self.n_imperialists:].copy()
        
        # Evolve colonies towards imperialists
        for i in range(len(colonies)):
            if len(imperialists) > 0:
                # Select random imperialist
                imp_idx = np.random.randint(0, len(imperialists))
                imperialist = imperialists[imp_idx]
                
                # Move colony towards imperialist
                colony = colonies[i]
                # Probabilistic movement
                for j in range(len(colony)):
                    if np.random.random() < 0.1:  # Movement probability
                        colony[j] = imperialist[j]
                
                colonies[i] = colony
        
        # Combine and return
        new_countries = np.vstack([imperialists, colonies])
        return new_countries
    
    def fit(self, X, y):
        """Fit the ICA feature selector"""
        n_features = X.shape[1]
        
        # Initialize countries
        countries = self._initialize_countries(n_features)
        
        best_cost = 0
        best_country = None
        
        for epoch in range(self.n_epochs):
            # Evaluate all countries
            costs = np.array([self._evaluate_country(country, X, y) for country in countries])
            
            # Track best solution
            max_cost_idx = np.argmax(costs)
            if costs[max_cost_idx] > best_cost:
                best_cost = costs[max_cost_idx]
                best_country = countries[max_cost_idx].copy()
            
            # Evolve countries
            countries = self._compete_and_evolve(countries, costs, X, y)
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}: Best fitness = {best_cost:.4f}")
        
        self.selected_features = best_country
        return self
    
    def transform(self, X):
        """Transform data using selected features"""
        if self.selected_features is None:
            raise ValueError("Must fit before transform")
        return X[:, self.selected_features]
    
    def fit_transform(self, X, y):
        """Fit and transform in one step"""
        return self.fit(X, y).transform(X)

class SPDClustering:
    """
    Sample Progression Discovery clustering algorithm
    Based on the research paper by Carreno & Qiu
    """
    
    def __init__(self, correlation_threshold=0.8, min_variance=0.01):
        self.correlation_threshold = correlation_threshold
        self.min_variance = min_variance
        self.cluster_labels = None
        self.cluster_representatives = None
        
    def fit(self, X):
        """Fit SPD clustering"""
        # Calculate correlation matrix
        corr_matrix = np.corrcoef(X.T)
        
        # Initialize each feature as its own cluster
        n_features = X.shape[1]
        clusters = [[i] for i in range(n_features)]
        
        # Agglomerative clustering based on correlation
        while True:
            best_merge = None
            best_correlation = -1
            
            # Find best pair to merge
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    # Calculate average correlation between clusters
                    correlations = []
                    for feat_i in clusters[i]:
                        for feat_j in clusters[j]:
                            if not np.isnan(corr_matrix[feat_i, feat_j]):
                                correlations.append(abs(corr_matrix[feat_i, feat_j]))
                    
                    if correlations:
                        avg_corr = np.mean(correlations)
                        if avg_corr > best_correlation and avg_corr >= self.correlation_threshold:
                            best_correlation = avg_corr
                            best_merge = (i, j)
            
            # If no good merge found, stop
            if best_merge is None:
                break
            
            # Merge clusters
            i, j = best_merge
            clusters[i].extend(clusters[j])
            clusters.pop(j)
        
        # Create cluster labels
        self.cluster_labels = np.zeros(n_features, dtype=int)
        for cluster_id, cluster in enumerate(clusters):
            for feature_id in cluster:
                self.cluster_labels[feature_id] = cluster_id
        
        # Calculate cluster representatives (average)
        n_clusters = len(clusters)
        self.cluster_representatives = np.zeros((X.shape[0], n_clusters))
        
        for cluster_id, cluster in enumerate(clusters):
            cluster_data = X[:, cluster]
            self.cluster_representatives[:, cluster_id] = np.mean(cluster_data, axis=1)
        
        # Remove low variance clusters
        variances = np.var(self.cluster_representatives, axis=0)
        valid_clusters = variances >= self.min_variance
        self.cluster_representatives = self.cluster_representatives[:, valid_clusters]
        
        print(f"SPD Clustering: {n_features} features -> {self.cluster_representatives.shape[1]} clusters")
        return self
    
    def transform(self, X):
        """Transform data using cluster representatives"""
        if self.cluster_representatives is None:
            raise ValueError("Must fit before transform")
        
        # For new data, we need to recalculate cluster representatives
        # This is a simplified approach
        n_clusters = len(np.unique(self.cluster_labels))
        transformed = np.zeros((X.shape[0], n_clusters))
        
        for cluster_id in range(n_clusters):
            cluster_features = self.cluster_labels == cluster_id
            if np.any(cluster_features):
                transformed[:, cluster_id] = np.mean(X[:, cluster_features], axis=1)
        
        # Remove low variance clusters
        variances = np.var(transformed, axis=0)
        valid_clusters = variances >= self.min_variance
        return transformed[:, valid_clusters]
    
    def fit_transform(self, X, y=None):
        """Fit and transform in one step"""
        self.fit(X)
        return self.cluster_representatives

class AdvancedFeatureSelector:
    """
    Advanced feature selection combining multiple methods from the research paper
    """
    
    def __init__(self):
        self.methods = {
            'ica': ImperialistCompetitiveAlgorithm(),
            'spd': SPDClustering(),
            'univariate': SelectKBest(f_classif, k=50),
            'mutual_info': SelectKBest(mutual_info_classif, k=50),
            'pca': PCA(n_components=0.95)
        }
        self.results = {}
        
    def compare_methods(self, X, y, method_names=None):
        """Compare different feature selection methods"""
        if method_names is None:
            method_names = list(self.methods.keys())
        
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        results = {}
        
        for method_name in method_names:
            print(f"\nTesting {method_name.upper()} method...")
            
            try:
                method = self.methods[method_name]
                
                if method_name in ['ica', 'spd']:
                    X_transformed = method.fit_transform(X_scaled, y)
                else:
                    X_transformed = method.fit_transform(X_scaled, y)
                
                # Evaluate with Random Forest and SVM
                rf_scores = self._evaluate_features(X_transformed, y, 'rf')
                svm_scores = self._evaluate_features(X_transformed, y, 'svm')
                
                results[method_name] = {
                    'n_features': X_transformed.shape[1],
                    'rf_auc': np.mean(rf_scores),
                    'rf_std': np.std(rf_scores),
                    'svm_auc': np.mean(svm_scores),
                    'svm_std': np.std(svm_scores),
                    'transformer': method
                }
                
                print(f"  Features: {X_transformed.shape[1]}")
                print(f"  RF AUC: {np.mean(rf_scores):.4f} ± {np.std(rf_scores):.4f}")
                print(f"  SVM AUC: {np.mean(svm_scores):.4f} ± {np.std(svm_scores):.4f}")
                
            except Exception as e:
                print(f"  Error with {method_name}: {e}")
                results[method_name] = None
        
        self.results = results
        return results
    
    def _evaluate_features(self, X, y, classifier_type='rf'):
        """Evaluate feature set using cross-validation"""
        if classifier_type == 'rf':
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
        else:  # svm
            clf = SVC(kernel='linear', probability=True, random_state=42)
        
        scores = cross_val_score(clf, X, y, cv=5, scoring='roc_auc')
        return scores
    
    def plot_comparison(self):
        """Plot comparison of feature selection methods"""
        if not self.results:
            print("No results to plot. Run compare_methods first.")
            return
        
        # Prepare data for plotting
        methods = []
        rf_aucs = []
        svm_aucs = []
        n_features = []
        
        for method, result in self.results.items():
            if result is not None:
                methods.append(method.upper())
                rf_aucs.append(result['rf_auc'])
                svm_aucs.append(result['svm_auc'])
                n_features.append(result['n_features'])
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # AUC comparison
        x = np.arange(len(methods))
        width = 0.35
        
        ax1.bar(x - width/2, rf_aucs, width, label='Random Forest', alpha=0.8)
        ax1.bar(x + width/2, svm_aucs, width, label='SVM', alpha=0.8)
        ax1.set_xlabel('Feature Selection Method')
        ax1.set_ylabel('AUC Score')
        ax1.set_title('Classifier Performance by Feature Selection Method')
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Number of features
        ax2.bar(methods, n_features, alpha=0.8, color='green')
        ax2.set_xlabel('Feature Selection Method')
        ax2.set_ylabel('Number of Features')
        ax2.set_title('Number of Selected Features')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('/Users/jayadevjigajinni/Desktop/Rakshu_Project/feature_selection_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def get_best_method(self):
        """Get the best performing feature selection method"""
        if not self.results:
            return None
        
        best_method = None
        best_score = 0
        
        for method, result in self.results.items():
            if result is not None:
                # Use average of RF and SVM AUC
                avg_score = (result['rf_auc'] + result['svm_auc']) / 2
                if avg_score > best_score:
                    best_score = avg_score
                    best_method = method
        
        return best_method, self.results[best_method] if best_method else None

def main():
    """Test the advanced feature selection methods"""
    # Load the preeclampsia dataset
    try:
        data = pd.read_csv('/Users/jayadevjigajinni/Desktop/Rakshu_Project/preeclampsia_dataset.csv')
    except FileNotFoundError:
        print("Dataset not found. Please run data_generator.py first.")
        return
    
    # Prepare features and target
    feature_columns = ['Age', 'Height', 'Weight', 'BMI', 'Gravidity', 
                      'Systolic_BP', 'Diastolic_BP', 'Mean_UtA_PI', 
                      'Left_Side_PI', 'Right_Side_PI']
    
    X = data[feature_columns].values
    y = data['Preeclampsia'].values
    
    print("Advanced Feature Selection for Preeclampsia Detection")
    print("=" * 60)
    print(f"Dataset shape: {X.shape}")
    print(f"Positive cases: {np.sum(y)} ({np.mean(y)*100:.1f}%)")
    
    # Initialize and run comparison
    selector = AdvancedFeatureSelector()
    
    # Compare methods (excluding PCA for this small dataset)
    results = selector.compare_methods(X, y, ['ica', 'spd', 'univariate', 'mutual_info'])
    
    # Plot results
    selector.plot_comparison()
    
    # Get best method
    best_method, best_result = selector.get_best_method()
    if best_method:
        print(f"\nBest performing method: {best_method.upper()}")
        print(f"Average AUC: {(best_result['rf_auc'] + best_result['svm_auc'])/2:.4f}")
        print(f"Number of features: {best_result['n_features']}")

if __name__ == "__main__":
    main()