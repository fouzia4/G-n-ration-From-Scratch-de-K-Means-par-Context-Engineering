import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs  # Uniquement pour générer un jeu de données test


class KMeansFromScratch:
    """
    Implémentation manuelle de l'algorithme K-Means.
    
    Paramètres:
    -----------
    k : int
        Nombre de clusters
    max_iters : int
        Nombre maximum d'itérations
    tol : float
        Tolérance pour la convergence (variation minimale des centroïdes)
    random_state : int ou None
        Pour la reproductibilité des résultats
    """
    
    def __init__(self, k=3, max_iters=100, tol=1e-4, random_state=None):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels = None
        self.inertia_ = None
        
    def _initialize_centroids(self, X):
        """
        Étape 1: Initialisation des centroïdes
        Méthode: On choisit k points aléatoires parmi les données (initialisation intelligente)
        
        Pourquoi? Évite les problèmes de centroïdes isolés et accélère la convergence.
        """
        if self.random_state:
            np.random.seed(self.random_state)
        
        n_samples = X.shape[0]
        # Sélectionne k indices aléatoires uniques
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        centroids = X[random_indices]
        return centroids
    
    def _compute_distances(self, X, centroids):
        """
        Étape 2: Calcul des distances euclidiennes
        Distance entre chaque point et chaque centroïde: d = sqrt(∑(x_i - c_i)²)
        
        Optimisation: On évite la boucle explicite en utilisant la broadcasting de NumPy
        Formule vectorisée: ||X - C||² = somme des carrés des différences
        """
        # X shape: (n_samples, n_features)
        # centroids shape: (k, n_features)
        # Résultat shape: (n_samples, k)
        
        # Méthode efficace: norme euclidienne via produit scalaire
        # dist = sqrt((X - C)²) = sqrt(||X||² + ||C||² - 2*X.C^T)
        X_squared = np.sum(X**2, axis=1).reshape(-1, 1)  # (n_samples, 1)
        C_squared = np.sum(centroids**2, axis=1)  # (k,)
        dot_product = np.dot(X, centroids.T)  # (n_samples, k)
        
        distances = np.sqrt(X_squared + C_squared - 2 * dot_product)
        
        # Alternative avec boucle (plus lente mais pédagogique):
        # distances = np.zeros((X.shape[0], len(centroids)))
        # for i, point in enumerate(X):
        #     for j, centroid in enumerate(centroids):
        #         distances[i, j] = np.sqrt(np.sum((point - centroid)**2))
        
        return distances
    
    def _assign_clusters(self, distances):
        """
        Étape 3: Affectation des points aux clusters
        Chaque point va au centroïde le plus proche (distance minimale)
        
        Retourne: labels (0 à k-1) pour chaque point
        """
        labels = np.argmin(distances, axis=1)
        return labels
    
    def _update_centroids(self, X, labels):
        """
        Étape 4: Mise à jour des centroïdes
        Nouveau centroïde = moyenne de tous les points du cluster
        
        Formule: c_j = (1/|S_j|) * ∑_{x_i ∈ S_j} x_i
        """
        new_centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            # Points appartenant au cluster i
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = np.mean(cluster_points, axis=0)
            else:
                # Si cluster vide, on réinitialise aléatoirement
                random_idx = np.random.choice(X.shape[0])
                new_centroids[i] = X[random_idx]
        return new_centroids
    
    def _check_convergence(self, old_centroids, new_centroids):
        """
        Étape 5: Vérification de la convergence
        On compare la variation des centroïdes avec la tolérance définie
        """
        centroid_shift = np.sum((new_centroids - old_centroids)**2)
        return centroid_shift < self.tol
    
    def _compute_inertia(self, X, labels, centroids):
        """
        Calcul de l'inertie (somme des distances au carré des points à leur centroïde)
        Valeur à minimiser: mesure la compacité des clusters
        """
        inertia = 0
        for i in range(self.k):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - centroids[i])**2)
        return inertia
    
    def fit(self, X):
        """
        Exécute l'algorithme K-Means complet
        
        Étapes:
        1. Initialisation des centroïdes
        2. Pour chaque itération:
           a. Calcul des distances (tous points → tous centroïdes)
           b. Attribution des clusters
           c. Mise à jour des centroïdes
           d. Test de convergence
        """
        # Initialisation
        self.centroids = self._initialize_centroids(X)
        
        for iteration in range(self.max_iters):
            # Sauvegarde des centroïdes précédents pour la convergence
            old_centroids = self.centroids.copy()
            
            # Calcul des distances (étape 2)
            distances = self._compute_distances(X, self.centroids)
            
            # Attribution des clusters (étape 3)
            self.labels = self._assign_clusters(distances)
            
            # Mise à jour des centroïdes (étape 4)
            self.centroids = self._update_centroids(X, self.labels)
            
            # Vérification de la convergence (étape 5)
            if self._check_convergence(old_centroids, self.centroids):
                print(f"Convergence atteinte à l'itération {iteration + 1}")
                break
        
        # Calcul de l'inertie finale
        self.inertia_ = self._compute_inertia(X, self.labels, self.centroids)
        print(f"K-Means terminé. Inertie finale: {self.inertia_:.2f}")
        
        return self
    
    def predict(self, X):
        """
        Prédiction: attribue chaque nouveau point au cluster le plus proche
        """
        distances = self._compute_distances(X, self.centroids)
        return np.argmin(distances, axis=1)


def generate_synthetic_data(n_samples=300, n_features=2, centers=3, cluster_std=0.8, random_state=42):
    """
    Génère un jeu de données synthétique pour tester K-Means
    """
    X, y_true = make_blobs(n_samples=n_samples, n_features=n_features, centers=centers,
                           cluster_std=cluster_std, random_state=random_state)
    return X, y_true


def visualize_clusters(X, labels, centroids, inertia, title="Résultat du clustering K-Means"):
    """
    Visualisation 2D des clusters et des centroïdes
    """
    plt.figure(figsize=(12, 5))
    
    # Graphique 1: Clustering final
    plt.subplot(1, 2, 1)
    unique_labels = np.unique(labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
    
    for k, color in zip(unique_labels, colors):
        mask = labels == k
        plt.scatter(X[mask, 0], X[mask, 1], c=[color], label=f'Cluster {k}', alpha=0.6, s=50)
    
    # Tracer les centroïdes
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, 
                edgecolors='black', linewidth=2, label='Centroïdes')
    plt.title(title)
    plt.xlabel('Caractéristique 1')
    plt.ylabel('Caractéristique 2')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Graphique 2: Évolution de l'inertie (optionnel - à adapter si on stocke l'historique)
    plt.subplot(1, 2, 2)
    plt.text(0.1, 0.5, f'Inertie finale: {inertia:.2f}\nNombre de clusters: {len(unique_labels)}\nPoints: {len(X)}',
             fontsize=14, bbox=dict(facecolor='lightblue', alpha=0.5))
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()


def visualize_kmeans_iterations(X, k, max_iters=10):
    """
    Visualisation pas à pas du processus d'apprentissage
    """
    kmeans = KMeansFromScratch(k=k, max_iters=max_iters, random_state=42)
    
    # Initialisation
    centroids = kmeans._initialize_centroids(X)
    
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    for idx in range(min(max_iters, 10)):
        # Calcul des distances
        distances = kmeans._compute_distances(X, centroids)
        # Attribution
        labels = kmeans._assign_clusters(distances)
        
        # Visualisation
        ax = axes[idx]
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for k_label, color in zip(unique_labels, colors):
            mask = labels == k_label
            ax.scatter(X[mask, 0], X[mask, 1], c=[color], alpha=0.6, s=30)
        
        ax.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=100, 
                  edgecolors='black', linewidth=1.5)
        ax.set_title(f"Itération {idx + 1}")
        ax.grid(True, alpha=0.3)
        
        # Mise à jour
        new_centroids = kmeans._update_centroids(X, labels)
        if kmeans._check_convergence(centroids, new_centroids) and idx > 0:
            print(f"Convergence à l'itération {idx + 1}")
            break
        centroids = new_centroids
    
    plt.suptitle("Visualisation de l'apprentissage K-Means (itérations)", fontsize=16)
    plt.tight_layout()
    plt.show()


def main():
    """
    Fonction principale - Démonstration complète
    """
    print("=" * 60)
    print("IMPLEMENTATION DE K-MEANS FROM SCRATCH")
    print("=" * 60)
    
    # 1. Génération des données
    print("\n1. Génération des données synthétiques...")
    X, y_true = generate_synthetic_data(n_samples=300, n_features=2, centers=3)
    print(f"   - Nombre d'échantillons: {X.shape[0]}")
    print(f"   - Nombre de features: {X.shape[1]}")
    
    # 2. Création et entraînement du modèle
    print("\n2. Entraînement du modèle K-Means...")
    kmeans = KMeansFromScratch(k=3, max_iters=100, tol=1e-4, random_state=42)
    kmeans.fit(X)
    
    # 3. Affichage des résultats
    print("\n3. Résultats:")
    print(f"   - Inertie finale: {kmeans.inertia_:.2f}")
    print(f"   - Distribution des clusters:")
    unique, counts = np.unique(kmeans.labels, return_counts=True)
    for k, count in zip(unique, counts):
        print(f"     * Cluster {k}: {count} points")
    
    # 4. Visualisation
    print("\n4. Visualisation des clusters...")
    visualize_clusters(X, kmeans.labels, kmeans.centroids, kmeans.inertia_)
    
    # 5. Visualisation des itérations
    print("\n5. Visualisation pas à pas (optionnel)...")
    visualize_kmeans_iterations(X, k=3, max_iters=8)
    
    # 6. Interprétation des résultats
    print("\n" + "=" * 60)
    print("INTERPRETATION DES RESULTATS")
    print("=" * 60)
    print("""
    L'algorithme K-Means a réussi à:
    1. Séparer les données en 3 groupes distincts
    2. Les centroïdes (croix rouges) se trouvent au centre de chaque cluster
    3. L'inertie mesure la compacité des clusters (plus elle est faible, mieux c'est)
    
    Limitations à connaître:
    - Sensible à l'initialisation des centroïdes
    - Nécessite de connaître k à l'avance (nombre de clusters)
    - Suppose des clusters sphériques et de tailles similaires
    - Peut converger vers un minimum local
    
    Pour améliorer:
    - Méthode des coudes pour trouver le bon k
    - Initialisation K-Means++ (plus robuste)
    - Plusieurs initialisations aléatoires
    """)
    
    # 7. Exemple de prédiction sur de nouveaux points
    print("\n6. Prédiction sur de nouveaux points...")
    new_points = np.array([[2, 2], [-2, -2], [5, 5]])
    predictions = kmeans.predict(new_points)
    for point, pred in zip(new_points, predictions):
        print(f"   Point {point} → Cluster {pred}")


if __name__ == "__main__":
    main()