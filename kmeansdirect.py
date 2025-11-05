import math

def euclidean_distance(p1, p2):
    """Calculates the Euclidean distance between two points (lists or tuples)."""
    dimensions = len(p1)
    distance_sq = 0
    for i in range(dimensions):
        distance_sq += (p1[i] - p2[i]) ** 2
    return math.sqrt(distance_sq)

def k_means(dataset, k, max_iterations=100):
    """
    Performs K-Means clustering from scratch.
    
    Args:
        dataset (list of lists): The data points, e.g., [[1, 2], [1.5, 1.8], ...]
        k (int): The number of clusters.
        max_iterations (int): Max times to recalculate centroids.

    Returns:
        tuple: (centroids, clusters)
               centroids (list): The final centroid coordinates.
               clusters (dict): A dictionary where keys are cluster indices (0 to k-1)
                                and values are lists of points in that cluster.
    """
    
    # 1. Initialize centroids (simply pick the first k points from the dataset)
    centroids = dataset[:k]
    
    for _ in range(max_iterations):
        # 2. Assign points to clusters
        clusters = {i: [] for i in range(k)} # Create k empty clusters
        
        for point in dataset:
            # Find the closest centroid for this point
            distances = [euclidean_distance(point, centroid) for centroid in centroids]
            closest_centroid_index = distances.index(min(distances))
            
            # Assign point to the closest cluster
            clusters[closest_centroid_index].append(point)
            
        # 3. Update centroids
        new_centroids = []
        for i in range(k):
            cluster_points = clusters[i]
            
            # Handle empty cluster (e.g., if k is too high)
            if not cluster_points:
                new_centroids.append(centroids[i]) # Keep the old centroid
                continue
            
            # Calculate the mean of all points in the cluster
            dimensions = len(cluster_points[0])
            sums = [0] * dimensions
            for point in cluster_points:
                for dim in range(dimensions):
                    sums[dim] += point[dim]
            
            # New centroid is the average
            new_centroid = [s / len(cluster_points) for s in sums]
            new_centroids.append(new_centroid)
            
        # 4. Check for convergence (if centroids stop changing)
        if new_centroids == centroids:
            break
        
        centroids = new_centroids
        
    return centroids, clusters

# --- Example Usage ---
if __name__ == "__main__":
    # A simple 2D dataset
    # Two clear groups: one around (2, 3) and one around (8, 8)
    dataset = [
        [2, 3], [3, 4], [2, 4],  # Group 1
        [8, 9], [7, 8], [9, 9],  # Group 2
        [1, 5], [3, 3]           # Group 1
    ]
    k = 2

    final_centroids, final_clusters = k_means(dataset, k)

    print("--- 🤖 K-Means Clustering Results ---")
    print(f"\nFinal Centroids:")
    for i, centroid in enumerate(final_centroids):
        # Format centroid coordinates to 2 decimal places
        formatted_centroid = [round(coord, 2) for coord in centroid]
        print(f"  Cluster {i+1}: {formatted_centroid}")

    print("\nFinal Clusters:")
    for i, points in final_clusters.items():
        print(f"  Cluster {i+1}: {points}")