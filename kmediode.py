import math
import random

def manhattan_distance(p1, p2):
    """Calculates the Manhattan distance between two points (lists or tuples)."""
    dimensions = len(p1)
    distance = 0
    for i in range(dimensions):
        distance += abs(p1[i] - p2[i])
    return distance

def assign_points_to_medoids(dataset, medoids):
    """Assigns each point in the dataset to the closest medoid using Manhattan distance."""
    k = len(medoids)
    clusters = {i: [] for i in range(k)}
    
    for point in dataset:
        # Use manhattan_distance here
        distances = [manhattan_distance(point, medoid) for medoid in medoids]
        closest_medoid_index = distances.index(min(distances))
        clusters[closest_medoid_index].append(point)
    return clusters

def calculate_total_cost(dataset, medoids):
    """Calculates the total cost (sum of distances) of the current clusters."""
    clusters = assign_points_to_medoids(dataset, medoids)
    total_cost = 0
    for i, medoid in enumerate(medoids):
        for point in clusters[i]:
            # Use manhattan_distance here
            total_cost += manhattan_distance(point, medoid)
    return total_cost

def k_medoids_manhattan(dataset, k, max_iterations=100):
    """
    Performs K-Medoids clustering from scratch using Manhattan distance.
    
    Args:
        dataset (list of lists): The data points.
        k (int): The number of clusters.
        max_iterations (int): Max attempts to swap medoids.

    Returns:
        tuple: (medoids, clusters)
               medoids (list): The final medoid points.
               clusters (dict): A dictionary of clusters.
    """
    
    # 1. Initialize: Randomly select k points from the dataset as initial medoids
    medoids = random.sample(dataset, k)
    current_cost = calculate_total_cost(dataset, medoids)
    
    for _ in range(max_iterations):
        best_medoids = medoids[:]
        best_cost = current_cost
        found_better_swap = False
        
        # 2. Swap: Try swapping each medoid with each non-medoid point
        for i in range(k): # For each current medoid
            # Get all non-medoid points
            non_medoids = [p for p in dataset if p not in medoids]
            
            for p in non_medoids: # For each non-medoid point
                # Try swapping medoids[i] with p
                new_medoids = medoids[:]
                new_medoids[i] = p
                
                # Recalculate cost with the new medoid set
                new_cost = calculate_total_cost(dataset, new_medoids)
                
                # 3. Update: If the swap reduces the total cost, keep it
                if new_cost < best_cost:
                    best_cost = new_cost
                    best_medoids = new_medoids
                    found_better_swap = True
        
        # 4. Check for convergence
        if found_better_swap:
            medoids = best_medoids
            current_cost = best_cost
        else:
            # No swap improved the cost, so we are done
            break
            
    # Assign final clusters
    final_clusters = assign_points_to_medoids(dataset, medoids)
    return medoids, final_clusters

# --- Example Usage ---
if __name__ == "__main__":
    # Same dataset as before
    dataset = [
        [2, 3], [3, 4], [2, 4],  # Group 1
        [8, 9], [7, 8], [9, 9],  # Group 2
        [1, 5], [3, 3]           # Group 1
    ]
    k = 2

    # Note: K-Medoids is non-deterministic (results can vary due to random start)
    final_medoids, final_clusters = k_medoids_manhattan(dataset, k)

    print("--- K-Medoids Clustering Results (Manhattan Distance) ---")
    print("\nFinal Medoids (must be points from the dataset):")
    for i, medoid in enumerate(final_medoids):
        print(f"  Cluster {i+1}: {medoid}")

    print("\nFinal Clusters:")
    for i, points in final_clusters.items():
        print(f"  Cluster {i+1} (Medoid: {final_medoids[i]}): {points}")