import random

def manhattan_distance(p1, p2):
    dimensions = len(p1)
    distance = 0
    for i in range(dimensions):
        distance += abs(p1[i] - p2[i])
    return distance

def assign_points_to_medoids(dataset, medoids):
    k = len(medoids)
    clusters = {i: [] for i in range(k)}
    
    for point in dataset:
        distances = [manhattan_distance(point, medoid) for medoid in medoids]
        closest_medoid_index = distances.index(min(distances))
        clusters[closest_medoid_index].append(point)
    return clusters

def calculate_total_cost(dataset, medoids):
    clusters = assign_points_to_medoids(dataset, medoids)
    total_cost = 0
    for i, medoid in enumerate(medoids):
        for point in clusters[i]:
            total_cost += manhattan_distance(point, medoid)
    return total_cost

def k_medoids_manhattan(dataset, k, max_iterations=100):
    medoids = random.sample(dataset, k)
    current_cost = calculate_total_cost(dataset, medoids)
    
    for _ in range(max_iterations):
        best_medoids = medoids[:]
        best_cost = current_cost
        found_better_swap = False
        
        for i in range(k):
            non_medoids = [p for p in dataset if p not in medoids]
            
            for p in non_medoids:
                new_medoids = medoids[:]
                new_medoids[i] = p
                
                new_cost = calculate_total_cost(dataset, new_medoids)
                
                if new_cost < best_cost:
                    best_cost = new_cost
                    best_medoids = new_medoids
                    found_better_swap = True
        
        if found_better_swap:
            medoids = best_medoids
            current_cost = best_cost
        else:
            break
            
    final_clusters = assign_points_to_medoids(dataset, medoids)
    return medoids, final_clusters

if __name__ == "__main__":
    dataset = [
        [2, 3], [3, 4], [2, 4],
        [8, 9], [7, 8], [9, 9],
        [1, 5], [3, 3]
    ]
    k = 2

    final_medoids, final_clusters = k_medoids_manhattan(dataset, k)

    print("--- K-Medoids Clustering Results (Manhattan Distance) ---")
    print("\nFinal Medoids (must be points from the dataset):")
    for i, medoid in enumerate(final_medoids):
        print(f"  Cluster {i+1}: {medoid}")

    print("\nFinal Clusters:")
    for i, points in final_clusters.items():
        print(f"  Cluster {i+1} (Medoid: {final_medoids[i]}): {points}")