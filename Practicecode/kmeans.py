import math

def euclidean_distance(p1, p2):
    dimensions = len(p1)
    distance_sq = 0
    for i in range(dimensions):
        distance_sq += (p1[i] - p2[i]) ** 2
    return math.sqrt(distance_sq)

def k_means(dataset, k, max_iterations=100):
    centroids = dataset[:k]
    
    # Mistake: Renamed 'i' to '_' because it's not used
    for _ in range(max_iterations): 
        clusters = {i: [] for i in range(k)}

        # Mistake: Renamed 'points' to 'point' for clarity (it's one point)
        for point in dataset: 
            
            # MISTAKE 1 (FIXED): Changed ( ) to [ ] to create a list
            distances = [euclidean_distance(point, centroid) for centroid in centroids] 
            
            closest_centroid_index = distances.index(min(distances))
            clusters[closest_centroid_index].append(point)

        new_centroids = []
        for i in range(k):
            cluster_points = clusters[i]

            if not cluster_points:
                new_centroids.append(centroids[i])
                
                # MISTAKE 2 (FIXED): Added 'continue'
                continue 
            
            # This logic block is now safe because of 'continue'
            dimensions = len(cluster_points[0])
            
            # Mistake: Renamed 'sum' to 'sums' to avoid replacing the built-in sum()
            sums = [0] * dimensions 
            
            # MISTAKE 3 (FIXED): Looped over 'cluster_points', not 'dataset'
            for point in cluster_points: 
                
                # MISTAKE 4 (FIXED): Looped over 'range(dimensions)', not 'dimensions'
                for dim in range(dimensions): 
                    sums[dim] += point[dim]

            # MISTAKE 5 (FIXED): Indented these lines to be *inside* this loop
            new_centroid = [s / len(cluster_points) for s in sums]
            new_centroids.append(new_centroid)
        
        # MISTAKE 6 (FIXED): Corrected the update logic
        if new_centroids == centroids:
            break
        else:
            centroids = new_centroids # Was 'new_centroids = centroids'

    return centroids, clusters

if __name__ == "__main__":
    dataset = [
        [2, 3], [3, 4], [2, 4],  # Group 1
        [8, 9], [7, 8], [9, 9],  # Group 2
        [1, 5], [3, 3]
    ]
    k = 2
    
    # MISTAKE (THE CRASH) - (FIXED): Swapped k and dataset
    final_centroids, final_clusters = k_means(dataset, k) 
    
    print("Final Ans")
    print("\n")
    for i, centroid in enumerate(final_centroids):
        formatted_centroid = [round(coord, 2) for coord in centroid]
        print(f"Cluster {i+1}: {formatted_centroid}")

    # Mistake: Renamed 'points' to 'cluster' for clarity
    for i, cluster in final_clusters.items(): 
        print(f"Cluster {i+1}: {cluster}")