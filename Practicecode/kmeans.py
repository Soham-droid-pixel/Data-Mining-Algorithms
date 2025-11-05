import math

def euclidean_distance(p1, p2):
    dimensions = len(p1)
    distance_sq = 0
    for i in range(dimensions):
        distance_sq += (p1[i] - p2[i]) ** 2
    return math.sqrt(distance_sq)

def k_means(dataset, k, max_iterations=100):
    centroids = dataset[:k]
    
    for _ in range(max_iterations): 
        clusters = {i: [] for i in range(k)}

        for point in dataset: 
            distances = [euclidean_distance(point, centroid) for centroid in centroids] 
            
            closest_centroid_index = distances.index(min(distances))
            clusters[closest_centroid_index].append(point)

        new_centroids = []
        for i in range(k):
            cluster_points = clusters[i]

            if not cluster_points:
                new_centroids.append(centroids[i])
                continue 
            
            dimensions = len(cluster_points[0])
            sums = [0] * dimensions 
            
            for point in cluster_points: 
                for dim in range(dimensions): 
                    sums[dim] += point[dim]

            new_centroid = [s / len(cluster_points) for s in sums]
            new_centroids.append(new_centroid)
        
        if new_centroids == centroids:
            break
        else:
            centroids = new_centroids

    return centroids, clusters

if __name__ == "__main__":
    dataset = [
        [2, 3], [3, 4], [2, 4],
        [8, 9], [7, 8], [9, 9],
        [1, 5], [3, 3]
    ]
    k = 2
    
    final_centroids, final_clusters = k_means(dataset, k) 
    
    print("Final Ans")
    print("\n")
    for i, centroid in enumerate(final_centroids):
        formatted_centroid = [round(coord, 2) for coord in centroid]
        print(f"Cluster {i+1}: {formatted_centroid}")

    for i, cluster in final_clusters.items(): 
        print(f"Cluster {i+1}: {cluster}")