# --- 1. Import Section ---
import math  # What: Imports the built-in math library.
             # Why: We need it for math.sqrt() to calculate the square root, 
             #      which is the final step of the Euclidean distance formula.

# --- 2. Helper Function: euclidean_distance ---
def euclidean_distance(p1, p2):
    """Calculates the Euclidean distance between two points (lists or tuples)."""
    
    # What: Gets the number of dimensions (e.g., 2 for [x, y] data).
    # Why: To make the loop work for any kind of data (2D, 3D, etc.).
    dimensions = len(p1)
    
    # What: Initializes a variable to store the *squared* distance.
    # Why: The formula is sqrt((x2-x1)^2 + (y2-y1)^2). We first sum the squared parts.
    distance_sq = 0
    
    # What: Loops through each dimension (e.g., first x, then y).
    # Why: To calculate the difference for each coordinate.
    for i in range(dimensions):
        # What: Calculates the difference for one dimension (like x2-x1), 
        #       squares it, and adds it to the total.
        # Why: This is the core part of the formula: (p1[i] - p2[i])^2
        distance_sq += (p1[i] - p2[i]) ** 2
        
    # What: Calculates the square root of the total sum.
    # Why: This is the final step, giving us the actual distance.
    return math.sqrt(distance_sq)

# --- 3. Main Function: k_means ---
def k_means(dataset, k, max_iterations=100):
    """
    Performs K-Means clustering from scratch.
    (Docstring as before)
    """
    
    # --- Step 1: Initialize Centroids ---
    
    # What: Selects the first k points from the dataset as the initial centroids.
    # Why: This is the simplest (though not always best) way to get k starting points.
    centroids = dataset[:k]
    
    # --- Main Loop: Assign & Update ---
    
    # What: Starts the main loop that repeats the "Assign" and "Update" steps.
    #       The `_` (underscore) means we don't care which iteration number we're on.
    # Why: K-Means is iterative. We repeat until the centroids stop moving.
    for _ in range(max_iterations):
        
        # --- Step 2: Assign Points to Clusters ---
        
        # What: Creates an empty dictionary to hold our new clusters (e.g., {0: [], 1: []}).
        # Why: We must reset the clusters at the *start* of every loop 
        #      to re-assign all points based on the *new* centroid locations.
        clusters = {i: [] for i in range(k)} # Create k empty clusters
        
        # What: Loops through every single point in our data.
        # Why: We need to decide which cluster *each* point belongs to.
        for point in dataset:
            
            # What: Calculates the distance from the *current point* to *every* centroid.
            #       (e.g., [dist_to_C1, dist_to_C2])
            # Why: To find out which centroid is closest.
            distances = [euclidean_distance(point, centroid) for centroid in centroids]
            
            # What: Finds the *index* (e.g., 0 or 1) of the smallest distance.
            # Why: This index tells us *which cluster* (0 or 1) the point belongs to.
            closest_centroid_index = distances.index(min(distances))
            
            # What: Adds the point to the list of the cluster it belongs to.
            # Why: This builds our new clusters for this iteration.
            clusters[closest_centroid_index].append(point)
            
        # --- Step 3: Update Centroids ---
        
        # What: Creates an empty list to hold our *newly calculated* centroids.
        # Why: We calculate all new centroids first, then check if they've changed.
        new_centroids = []
        
        # What: Loops through each cluster (e.g., cluster 0, then cluster 1).
        # Why: We need to calculate a new centroid for *each* cluster.
        for i in range(k):
            # What: Gets the list of all points that were assigned to this cluster.
            cluster_points = clusters[i]
            
            # What: Checks if the cluster is empty (no points were assigned to it).
            # Why: If it's empty, we can't calculate an average (divide-by-zero error).
            if not cluster_points:
                # What: If the cluster is empty, just re-use the *old* centroid location.
                # Why: A simple way to handle an empty cluster without crashing.
                new_centroids.append(centroids[i]) # Keep the old centroid
                # What: Skips the rest of the loop and moves to the next cluster.
                # Why: No points, so no average to calculate.
                continue
            
            # --- Calculate the mean of all points in the cluster ---
            
            # What: Gets the number of dimensions from the first point in the cluster.
            dimensions = len(cluster_points[0])
            
            # What: Creates a list of zeros, one for each dimension (e.g., [0, 0]).
            # Why: To store the *sum* of all x-values and all y-values separately.
            sums = [0] * dimensions
            
            # What: Loops through every point *inside this one cluster*.
            # Why: To add them all up so we can find the average.
            for point in cluster_points:
                # What: Loops through each dimension (x, y) of the point.
                for dim in range(dimensions):
                    # What: Adds the point's x-value to the total x-sum, 
                    #       and its y-value to the total y-sum.
                    sums[dim] += point[dim]
            
            # What: Calculates the average by dividing the total sums (sums[0], sums[1]) 
            #       by the number of points in the cluster.
            # Why: This is the *definition* of K-Means: the new centroid 
            #      is the mean (average) of all points in its cluster.
            new_centroid = [s / len(cluster_points) for s in sums]
            
            # What: Adds this newly calculated average to our list of new_centroids.
            new_centroids.append(new_centroid)
            
        # --- Step 4: Check for Convergence ---
        
        # What: Checks if the *newly calculated* centroids are *exactly the same* #       as the *old* centroids.
        # Why: If they haven't moved, the algorithm is stable and has "converged" (finished).
        if new_centroids == centroids:
            break  # What: Stops the for loop early.
                   # Why: We found the solution, so no need to keep iterating.
        
        # What: If we *haven't* converged, update the `centroids` variable.
        # Why: This prepares for the *next* iteration of the loop.
        centroids = new_centroids
        
    # What: Returns the final centroid locations and the last set of clusters.
    # Why: This is the final answer of the algorithm.
    return centroids, clusters

# --- 4. Example Usage ---

# What: A standard Python check.
# Why: It means "only run this code if you are running this file directly" 
#      (not importing it as a library).
if __name__ == "__main__":
    # A simple 2D dataset
    # Two clear groups: one around (2, 3) and one around (8, 8)
    dataset = [
        [2, 3], [3, 4], [2, 4],  # Group 1
        [8, 9], [7, 8], [9, 9],  # Group 2
        [1, 5], [3, 3]           # Group 1
    ]
    k = 2

    # What: Calls our main function with the data and k=2.
    # Why: This is what actually *runs* the algorithm.
    final_centroids, final_clusters = k_means(dataset, k)

    # What: The rest of the code just formats and prints the results nicely.
    # Why: To show you the final answer.
    print("--- Readability K-Means Clustering Results ---")
    print(f"\nFinal Centroids:")
    for i, centroid in enumerate(final_centroids):
        # Format centroid coordinates to 2 decimal places
        formatted_centroid = [round(coord, 2) for coord in centroid]
        print(f"  Cluster {i+1}: {formatted_centroid}")

    print("\nFinal Clusters:")
    for i, points in final_clusters.items():
        print(f"  Cluster {i+1}: {points}")