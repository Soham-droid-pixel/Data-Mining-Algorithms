# --- 1. Import Section ---
import random  # What: Imports the built-in random library.
             # Why: We need it for `random.sample()` to pick the initial k medoids.

# --- 2. Helper Function: manhattan_distance ---
def manhattan_distance(p1, p2):
    """Calculates the Manhattan distance between two points (lists or tuples)."""
    
    # What: Gets the number of dimensions (e.g., 2 for [x, y] data).
    # Why: To make the loop work for any kind of data (2D, 3D, etc.).
    dimensions = len(p1)
    
    # What: Initializes a variable to store the total distance.
    distance = 0
    
    # What: Loops through each dimension (e.g., first x, then y).
    # Why: To calculate the difference for each coordinate.
    for i in range(dimensions):
        # What: Calculates the *absolute* difference for one dimension (like |x1 - x2|).
        # Why: This is the core of the Manhattan distance formula.
        distance += abs(p1[i] - p2[i])
        
    # What: Returns the total sum of absolute differences.
    return distance

# --- 3. Helper Function: assign_points_to_medoids ---
def assign_points_to_medoids(dataset, medoids):
    """Assigns each point in the dataset to the closest medoid using Manhattan distance."""
    
    # What: Gets the number of clusters (k) from the list of medoids.
    k = len(medoids)
    
    # What: Creates k empty lists, one for each cluster, in a dictionary.
    # Why: To store the points that belong to each cluster.
    clusters = {i: [] for i in range(k)}
    
    # What: Loops through every single point in the dataset.
    # Why: We need to assign each point to a cluster.
    for point in dataset:
        
        # What: Calculates the distance from this one `point` to *every* medoid.
        # Why: To find out which medoid is the closest.
        distances = [manhattan_distance(point, medoid) for medoid in medoids]
        
        # What: Finds the *index* (e.g., 0 or 1) of the smallest distance.
        # Why: This index is the ID of the cluster the point belongs to.
        closest_medoid_index = distances.index(min(distances))
        
        # What: Adds the point to the correct cluster's list.
        clusters[closest_medoid_index].append(point)
        
    # What: Returns the dictionary of clusters.
    return clusters

# --- 4. Helper Function: calculate_total_cost ---
def calculate_total_cost(dataset, medoids):
    """Calculates the total cost (sum of distances) of the current clusters."""
    
    # What: Assigns all points to their closest medoid to form clusters.
    clusters = assign_points_to_medoids(dataset, medoids)
    
    # What: Initializes the total "cost" (score) to 0.
    total_cost = 0
    
    # What: Loops through each medoid and its index (e.g., i=0, medoid=[2,4]).
    for i, medoid in enumerate(medoids):
        # What: Loops through every point *inside* that medoid's cluster.
        for point in clusters[i]:
            # What: Adds the distance from the point to its *own* medoid.
            # Why: This calculates the sum of all distances within all clusters.
            total_cost += manhattan_distance(point, medoid)
            
    # What: Returns the final score. A lower score is better.
    return total_cost

# --- 5. Main Function: k_medoids_manhattan ---
def k_medoids_manhattan(dataset, k, max_iterations=100):
    """
    Performs K-Medoids clustering from scratch using Manhattan distance.
    (Docstring as before)
    """
    
    # --- Step 1. Initialize ---
    
    # What: Randomly selects k points *from the dataset* to be the first medoids.
    # Why: This is the starting "guess" for the algorithm.
    medoids = random.sample(dataset, k)
    
    # What: Calculates the total cost (score) for this random starting guess.
    current_cost = calculate_total_cost(dataset, medoids)
    
    # What: Starts the main improvement loop.
    for _ in range(max_iterations):
        # What: Makes a *copy* of the current best medoids and cost.
        # Why: To keep track of the best swap we find *in this iteration*.
        best_medoids = medoids[:]
        best_cost = current_cost
        
        # What: A flag to track if we found any improvement in this iteration.
        found_better_swap = False
        
        # --- Step 2. Swap ---
        
        # What: Loops through each of the k current medoids (e.g., M1, then M2).
        for i in range(k): # For each current medoid
            
            # What: Creates a list of all points that are *not* currently medoids.
            # Why: These are the "candidate" points we can swap with.
            non_medoids = [p for p in dataset if p not in medoids]
            
            # What: Loops through every non-medoid point `p`.
            for p in non_medoids: # For each non-medoid point
                
                # --- Try swapping medoids[i] with p ---
                
                # What: Makes a temporary copy of the medoid list.
                new_medoids = medoids[:]
                
                # What: Performs the test swap (e.g., replaces M1 with `p`).
                new_medoids[i] = p
                
                # What: Calculates the total cost for this *new* set of medoids.
                new_cost = calculate_total_cost(dataset, new_medoids)
                
                # --- Step 3. Update ---
                
                # What: Checks if this swap is *better* (lower cost) than our current best.
                if new_cost < best_cost:
                    # What: If yes, we "remember" this swap as the best one *so far*.
                    best_cost = new_cost
                    best_medoids = new_medoids
                    found_better_swap = True
        
        # --- Step 4. Check for Convergence ---
        
        # What: After trying all possible swaps, check if we found *any* improvement.
        if found_better_swap:
            # What: If yes, "commit" the best swap we found.
            medoids = best_medoids
            current_cost = best_cost
        else:
            # What: If `found_better_swap` is still False, it means no swap helped.
            # Why: We have found the best possible solution, so we can stop early.
            break
            
    # What: Assigns points to the final, best set of medoids.
    final_clusters = assign_points_to_medoids(dataset, medoids)
    
    # What: Returns the final answer.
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

    # What: Calls the main function to run the algorithm.
    final_medoids, final_clusters = k_medoids_manhattan(dataset, k)

    # What: Prints the results (emoji removed to prevent error).
    print("--- K-Medoids Clustering Results (Manhattan Distance) ---")
    print("\nFinal Medoids (must be points from the dataset):")
    for i, medoid in enumerate(final_medoids):
        print(f"  Cluster {i+1}: {medoid}")

    print("\nFinal Clusters:")
    for i, points in final_clusters.items():
        print(f"  Cluster {i+1} (Medoid: {final_medoids[i]}): {points}")