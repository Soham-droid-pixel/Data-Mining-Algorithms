# --- 1. Main Function: pagerank ---
def pagerank(graph, damping_factor=0.85, max_iterations=100, tolerance=1.0e-6):
    """
    Calculates PageRank for a directed graph using iterative power method.
    
    Args:
        graph (dict): Adjacency list, e.g., {'A': ['B', 'C'], 'B': ['A']}
        damping_factor (float): Probability a "random surfer" clicks a link (d).
                                (1-d) is the "teleport" probability.
        max_iterations (int): Safety stop in case ranks never converge.
        tolerance (float): Convergence threshold. Stop if change is less than this.
    
    Returns:
        dict: A dictionary of node names and their PageRank scores.
    """
    
    # --- Step 1. Identify all nodes ---
    
    # What: Creates an empty set to store all unique node names.
    all_nodes = set()
    
    # What: Loops through the graph dictionary (node and its out_links).
    for node, out_links in graph.items():
        # What: Adds the 'key' node (e.g., 'A').
        all_nodes.add(node)
        # What: Loops through all the nodes it links to (e.g., 'B', 'C').
        for link in out_links:
            # What: Adds the 'value' node (e.g., 'B', 'C').
            all_nodes.add(link)
    
    # What: Gets the total number of unique nodes.
    N = len(all_nodes)
    
    # What: A safety check.
    if N == 0:
        return {}
    
    # --- Step 2. Initialize PageRank Scores ---
    
    # What: Creates a dictionary, giving all nodes an equal starting rank.
    # Why: This is the "Iteration 0" state before any rank is passed.
    PR = {node: 1.0 / N for node in all_nodes}
    
    # --- Step 3. Pre-calculate Out-degrees and In-links ---
    
    # What: Create dictionaries to store the number of outgoing links 
    #       and a list of incoming links for each node.
    out_degree = {node: 0 for node in all_nodes}
    in_links = {node: [] for node in all_nodes}
    
    # What: Loops through the graph structure again.
    for node, out_links in graph.items():
        # What: Stores the number of outgoing links for this 'node'.
        #       e.g., 'A' has 2 out-links: ['B', 'C']. out_degree['A'] = 2.
        out_degree[node] = len(out_links)
        
        # What: Loops through each destination link.
        for link in out_links:
            # What: Adds the 'node' (the source) to the *incoming* list of the 'link' (the destination).
            # Why: This builds the reverse graph, which is needed for the formula.
            #      e.g., A -> B. This line does: in_links['B'].append('A').
            in_links[link].append(node) 

    # What: Creates a list of all nodes that have 0 outgoing links.
    # Why: These "dangling nodes" need special handling, as their rank "leaks".
    dangling_nodes = [node for node in all_nodes if out_degree[node] == 0]
    
    # --- Step 4. Iteratively Update PageRank ---
    
    # What: The main algorithm loop. Runs up to max_iterations times.
    for _ in range(max_iterations):
        
        # What: A temporary dictionary to store the *new* ranks for this iteration.
        new_PR = {}
        
        # --- Handle Dangling Nodes ---
        
        # What: Calculates the total PageRank of all dangling nodes.
        # Why: This is the "leaked" rank that needs to be redistributed.
        dangling_sum = 0
        for node in dangling_nodes:
            dangling_sum += PR[node]
        
        # --- Calculate Base Rank for All Nodes ---
        
        # What: This is the (1-d)/N part of the formula.
        # Why: It's the "teleport" probability, the minimum rank any node can get.
        base_rank = (1.0 - damping_factor) / N
        
        # What: This is the (d * leaked_rank) / N part of the formula.
        # Why: It's the share of the "leaked" rank that gets redistributed to everyone.
        dangling_rank = (damping_factor * dangling_sum) / N
        
        # What: Loops through every single node to calculate its new rank.
        for node in all_nodes:
            
            # What: Starts this node's new rank with the "teleport" and "dangling" parts.
            new_PR[node] = base_rank + dangling_rank
            
            # --- Add Rank from Incoming Links ---
            
            # What: Initializes the sum of rank received from in-links.
            link_sum = 0
            
            # What: Loops through all nodes that link *to* this 'node'.
            #       (e.g., if node='C', in_links['C'] might be ['A', 'B', 'D']).
            for in_node in in_links[node]:
                # What: Gets the rank of the incoming node (PR[in_node]) and divides
                #       it by its total number of out-links (out_degree[in_node]).
                # Why: This is the "share" of rank being passed.
                #      e.g., A (rank 0.2) links to 2 pages. It passes 0.1 to C.
                link_sum += PR[in_node] / out_degree[in_node]
                
            # What: Adds the final rank from all in-links, multiplied by the damping factor.
            new_PR[node] += damping_factor * link_sum
        
        # --- Step 5. Check for Convergence ---
        
        # What: Calculates the total *absolute change* between the new ranks 
        #       and the old ranks.
        change = sum(abs(new_PR[node] - PR[node]) for node in all_nodes)
        
        # What: Checks if the total change is smaller than our tolerance.
        if change < tolerance:
            break # What: If yes, stop the loop.
                  # Why: The ranks are stable and have "converged".
            
        # What: If not converged, set the current ranks (PR) to be the
        #       new ranks (new_PR) for the *next* iteration.
        PR = new_PR
        
    # What: Returns the final, stable PageRank dictionary.
    return PR

# --- Example Usage ---
if __name__ == "__main__":
    # A simple directed graph
    graph = {
        'A': ['B', 'C'],
        'B': ['C'],
        'C': ['A'],
        'D': ['C'],
        'E': [] # E is a dangling node
    }

    # What: Calls the main function to run the algorithm.
    ranks = pagerank(graph)

    # What: Sorts the final dictionary by rank (value) in descending order.
    # Why: To make the output easy to read, from most important to least.
    sorted_ranks = sorted(ranks.items(), key=lambda item: item[1], reverse=True)

    # What: Prints the results (emoji removed to prevent error).
    print("--- PageRank Algorithm Results ---")
    print(f"\nDamping Factor: {0.85}\n")
    print("Final Node Ranks (higher is better):")
    for node, rank in sorted_ranks:
        # What: `:.6f` formats the rank to 6 decimal places.
        print(f"  {node}: {rank:.6f}")

    # What: Sums up all ranks to show they (should) equal 1.0.
    print(f"\nTotal Rank (should sum to 1.0): {sum(ranks.values()):.2f}")