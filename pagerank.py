def pagerank(graph, damping_factor=0.85, max_iterations=100, tolerance=1.0e-6):
    """
    Calculates PageRank for a directed graph using iterative power method.
    
    Args:
        graph (dict): Adjacency list representation.
                      Keys are node names, values are lists of nodes they link to.
                      e.g., {'A': ['B', 'C'], 'B': ['A'], 'C': []}
        damping_factor (float): Probability a "random surfer" clicks a link (d).
        max_iterations (int): Safety stop for the algorithm.
        tolerance (float): Convergence threshold.
    
    Returns:
        dict: A dictionary of node names and their PageRank scores.
    """
    
    # 1. Identify all nodes in the graph
    # We must include nodes that are linked to but don't link out
    all_nodes = set()
    for node, out_links in graph.items():
        all_nodes.add(node)
        for link in out_links:
            all_nodes.add(link)
    
    N = len(all_nodes)
    if N == 0:
        return {}
    
    # 2. Initialize PageRank scores
    # Start with equal probability for all nodes
    PR = {node: 1.0 / N for node in all_nodes}
    
    # 3. Pre-calculate out-degrees and in-links for efficiency
    out_degree = {node: 0 for node in all_nodes}
    in_links = {node: [] for node in all_nodes}
    
    for node, out_links in graph.items():
        # Store the number of links each node has
        out_degree[node] = len(out_links)
        for link in out_links:
            # For each node, store a list of nodes that link *to* it
            in_links[link].append(node) 

    # Identify dangling nodes (nodes with no outgoing links)
    dangling_nodes = [node for node in all_nodes if out_degree[node] == 0]
    
    # 4. Iteratively update PageRank
    for _ in range(max_iterations):
        new_PR = {}
        
        # --- Handle dangling nodes ---
        # Their PageRank "leaks" and needs to be redistributed to all nodes.
        dangling_sum = 0
        for node in dangling_nodes:
            dangling_sum += PR[node]
        
        # Calculate the "teleport" and "dangling" base rank for every node
        # (1-d)/N is the "teleport" probability
        base_rank = (1.0 - damping_factor) / N
        # d*leaked_rank/N is the redistributed "dangling" rank
        dangling_rank = (damping_factor * dangling_sum) / N
        
        for node in all_nodes:
            # Start with the base rank (teleportation + dangling redistribution)
            new_PR[node] = base_rank + dangling_rank
            
            # --- Add rank from incoming links ---
            link_sum = 0
            # Loop through all nodes that link *to* this one
            for in_node in in_links[node]:
                # Add their "shared" rank
                link_sum += PR[in_node] / out_degree[in_node]
                
            new_PR[node] += damping_factor * link_sum
        
        # 5. Check for convergence
        # Calculate the total change in ranks
        change = sum(abs(new_PR[node] - PR[node]) for node in all_nodes)
        
        # If the change is very small, we're done
        if change < tolerance:
            break
            
        PR = new_PR # Update old ranks for the next iteration
        
    return PR

# --- Example Usage ---
if __name__ == "__main__":
    # A simple directed graph
    # A links to B and C
    # B links to C
    # C links to A
    # D links to C (D is a source)
    # E has no out-links (E is a dangling node)
    # A is linked from C
    graph = {
        'A': ['B', 'C'],
        'B': ['C'],
        'C': ['A'],
        'D': ['C'],
        'E': [] # E is a dangling node
    }

    ranks = pagerank(graph)

    # Sort by rank for easy viewing
    sorted_ranks = sorted(ranks.items(), key=lambda item: item[1], reverse=True)

    print("--- PageRank Algorithm Results ---")
    print(f"\nDamping Factor: {0.85}\n")
    print("Final Node Ranks (higher is better):")
    for node, rank in sorted_ranks:
        print(f"  {node}: {rank:.6f}")

    print(f"\nTotal Rank (should sum to 1.0): {sum(ranks.values()):.2f}")