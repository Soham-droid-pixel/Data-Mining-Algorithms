def pagerank(graph, damping_factor=0.85, max_iterations=100, tolerance=1.0e-6):
    all_nodes = set()
    for node, out_links in graph.items():
        all_nodes.add(node)
        for link in out_links:
            all_nodes.add(link)
    
    N = len(all_nodes)
    if N == 0:
        return {}
    
    PR = {node: 1.0 / N for node in all_nodes}
    
    out_degree = {node: 0 for node in all_nodes}
    in_links = {node: [] for node in all_nodes}
    
    for node, out_links in graph.items():
        out_degree[node] = len(out_links)
        for link in out_links:
            in_links[link].append(node) 

    dangling_nodes = [node for node in all_nodes if out_degree[node] == 0]
    
    for _ in range(max_iterations):
        new_PR = {}
        
        dangling_sum = 0
        for node in dangling_nodes:
            dangling_sum += PR[node]
        
        base_rank = (1.0 - damping_factor) / N
        dangling_rank = (damping_factor * dangling_sum) / N
        
        for node in all_nodes:
            new_PR[node] = base_rank + dangling_rank
            
            link_sum = 0
            for in_node in in_links[node]:
                link_sum += PR[in_node] / out_degree[in_node]
                
            new_PR[node] += damping_factor * link_sum
        
        change = sum(abs(new_PR[node] - PR[node]) for node in all_nodes)
        
        if change < tolerance:
            break
            
        PR = new_PR
        
    return PR

if __name__ == "__main__":
    graph = {
        'A': ['B', 'C'],
        'B': ['C'],
        'C': ['A'],
        'D': ['C'],
        'E': []
    }

    ranks = pagerank(graph)

    sorted_ranks = sorted(ranks.items(), key=lambda item: item[1], reverse=True)

    print("--- PageRank Algorithm Results ---")
    print(f"\nDamping Factor: {0.85}\n")
    print("Final Node Ranks (higher is better):")
    for node, rank in sorted_ranks:
        print(f"  {node}: {rank:.6f}")

    print(f"\nTotal Rank (should sum to 1.0): {sum(ranks.values()):.2f}")