from collections import defaultdict

def find_frequent_1_itemsets(transactions, min_support_count):
    """Finds frequent 1-itemsets (L1) and their counts."""
    
    # 1. Count every single item
    item_counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1
            
    # 2. Keep only the items that meet the minimum support
    L1 = {}
    for item, count in item_counts.items():
        if count >= min_support_count:
            # Use frozenset (an immutable set) so it can be a key 
            # in a dictionary. This is important for L2, L3...
            L1[frozenset([item])] = count
            
    return L1

def generate_candidates(Lk_minus_1, k):
    """
    Generates candidate k-itemsets (Ck) from frequent (k-1)-itemsets (L(k-1)).
    
    Example: 
    L2 = {{A, B}, {A, C}, {B, C}}
    Joining {A, B} and {A, C} gives {A, B, C}
    """
    Ck = set()
    
    # Convert keys (frozensets) to a list for indexed access
    Lk_list = list(Lk_minus_1.keys())
    
    # Self-join L(k-1) with itself
    for i in range(len(Lk_list)):
        for j in range(i + 1, len(Lk_list)):
            itemset1 = Lk_list[i]
            itemset2 = Lk_list[j]
            
            # This is the "join" step:
            # Join only if they share (k-2) items.
            # A simple way to check: their union should have exactly k items.
            # e.g., {A, B} union {A, C} -> {A, B, C} -> len = 3 (k=3)
            # e.g., {A, B} union {C, D} -> {A, B, C, D} -> len = 4 (k=3) -> REJECT
            union = itemset1.union(itemset2)
            if len(union) == k:
                Ck.add(union)
    
    return Ck

def apriori(transactions, min_support_count):
    """
    Finds all frequent itemsets from a list of transactions.
    
    Args:
        transactions (list of lists): The dataset, e.g., [['A', 'B'], ['B', 'C']]
        min_support_count (int): The minimum number of transactions an
                                 itemset must appear in to be "frequent".
    
    Returns:
        dict: A dictionary of all frequent itemsets and their support counts.
              Example: {frozenset({'A'}): 4, frozenset({'B'}): 4, ...}
    """
    
    # Convert transactions to sets for efficient subset checking later
    transaction_sets = [set(t) for t in transactions]
    
    # --- 1. Find L1 (Frequent 1-itemsets) ---
    L1 = find_frequent_1_itemsets(transactions, min_support_count)
    
    if not L1:
        return {} # No frequent items, so stop

    all_frequent_itemsets = L1.copy() # This dict will store ALL frequent sets (L1, L2, ...)
    Lk_minus_1 = L1  # Start with L1 to generate C2
    k = 2
    
    # This is the main loop: L(k-1) -> Ck -> Lk
    while True:
        # --- 2. Generate candidate k-itemsets (Ck) ---
        Ck = generate_candidates(Lk_minus_1, k)
        
        if not Ck:
            break # No more candidates, so we're done
            
        # --- 3. Prune/Count Ck to find Lk ---
        # Scan transactions to count support for each candidate
        candidate_counts = defaultdict(int)
        for transaction in transaction_sets:
            for candidate in Ck:
                # if the candidate is a subset of the transaction, count it
                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1
        
        # Lk: This is the new list of frequent k-itemsets
        Lk = {}
        for candidate, count in candidate_counts.items():
            if count >= min_support_count:
                Lk[candidate] = count
        
        if not Lk:
            break # No frequent k-itemsets found, so we're done
            
        # Add the new Lk to our master list
        all_frequent_itemsets.update(Lk) 
        
        # Set up for the next loop (L3 -> C4 -> L4...)
        Lk_minus_1 = Lk
        k += 1
        
    return all_frequent_itemsets

# --- Example Usage ---
if __name__ == "__main__":
    # Simple transaction dataset
    # (TID, Items)
    # T1: A, B, C
    # T2: A, C, D
    # T3: B, C, D
    # T4: A, B, D
    # T5: A, B, C, D
    dataset = [
        ['A', 'B', 'C'],
        ['A', 'C', 'D'],
        ['B', 'C', 'D'],
        ['A', 'B', 'D'],
        ['A', 'B', 'C', 'D']
    ]

    # Set minimum support (e.g., must appear in 3 transactions)
    min_support = 3

    frequent_itemsets = apriori(dataset, min_support)

    print("---Apriori Algorithm Results ---")
    print(f"Minimum Support Count: {min_support}\n")
    print("Frequent Itemsets (and their support counts):\n")
    
    # Group by size for clear output
    grouped_sets = defaultdict(list)
    for itemset, count in frequent_itemsets.items():
        grouped_sets[len(itemset)].append((list(itemset), count))
        
    for k in sorted(grouped_sets.keys()):
        print(f"  --- Size {k} (L{k}) ---")
        for itemset, count in grouped_sets[k]:
            print(f"  {itemset}: {count}")