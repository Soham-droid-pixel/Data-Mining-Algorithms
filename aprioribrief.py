# --- 1. Import Section ---
from collections import defaultdict # What: Imports the 'defaultdict'.
                               # Why: It's like a normal dictionary, but if you try 
                               #      to access a key that doesn't exist, it 
                               #      automatically creates it with a default 
                               #      value (like 0 for an integer). 
                               #      This is perfect for counting items.

# --- 2. Helper Function: find_frequent_1_itemsets ---
def find_frequent_1_itemsets(transactions, min_support_count):
    """Finds frequent 1-itemsets (L1) and their counts."""
    
    # What: Creates a defaultdict where any new key will be given a default value of 0.
    # Why: So we can just do `item_counts[item] += 1` without checking if 'item' 
    #      is already in the dictionary.
    item_counts = defaultdict(int)
    
    # What: Loops through each transaction (e.g., ['A', 'B', 'C']).
    for transaction in transactions:
        # What: Loops through each item *within* that transaction (e.g., 'A', then 'B', then 'C').
        for item in transaction:
            # What: Increments the count for that item.
            item_counts[item] += 1
            
    # What: Creates a new, normal dictionary to store only the *frequent* items.
    L1 = {}
    
    # What: Loops through the items and their counts that we just collected.
    for item, count in item_counts.items():
        # What: Checks if the item's count meets the minimum requirement.
        if count >= min_support_count:
            # What: If yes, adds it to our L1 dictionary.
            # Why: We use `frozenset([item])` (an immutable, unchangeable set) 
            #      because dictionary keys *must* be immutable. 
            #      This `frozenset` format is required for the 'join' step later.
            L1[frozenset([item])] = count
            
    # What: Returns the dictionary of frequent 1-itemsets.
    return L1

# --- 3. Helper Function: generate_candidates ---
def generate_candidates(Lk_minus_1, k):
    """
    Generates candidate k-itemsets (Ck) from frequent (k-1)-itemsets (L(k-1)).
    Example: L2 = {{A, B}, {A, C}} -> Join -> C3 = {{A, B, C}}
    """
    # What: Creates an empty set to store the new candidates.
    Ck = set()
    
    # What: Converts the keys of the L(k-1) dictionary (which are frozensets) into a list.
    # Why: So we can use indexes (like Lk_list[i]) to loop and compare them.
    Lk_list = list(Lk_minus_1.keys())
    
    # What: A loop to compare every itemset with every *other* itemset.
    for i in range(len(Lk_list)):
        # What: `j` starts from `i + 1` to avoid duplicates (like {A,B} vs {B,A})
        #       and to avoid comparing an itemset with itself.
        for j in range(i + 1, len(Lk_list)):
            itemset1 = Lk_list[i]
            itemset2 = Lk_list[j]
            
            # --- This is the "Join" step ---
            # What: Combines the two itemsets using a set union.
            #       e.g., {A, B} union {A, C} -> {A, B, C}
            union = itemset1.union(itemset2)
            
            # What: Checks if the new, combined set has *exactly* k items.
            # Why: This is the Apriori "join" rule. It only joins sets that 
            #      share k-2 items. Checking if the union is size k 
            #      is a fast way to do this.
            #      e.g., k=3. {A, B} and {A, C} -> union is 3. We keep {A, B, C}.
            #      e.g., k=3. {A, B} and {C, D} -> union is 4. We reject.
            if len(union) == k:
                Ck.add(union)
    
    # What: Returns the set of new k-item candidates.
    return Ck

# --- 4. Main Function: apriori ---
def apriori(transactions, min_support_count):
    """Finds all frequent itemsets from a list of transactions."""
    
    # What: Converts each transaction (a list) into a set.
    # Why: Checking if a candidate is a *subset* of a transaction
    #      is *much* faster with sets than with lists.
    transaction_sets = [set(t) for t in transactions]
    
    # --- Step 1. Find L1 ---
    # What: Calls our helper function to get the frequent 1-itemsets.
    L1 = find_frequent_1_itemsets(transactions, min_support_count)
    
    if not L1:
        return {} # What: If L1 is empty, stop.
                  # Why: No frequent items means no frequent pairs, triples, etc.

    # What: This dictionary will store ALL frequent sets (L1, L2, L3...).
    #       We initialize it with L1.
    all_frequent_itemsets = L1.copy() 
    
    # What: This variable holds the *last* set of frequent items we found (L(k-1)).
    # Why: We need L(k-1) to generate the next candidates (Ck).
    Lk_minus_1 = L1
    
    # What: k is the size of the itemsets we are *about to look for*.
    k = 2 
    
    # --- Main Algorithm Loop ---
    # What: A loop that will run as long as we keep finding new frequent itemsets.
    while True:
        # --- Step 2. Generate Ck ---
        # What: Call our helper function to generate Ck from L(k-1).
        #       e.g., if k=2, use L1 to generate C2.
        Ck = generate_candidates(Lk_minus_1, k)
        
        if not Ck:
            break # What: If no new candidates were generated, we are done.
                  # Why: We can't find any more frequent sets.
            
        # --- Step 3. Prune Ck to find Lk ---
        
        # What: A counter for our new candidates (Ck).
        candidate_counts = defaultdict(int)
        
        # What: Loops through every transaction (as a set).
        for transaction in transaction_sets:
            # What: Loops through every candidate (e.g., {A, B}) in Ck.
            for candidate in Ck:
                # What: Checks if the candidate is a subset of the transaction.
                #       e.g., is {A, B} a subset of {A, B, C}? Yes.
                # Why: This is how we count the support for the candidate.
                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1
        
        # What: This dictionary will store the *new* frequent k-itemsets (Lk).
        Lk = {}
        
        # What: Loops through our counted candidates.
        for candidate, count in candidate_counts.items():
            # What: Checks if the candidate meets the minimum support.
            if count >= min_support_count:
                # What: If yes, add it to Lk.
                Lk[candidate] = count
        
        if not Lk:
            break # What: If Lk is empty, we are done.
                  # Why: Even if we generated candidates (Ck), none of them 
                  #      were frequent. We can't generate a C(k+1) from an empty Lk.
            
        # --- Prepare for Next Iteration ---
        
        # What: Adds all the new frequent sets (Lk) to our master list.
        all_frequent_itemsets.update(Lk) 
        
        # What: Sets L(k-1) to be the Lk we just found.
        # Why: To prepare for the *next* loop (e.g., use L2 to find L3).
        Lk_minus_1 = Lk
        
        # What: Increments the itemset size.
        # Why: We are now ready to look for the *next* size (e.g., k=3).
        k += 1
        
    # What: Returns the master dictionary containing all frequent itemsets (L1, L2, L3...).
    return all_frequent_itemsets

# --- Example Usage ---
if __name__ == "__main__":
    # Simple transaction dataset
    dataset = [
        ['A', 'B', 'C'],
        ['A', 'C', 'D'],
        ['B', 'C', 'D'],
        ['A', 'B', 'D'],
        ['A', 'B', 'C', 'D']
    ]

    # Set minimum support (e.g., must appear in 3 transactions)
    min_support = 3

    # What: Calls the main Apriori function.
    frequent_itemsets = apriori(dataset, min_support)

    # What: The rest of this is just for printing the results nicely.
    print("--- Apriori Algorithm Results ---")
    print(f"Minimum Support Count: {min_support}\n")
    print("Frequent Itemsets (and their support counts):\n")
    
    # --- Group results by size for clear output ---
    grouped_sets = defaultdict(list)
    for itemset, count in frequent_itemsets.items():
        # What: `len(itemset)` gives the size (1, 2, 3...).
        #       We convert the frozenset back to a list for nice printing.
        grouped_sets[len(itemset)].append((list(itemset), count))
        
    # What: Loops through the sizes (1, 2, 3...) in order.
    for k in sorted(grouped_sets.keys()):
        print(f"  --- Size {k} (L{k}) ---")
        # What: Loops through all the frequent sets of that size.
        for itemset, count in grouped_sets[k]:
            print(f"  {itemset}: {count}")