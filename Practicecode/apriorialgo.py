from collections import defaultdict

def frequent_1_itemset(transactions, min_support_count):
    item_counts = defaultdict(int)
    for transaction in transactions:
        for item in transaction:
            item_counts[item] += 1

    L1 = {}
    for item, count in item_counts.items():
        if count >= min_support_count:
            L1[frozenset([item])] = count

    return L1

def generate_candidates(Lk_minus_1, k):
    Ck = set()
    Lk_list = list(Lk_minus_1.keys())
    for i in range(len(Lk_list)):
        for j in range(i + 1, len(Lk_list)):
            itemset1 = Lk_list[i]
            itemset2 = Lk_list[j]

            union = itemset1.union(itemset2)
            if len(union) == k:
                Ck.add(union)

    return Ck

def apriori(transactions, min_support_count):
    transaction_sets = [set(t) for t in transactions]
    k = 2
    L1 = frequent_1_itemset(transactions, min_support_count)
    if not L1:
        return {}
    all_frequent_itemsets = L1.copy()
    Lk_minus_1 = L1

    while True:
        Ck = generate_candidates(Lk_minus_1, k)
        if not Ck:
            break

        candidate_counts = defaultdict(int)
        for transaction in transaction_sets:
            for candidate in Ck:
                if candidate.issubset(transaction):
                    candidate_counts[candidate] += 1

        Lk = {}
        for candidate, count in candidate_counts.items():
            if count >= min_support_count:
                Lk[candidate] = count

        if not Lk:
            break

        all_frequent_itemsets.update(Lk)
        Lk_minus_1 = Lk
        k += 1
        
    return all_frequent_itemsets

if __name__ == "__main__":
    dataset = [
        ['A', 'B', 'C'],
        ['A', 'C', 'D'],
        ['B', 'C', 'D'],
        ['A', 'B', 'D'],
        ['A', 'B', 'C', 'D']
    ]

    min_support = 3

    frequent_itemsets = apriori(dataset, min_support)

    print("--- Apriori Algorithm Results ---")
    print(f"Minimum Support Count: {min_support}\n")
    print("Frequent Itemsets (and their support counts):\n")
    
    grouped_sets = defaultdict(list)
    for itemset, count in frequent_itemsets.items():
        grouped_sets[len(itemset)].append((list(itemset), count))
        
    for k in sorted(grouped_sets.keys()):
        print(f"  --- Size {k} (L{k}) ---")
        for itemset, count in grouped_sets[k]:
            print(f"  {itemset}: {count}")