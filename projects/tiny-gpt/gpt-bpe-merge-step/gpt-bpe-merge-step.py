
from collections import Counter

def merge_most_frequent(ids: list, new_id: int) -> tuple:
    if len(ids) < 2:
        return None, ids.copy()

    # Step 1: Count neighbouring pairs
    pairs = Counter(zip(ids, ids[1:]))

    # Step 2: Find the most frequent pair
    pair = max(pairs, key=pairs.get)

    # Step 3: Merge occurrences
    new_ids = []
    i = 0

    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1

    return pair, new_ids
