import bisect
import hashlib
import json
import random


def query_workload(records, count=16, seed=42):
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Query count must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Query seed must be a nonnegative integer")
    rng = random.Random(seed)
    limit = (1 << records.key_width) - 1
    present = [records.keys[rng.randrange(records.n)] for _ in range((count + 1) // 2)] if records.n else []
    candidates = {0, limit}
    for key in records.keys:
        if key:
            candidates.add(key - 1)
        if key < limit:
            candidates.add(key + 1)
    def contains(value):
        index = bisect.bisect_left(records.keys, value)
        return index < records.n and records.keys[index] == value
    absent = sorted(value for value in candidates if not contains(value))
    points = present + [absent[rng.randrange(len(absent))] for _ in range(count - len(present))] if absent else present
    if not points:
        points = [0] * count
    while len(points) < count:
        points.append(records.keys[rng.randrange(records.n)])
    rng.shuffle(points)
    ranges = [(0, limit), (limit, 0)] if limit else [(0, 0)]
    if records.n:
        for fraction in (0, 1 / 16, 1 / 4, 1 / 2, 1):
            span = max(1, min(records.n, round(records.n * fraction)))
            start = rng.randrange(records.n - span + 1)
            ranges.append((records.keys[start], records.keys[start + span - 1]))
        ranges.extend((value, value) for value in points[:max(1, count // 4)])
    if absent:
        ranges.append((absent[0], absent[0]))
    while len(ranges) < count:
        a, b = rng.randrange(limit + 1), rng.randrange(limit + 1)
        ranges.append((min(a, b), max(a, b)))
    ranges = ranges[:count]
    range_rows = []
    for a, b in ranges:
        low = bisect.bisect_left(records.keys, a)
        high = bisect.bisect_right(records.keys, b) if a <= b else low
        matches = max(0, high - low)
        range_rows.append({"lower": a, "upper": b, "first": low, "matches": matches,
                           "selectivity": matches / records.n if records.n else 0,
                           "reversed": a > b})
    result = {"seed": seed, "points": points, "ranges": range_rows,
              "point_present": sum(contains(x) for x in points),
              "point_absent": sum(not contains(x) for x in points),
              "policy": "present and absent domain queries; quantile-width, singleton, empty, full and reversed ranges",
              "independent_of_model_fit": True}
    result["fingerprint"] = hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return result
