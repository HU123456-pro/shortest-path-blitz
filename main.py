"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in, writes answers to /output/<id>.out.
Directed graph, non-negative integer weights (0 .. 10^12), exact integer
answers. Queries are grouped by source; each distinct source gets one
Dijkstra run that stops as soon as every target asked from that source
has been settled, so repeated queries and shared sources are free.

Speed choices (pure standard library):
- bulk parse with map(int, data.split());
- adjacency built from strided slices zipped together;
- heap entries are single ints (dist << 15 | node; N <= 25000 < 2^15),
  which heapq compares faster than (dist, node) tuples;
- when every weight is <= 64, Dial's circular-bucket Dijkstra replaces
  the heap (the many-ties style graphs);
- one dist array is reused across sources, reset only for touched
  nodes, so many-source cases on small components stay cheap.
Falls back to stdin/stdout when /input is not present (local testing).
"""

import os
import sys
from heapq import heappop, heappush

INF = 10 ** 30
DIAL_MAX_W = 64


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    n, m, q = nums[0], nums[1], nums[2]
    q0 = 3 + 3 * m

    if m == 0:
        ans = [0 if s == t else -1
               for s, t in zip(nums[q0::2], nums[q0 + 1::2])]
        return ("\n".join(map(str, ans)) + "\n").encode()

    adj = [[] for _ in range(n)]
    max_w = 0
    for u, v, w in zip(nums[3:q0:3], nums[4:q0:3], nums[5:q0:3]):
        if w > max_w:
            max_w = w
        if u != v:  # a self-loop can never shorten a path (w >= 0)
            adj[u].append((v, w))

    # Group query indices by source.
    by_source = {}
    for qi, (s, t) in enumerate(zip(nums[q0::2], nums[q0 + 1::2])):
        group = by_source.get(s)
        if group is None:
            by_source[s] = [(t, qi)]
        else:
            group.append((t, qi))
    del nums

    ans = [-1] * q
    dist = [INF] * n
    if max_w <= DIAL_MAX_W:
        settled = bytearray(n)
        size = max_w + 1
        for s, group in by_source.items():
            targets = {t for t, _ in group}
            remaining = len(targets)
            touched = [s]
            dist[s] = 0
            buckets = [[] for _ in range(size)]
            buckets[0].append(s)
            pending = 1
            d = 0
            done = False
            while pending and not done:
                bucket = buckets[d % size]
                while bucket:
                    u = bucket.pop()
                    pending -= 1
                    if settled[u] or dist[u] != d:
                        continue
                    settled[u] = 1
                    if u in targets:
                        remaining -= 1
                        if remaining == 0:
                            done = True
                            break
                    for v, w in adj[u]:
                        nd = d + w
                        dv = dist[v]
                        if nd < dv:
                            if dv == INF:
                                touched.append(v)
                            dist[v] = nd
                            buckets[nd % size].append(v)
                            pending += 1
                d += 1
            for t, qi in group:
                dv = dist[t]
                ans[qi] = -1 if dv == INF else dv
            for x in touched:
                dist[x] = INF
                settled[x] = 0
    else:
        for s, group in by_source.items():
            targets = {t for t, _ in group}
            remaining = len(targets)
            touched = [s]
            dist[s] = 0
            heap = [s]  # key = dist << 15 | node, dist 0 here
            while heap:
                key = heappop(heap)
                u = key & 32767
                d = key >> 15
                if d != dist[u]:
                    continue
                if u in targets:
                    remaining -= 1
                    if remaining == 0:
                        break
                for v, w in adj[u]:
                    nd = d + w
                    dv = dist[v]
                    if nd < dv:
                        if dv == INF:
                            touched.append(v)
                        dist[v] = nd
                        heappush(heap, (nd << 15) | v)
            for t, qi in group:
                dv = dist[t]
                ans[qi] = -1 if dv == INF else dv
            for x in touched:
                dist[x] = INF

    return ("\n".join(map(str, ans)) + "\n").encode()


def main():
    try:
        names = os.listdir(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.environ.get("MAKEFUN_INPUT_DIR", "/input") + "/" + name, "rb") as f:
            data = f.read()
        out = solve(data)
        stem = name[:-3] if name.endswith(".in") else name
        with open(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output") + "/" + stem + ".out", "wb") as f:
            f.write(out)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
