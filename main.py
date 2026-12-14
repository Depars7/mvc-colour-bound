"""Exact minimum vertex cover size for a batch of small graphs.

Method: split each graph into connected components; strip leaves
(a leaf's neighbour is in some minimum cover) and isolated vertices;
then solve each remaining core as a maximum independent set, which is
a maximum clique in the complement graph, with Tomita-style greedy
colouring branch and bound over integer bitmasks. A multi-seed greedy
independent set gives the first lower bound. Answer per graph is
vertices minus the largest independent set, plus forced leaf picks.
Deterministic, standard library only, no network and no randomness.
"""

import os
import sys


def greedy_mis(adj, verts, order):
    """Size of a greedy independent set taking vertices in `order`."""
    blocked = 0
    size = 0
    for v in order:
        bit = 1 << v
        if not blocked & bit:
            size += 1
            blocked |= bit | adj[v]
    return size


def max_clique(cadj, verts, best):
    """Tomita MCS: largest clique in complement adjacency `cadj`.

    `best` is a lower bound already known; returns the clique size.
    """
    # Greedy colouring of the candidate list: returns (order, colours)
    # with colours non-decreasing, each colour class an independent set
    # in the complement (so a clique takes at most one per class).
    def colour_sort(cands):
        order = []
        colours = []
        rest = cands
        colour = 0
        while rest:
            colour += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colours.append(colour)
                rest &= ~lsb
                avail &= ~lsb
                avail &= ~cadj[v]
        return order, colours

    def expand(cands, depth):
        nonlocal best
        order, colours = colour_sort(cands)
        prefix = 0
        prefixes = []
        for v in order:
            prefixes.append(prefix)
            prefix |= 1 << v
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            new = prefixes[i] & cadj[v]
            if new:
                expand(new, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cands &= ~(1 << v)

    expand(verts, 0)
    return best


def cover_size(adj, n):
    """Minimum vertex cover size of one graph given adjacency masks."""
    alive = (1 << n) - 1
    forced = 0
    # Leaf stripping: a degree-1 vertex forces its neighbour in.
    changed = True
    while changed:
        changed = False
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m &= ~lsb
            if not alive & lsb:
                continue
            nbrs = adj[v] & alive
            if not nbrs:
                alive &= ~lsb
                changed = True
            elif nbrs & (nbrs - 1) == 0:
                forced += 1
                alive &= ~lsb
                alive &= ~nbrs
                changed = True
    if not alive:
        return forced
    # Connected components of what is left, solved one by one.
    total = forced
    rest = alive
    while rest:
        seed = rest & -rest
        comp = seed
        frontier = seed
        while frontier:
            grow = 0
            f = frontier
            while f:
                lsb = f & -f
                grow |= adj[lsb.bit_length() - 1]
                f &= ~lsb
            frontier = grow & rest & ~comp
            comp |= frontier
        rest &= ~comp
        verts = []
        m = comp
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m &= ~lsb
        k = len(verts)
        # Lower bound: greedy independent sets, cheapest orders first.
        by_deg = sorted(verts, key=lambda v: (adj[v] & comp).bit_count())
        best = greedy_mis(adj, verts, by_deg)
        if best < k:
            best = max(best, greedy_mis(adj, verts, verts))
            best = max(best, greedy_mis(adj, verts, by_deg[::-1]))
        if best < k:
            cadj = [0] * n
            for v in verts:
                cadj[v] = comp & ~adj[v] & ~(1 << v)
            best = max_clique(cadj, comp, best)
        total += k - best
    return total


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        nums = list(map(int, fh.read().split()))
    pos = 1
    answers = []
    for _ in range(nums[0]):
        n, m = nums[pos], nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u, v = nums[pos], nums[pos + 1]
            pos += 2
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        answers.append(str(cover_size(adj, n)))
    os.makedirs(out_dir, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()


def _self_check():
    # Triangle needs 2, a square cycle needs 2, a star needs 1.
    tri = [0b110, 0b101, 0b011]
    assert cover_size(tri, 3) == 2
    square = [0b1010, 0b0101, 0b1010, 0b0101]
    assert cover_size(square, 4) == 2
