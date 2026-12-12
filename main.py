import os
import sys


def solve_component(adj, verts, comp):
    nn = len(verts)
    n_all = len(adj)
    static_deg = [0] * n_all
    for v in verts:
        static_deg[v] = (adj[v] & comp).bit_count()
    if sum(map(static_deg.__getitem__, verts)) == nn * (nn - 1):
        return nn
    order = sorted(verts, key=static_deg.__getitem__, reverse=True)
    # degree-order greedy colouring (upper bound)
    classes = []
    for v in order:
        av = adj[v]
        placed = -1
        for i in range(len(classes)):
            if av & classes[i] == 0:
                placed = i
                break
        if placed < 0:
            classes.append(1 << v)
        else:
            classes[placed] |= 1 << v
    ub = len(classes)
    if ub == 1:
        return 1
    # seed-free greedy clique (lower bound): repeatedly take the candidate
    # with most neighbours inside the candidate set
    cand = comp
    lb = 0
    while cand:
        bv = -1
        bk = -1
        m = cand
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            k = (adj[v] & cand).bit_count()
            if k > bk:
                bk = k
                bv = v
        lb += 1
        if lb >= ub:
            return ub
        cand &= adj[bv]

    # DSATUR branch and bound: prove no colouring with < best colours.
    # selk[v] = 64 * (#colours among coloured neighbours of v) + static_deg[v]
    best = [ub]
    satmask = [0] * n_all
    selk = static_deg[:]
    rem = order[:]

    def dfs(colored_count, num_colors, colored_mask,
            adj=adj, comp=comp, satmask=satmask, selk=selk, rem=rem,
            nn=nn, lb=lb, best=best):
        b = best[0]
        if b <= lb or num_colors >= b:
            return
        if colored_count == nn:
            best[0] = num_colors
            return
        bv = max(rem, key=selk.__getitem__)
        bidx = rem.index(bv)
        rem[bidx] = rem[-1]
        rem.pop()
        v = bv
        forb = satmask[v]
        ncm = colored_mask | (1 << v)
        if colored_count + 1 == nn:
            if forb != (1 << num_colors) - 1:
                if num_colors < b:
                    best[0] = num_colors
            elif num_colors + 1 < b:
                best[0] = num_colors + 1
            rem.append(v)
            rem[bidx], rem[-1] = rem[-1], rem[bidx]
            return
        nb_all = adj[v] & comp & ~colored_mask
        cbit = 1
        for c in range(num_colors):
            if forb & cbit:
                cbit <<= 1
                continue
            changed = []
            dead = False
            check_dead = (num_colors == b - 1)
            nb = nb_all
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                if satmask[u] & cbit == 0:
                    satmask[u] |= cbit
                    selk[u] += 64
                    changed.append(u)
                    if check_dead and selk[u] >> 6 == num_colors:
                        dead = True
                        break
            if not dead:
                dfs(colored_count + 1, num_colors, ncm)
            for u in changed:
                satmask[u] ^= cbit
                selk[u] -= 64
            cbit <<= 1
            b = best[0]
            if b <= lb:
                rem.append(v)
                rem[bidx], rem[-1] = rem[-1], rem[bidx]
                return
        if num_colors + 1 < b:
            cbit = 1 << num_colors
            nc = num_colors + 1
            changed = []
            dead = False
            check_dead = (nc == b - 1)
            nb = nb_all
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                if satmask[u] & cbit == 0:
                    satmask[u] |= cbit
                    selk[u] += 64
                    changed.append(u)
                    if check_dead and selk[u] >> 6 == nc:
                        dead = True
                        break
            if not dead:
                dfs(colored_count + 1, nc, ncm)
            for u in changed:
                satmask[u] ^= cbit
                selk[u] -= 64
        rem.append(v)
        rem[bidx], rem[-1] = rem[-1], rem[bidx]

    dfs(0, 0, 0)
    return best[0]


def solve_one(adj, n):
    if n <= 1:
        return 1
    ans = 1
    remaining = (1 << n) - 1
    while remaining:
        lsb = remaining & -remaining
        comp = lsb
        frontier = lsb
        remaining ^= lsb
        while frontier:
            neigh = 0
            f = frontier
            while f:
                bbit = f & -f
                neigh |= adj[bbit.bit_length() - 1]
                f ^= bbit
            neigh &= remaining
            if not neigh:
                break
            comp |= neigh
            remaining ^= neigh
            frontier = neigh
        verts = []
        m = comp
        while m:
            bbit = m & -m
            verts.append(bbit.bit_length() - 1)
            m ^= bbit
        if len(verts) > 1:
            c = solve_component(adj, verts, comp)
            if c > ans:
                ans = c
    return ans


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    data = None
    out_path = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    if names:
        names.sort()
        chosen = None
        for nm in names:
            if nm.endswith(".in"):
                chosen = nm
                break
        if chosen is None:
            chosen = names[0]
        with open(os.path.join(in_dir, chosen), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, chosen[:-3] + ".out" if chosen.endswith(".in") else chosen + ".out")
    else:
        data = sys.stdin.buffer.read()

    nums = list(map(int, data.split()))
    if not nums:
        return
    out_lines = []
    idx = 0
    t = nums[idx]
    idx += 1
    for _ in range(t):
        if idx + 1 >= len(nums):
            break
        n = nums[idx]
        m = nums[idx + 1]
        idx += 2
        adj = [0] * n
        seg = nums[idx:idx + 2 * m]
        idx += 2 * m
        for u, v in zip(seg[0::2], seg[1::2]):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out_lines.append(str(solve_one(adj, n)))
    out = "\n".join(out_lines)
    if out:
        out += "\n"
    if out_path is not None:
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError:
            pass
        with open(out_path, "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
