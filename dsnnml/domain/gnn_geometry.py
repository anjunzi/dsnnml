"""Pure fixed-annulus neighbor identities shared by runtime and Shape reporting."""


def annulus_neighbors(n_rings, n_sectors, *, include_self):
    """Return unique directed neighbors in runtime order; callers validate size.

    SAGE only has a self edge when one sector wraps to itself; GAT explicitly
    starts with self. One/two-sector periodic duplicates must not inflate degree.
    """
    rows = []
    for i in range(n_rings):
        for j in range(n_sectors):
            idx = i * n_sectors + j
            neighbors = [idx] if include_self else []
            for other in (i * n_sectors + (j + 1) % n_sectors, i * n_sectors + (j - 1) % n_sectors):
                if other not in neighbors:
                    neighbors.append(other)
            if i + 1 < n_rings:
                neighbors.append((i + 1) * n_sectors + j)
            if i - 1 >= 0:
                neighbors.append((i - 1) * n_sectors + j)
            rows.append(neighbors)
    return rows
