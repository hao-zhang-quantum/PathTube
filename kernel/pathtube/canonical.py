"""Labels for the sites of a window that do not depend on how its qubits are numbered.

Two windows pose the same problem if one is a translated, rotated, reflected or otherwise renumbered copy of the other. With these labels both are
written in the same way, and the problem is solved once. The sites are told apart by what happens on them and on their neighbours, as far as this
goes. If some still look alike, one of them is singled out, each in turn, and the labels are used for which the list of couplings comes first.

The search ends after a fixed number of attempts. Two copies may then get different labels, and the problem is solved twice. Windows with different
problems never look the same, because their complete description is compared.
"""
ATTEMPTS = 48


def ranks(values):
    order = {value: rank for rank, value in enumerate(sorted(set(values)))}
    return [order[value] for value in values]


def refined(colors, neighbours):
    """Sites with the same color get different ones if they have different neighbours, until nothing changes."""
    colors, different = ranks(colors), len(set(colors))
    while different < len(colors):
        colors = ranks([(color, tuple(sorted((kind, colors[other]) for kind, other in near))) for color, near in zip(colors, neighbours)])
        before, different = different, len(set(colors))
        if different == before:
            break
    return colors


def canonical_labels(sites, couplings):
    """(the new label of every site, a complete description of the window in these labels). `sites` is what happens on every site, and `couplings`
    a list of (first site, second site, kind, whether the two sites can be exchanged)."""
    neighbours = [[] for _ in sites]
    for first, second, kind, symmetric in couplings:
        neighbours[first].append(((kind, 0), second))
        neighbours[second].append(((kind, 0 if symmetric else 1), first))
    best, waiting, attempts = None, [ranks(sites)], 0
    while waiting and attempts < ATTEMPTS:
        colors = refined(waiting.pop(), neighbours)
        members = {}
        for site, color in enumerate(colors):
            members.setdefault(color, []).append(site)
        alike = next((members[color] for color in sorted(members) if len(members[color]) > 1), None)
        if alike is not None:
            waiting += [[2 * color - (site == chosen) for site, color in enumerate(colors)] for chosen in alike]
            continue
        attempts += 1
        description = tuple(sorted((*(sorted((colors[first], colors[second])) if symmetric else (colors[first], colors[second])), kind)
                                   for first, second, kind, symmetric in couplings))
        if best is None or description < best[1]:
            best = colors, description
    labels, description = best
    return labels, (tuple(what for _, what in sorted(zip(labels, sites))), description)
