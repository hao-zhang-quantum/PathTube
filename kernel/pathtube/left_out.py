"""What the couplings that do not fit into the windows can still change.

Couplings that fall off slowly with the distance are taken in little by little, and so are the partners of a site that has very many of them. Then
every family of windows adds only a small part, and a small change of the value does not say that the rest is small. So the rest is measured, too.

Without fields, a site that is coupled to the observable by Z Z changes its value by a factor 1 + x, where |x| is no more than twice the strength of
the coupling. The product of these factors is a sum over all sets of such sites, and the windows contain the sets that fit into one of them together
with the observable. The sum of |x| |x'| ... over the other sets, divided by the sum over all of them, is the part that is left out. If one family of
windows added a part p and changed the value by c, then what is left out can change it by c / p for every part.

This is asked for every term of the observable by itself: for all of its sites together, for each of them, for the term together with the sites that
are strongly coupled to it, and for single sites near it. In a sum over everything, strong couplings in one place, which may have no effect, would
hide weak ones in another.

For the term together with other sites, only weak couplings count. The windows grow along the strong ones first, and then the value itself shows how
much they matter. A site near the term counts if much more is left out there than at the term. Otherwise the term itself shows how much is missing,
as in a system with the same long-range couplings everywhere."""
from heapq import heappop, heappush

import numpy as np

from .windows import TOLERANCE, number_of_sites, region_of, sites_of

MUCH_MORE = 2                    # times what is left out at the term
WEAK = 0.5                       # couplings of the sites around a term, in units of the strongest one of the term
MOST_PLACES = 20                 # near every term
LEAST_INFLUENCE = 1e-3           # of a site on a term
SITES_AROUND = 200               # of every site of the observable that are looked at


class LeftOut:
    """`terms` are (coefficient, support) for every term of the observable. `scale` is the size of what is compared, in units of the observable.
    `perturbation` is {pair of sites: strength} if the derivative with respect to it is compared; a coupling of strength 1 changes the value like one
    in the Hamiltonian during the whole evolution."""

    def __init__(self, families, terms, scale=1.0, perturbation=None):
        self.families, self.scale, self.coefficients = families, scale, {}
        for coefficient, support in terms:
            if coefficient:
                self.coefficients[support] = self.coefficients.get(support, 0.0) + abs(coefficient)
        self.perturbation = {}
        for (site, other), strength in (perturbation or {}).items():
            self.perturbation.setdefault(site, {})[other] = self.perturbation.setdefault(other, {})[site] = strength
        self.known, self.known_places, self.known_around, self.tables, few = {}, {}, {}, {}, min(families.sizes, default=np.inf)
        self.crowded = {site: sum(np.log1p(min(2 * strength, 2.0)) for strength in families.graph.strengths[site].values())
                        for site, near in families.graph.neighbours.items() if number_of_sites(near) >= few}

    def places(self, support):
        """(region, influence on the term) for everything that is asked by itself."""
        if support not in self.known_places:
            alone, strong = [1 << site for site in sites_of(support)], support
            for site in sites_of(support):
                strong |= self.families.graph.strong.get(site, 0)
            self.known_places[support] = [(region, 1.0) for region in dict.fromkeys([support, *alone, strong])] + self.places_near(support)
        return self.known_places[support]

    def places_near(self, support):
        """The sites near a term that could change it most by their partners. Those with few partners are part of small windows."""
        influences = {}
        for site in sites_of(support):
            for other, influence in self.around(site).items():
                if other in self.crowded and not support >> other & 1:
                    influences[other] = max(influences.get(other, 0.0), influence)
        order = sorted(influences, key=lambda other: -np.log(influences[other]) - self.crowded[other])
        return [(1 << other, influences[other]) for other in order[:MOST_PLACES]]

    def around(self, site):
        """{other site: its influence on the site} for those with the largest influence, which is a product along the path between them."""
        if site not in self.known_around:
            found, waiting = {}, [(-1.0, site)] if self.crowded else []
            while waiting and len(found) < SITES_AROUND:
                influence, nearest = heappop(waiting)
                if nearest not in found:
                    found[nearest] = -influence
                    for other, strength in self.families.graph.strengths.get(nearest, {}).items():
                        further = influence * min(1.0, 2 * strength)
                        if other not in found and further < -LEAST_INFLUENCE:
                            heappush(waiting, (further, other))
            self.known_around[site] = found
        return self.known_around[site]

    def table_of_regions(self, support, size):
        """The weights of the windows and overlaps that hold a term, and which sites (columns) belong to which of them (rows)."""
        if (support, size) not in self.tables:
            weights, length = self.families.overlaps(support, size), max(*self.families.graph.neighbours, support.bit_length() - 1) // 8 + 1
            rows = np.frombuffer(b"".join(region.to_bytes(length, "little") for region in weights), dtype=np.uint8).reshape(-1, length)
            self.tables[support, size] = np.array(list(weights.values()), float), np.unpackbits(rows, axis=1, bitorder="little").astype(float)
        return self.tables[support, size]

    def part(self, support, size, place):
        """The part that is left out in a family of windows, in one place that belongs to a term, and all that there is, as a sum of products of
        strengths. Both have a second number for a derivative, from the same sum with one of the factors replaced by its derivative."""
        region, influence = place
        strengths, changing = (partners_of(region, support, couplings) for couplings in (self.families.graph.strengths, self.perturbation))
        partners, near, kinds = sorted(strengths.keys() | changing.keys()), not region & support, 1 + bool(self.perturbation)
        if region & support and region & ~support:
            single = self.families.graph.strengths                    # couplings, one by one
            strongest = max(strength for site in sites_of(support) for other, strength in single.get(site, {}).items() if not support >> other & 1)
            partners = [site for site in partners if all(single.get(site, {}).get(other, 0.0) <= WEAK * strongest for other in sites_of(region))]
        together, factors = region | region_of(partners), 1 + np.minimum([strengths.get(site, 0.0) for site in partners], 2.0)
        derivatives = np.array([changing.get(site, 0.0) for site in partners]) / factors
        everything = influence * np.exp(min(np.log(factors).sum(), 500.0)) * np.array([1.0, derivatives.sum()][:kinds])
        if (not partners or (near and number_of_sites(together | support) <= size) or
                any(window & together == together for window in self.families.holding(support, size))):
            return np.zeros(kinds), everything
        weights, table = self.table_of_regions(support, size)
        inside = table[:, partners] * (table[:, sites_of(region)] if near else 1)           # without the site itself, its partners do not matter
        found = weights * np.exp((inside - 1) @ np.log(factors))       # in units of the sum over all sets
        parts = [found.sum(), found @ (inside @ derivatives) / derivatives.sum() if derivatives.any() else 1.0][:kinds]
        return np.where(1 - np.array(parts) > TOLERANCE, 1 - np.array(parts), 0.0), everything

    def parts(self, sizes):
        """For every place where something is left out in the last family that counts: the parts in all families (rows), and the most that the last
        one can change."""
        if tuple(sizes) not in self.known:
            columns, most = [], []
            for support, coefficient in self.coefficients.items():
                self.tables, at_the_term = {}, np.zeros(1 + bool(self.perturbation))
                for place in self.places(support):
                    near = not place[0] & support
                    if near and self.crowded_too_little(place, at_the_term):
                        continue
                    left, everything = self.part(support, sizes[-1], place)
                    amounts = np.log1p(everything * left)              # compared as sums of strengths, not as products of factors
                    if near:
                        left = np.where(amounts > MUCH_MORE * at_the_term, left, 0.0)
                    else:
                        at_the_term = np.maximum(at_the_term, amounts)
                    if left.any():
                        columns.append(np.array([self.part(support, size, place)[0] for size in sizes[:-1]] + [left]))
                        most.append(coefficient * everything * left)
                        most[-1][0] = self.scale * min(most[-1][0], 2 * coefficient)
            self.known[tuple(sizes)] = (np.hstack(columns), np.hstack(most)) if columns else (np.zeros((len(sizes), 0)), np.zeros(0))
        return self.known[tuple(sizes)]

    def crowded_too_little(self, place, at_the_term):
        """Whether a site near a term cannot count, even if all of its partners are left out."""
        most = np.log1p(place[1] * np.exp(min(self.crowded[sites_of(place[0])[0]], 500.0)))
        return not self.perturbation and most <= MUCH_MORE * at_the_term[0]

    def can_add(self, changes, sizes):
        """What is left out in the last family can change the value by so much, for every time. `changes` are those from one family to the next."""
        parts, most = self.parts(sizes)
        missing = parts[-1] > 0
        if not missing.any():
            return np.zeros(changes.shape[1])
        parts, most = parts[:, missing], most[missing]
        possible, known = np.zeros((changes.shape[1], len(most))), np.zeros(len(most), dtype=bool)
        for change, added in zip(changes, -np.diff(parts, axis=0)):
            grown = added > TOLERANCE * parts[0]
            possible[:, grown] = np.maximum(possible[:, grown], np.multiply.outer(change, parts[-1][grown] / added[grown]))
            known |= grown
        possible[:, ~known] = np.inf
        # Each place could be the one that made the changes. Those that can add no more than some value add no more than it together, and each of the
        # others no more than the most that it can. The value is the one for which this is least.
        order = np.argsort(-possible, axis=1)
        possible, most = np.take_along_axis(possible, order, axis=1), np.cumsum(most[order], axis=1)
        return np.minimum((possible + np.pad(most, ((0, 0), (1, 0)))[:, :-1]).min(axis=1), most[:, -1])


def partners_of(region, support, couplings):
    """{site: twice the strength with which it is coupled to a region} for the sites outside of it and of the support."""
    found = {}
    for site in sites_of(region):
        for other, strength in couplings.get(site, {}).items():
            if not (support | region) >> other & 1:
                found[other] = found.get(other, 0.0) + 2 * strength
    return found


def strengths_of(parts, duration):
    """{pair of qubits: strength} for the parts of a perturbation, {qubits: Operator}."""
    return {qubits: duration * np.linalg.norm(part.matrix(qubits), 2) for qubits, part in parts.items() if len(qubits) == 2}
