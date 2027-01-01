"""Windows on a graph: small sets of sites around an observable, and how often each of them counts.

The sites are the qubits, and two of them are neighbours if a gate acts on both. No lattice has to be given. A window grows from a center: a
site, a pair of neighbours, a shortest loop, or the support of a term of the observable. The site with the largest influence on the center joins
next, and sites with the same influence join together. The influence is a sum over the paths to the center, with a factor for every coupling on the
way that is proportional to its strength. So a window first grows along strong couplings, and to sites that it can reach in several ways. On a
square lattice this gives squares and rectangles, diamonds, and shapes in between. A coupling that is much weaker than others at both of its ends is
no center, because there can be very many of them, as in a chain with couplings at all distances.

A family of windows has one parameter, the largest number of sites. Every center contributes the largest window that is allowed. Windows that
overlap count the same correlations twice, so their overlaps are subtracted, the overlaps of overlaps added, and so on: every set of sites R that
is a window or an overlap gets the weight

    w(R) = 1 - (the sum of the weights of all larger ones that contain R).

Then every connected set of sites that fits into a window counts exactly once.

Sets of sites are integers, in which bit number s says whether site s belongs to the set. On a lattice whose sites are numbered row by row, a
translation is a shift of all bits, so what is known about one part of the lattice can be used in the others.
"""
from collections import Counter
from heapq import heappop, heappush

import numpy as np

GROWTH = 1.125, 1.35             # the sites of a family of windows, in units of those of the family before; more only if there is none
FEWEST_SITES = 4                 # of the first family, unless there is nothing more to hold
INFLUENCE_PER_STEP = 0.25        # the factor for the strongest coupling
STRONG = 0.1                     # couplings that are centers and form loops, in units of the strongest one at one of their ends
MOST_LOOPS_PER_SITE = 50         # if there are more, loops are no centers
MOST_REGIONS = 20_000            # windows and overlaps for one term of the observable; families with more are not used
TOLERANCE = 1e-9                 # for equal influences and distances


def sites_of(region):
    """The sites of a set, in increasing order."""
    found = []
    while region:
        lowest = region & -region
        found.append(lowest.bit_length() - 1)
        region ^= lowest
    return found


def number_of_sites(region):
    return bin(region).count("1")


def region_of(sites):
    region = 0
    for site in sites:
        region |= 1 << site
    return region


class TooManyRegions(ValueError):
    pass


class Graph:
    """Which sites are neighbours, and how strongly they are coupled."""

    def __init__(self, strengths):
        """`strengths` is {(first site, second site): strength of the coupling}."""
        self.neighbours, self.strengths, self.influence = {}, {}, {}
        strongest = max(strengths.values(), default=0.0) or 1.0                                              # 0 if no time passes
        for pair, strength in strengths.items():
            for site, other in (pair, pair[::-1]):
                self.neighbours[site] = self.neighbours.get(site, 0) | 1 << other
                self.strengths.setdefault(site, {})[other] = strength
                self.influence.setdefault(site, {})[other] = INFLUENCE_PER_STEP * max(strength / strongest, 1e-9)
        self.lengths = {site: {other: float(np.log(influence) / np.log(INFLUENCE_PER_STEP)) for other, influence in near.items()}
                        for site, near in self.influence.items()}
        largest = {site: max(near.values()) for site, near in self.influence.items()}
        self.strong = {site: region_of(other for other, influence in near.items() if influence >= STRONG * min(largest[site], largest[other]))
                       for site, near in self.influence.items()}

    def within(self, region, steps=np.inf):
        """The region with all sites that can be reached from it in so many steps."""
        shell = region
        while shell and steps > 0:
            near = 0
            for site in sites_of(shell):
                near |= self.neighbours.get(site, 0)
            shell, steps = near & ~region, steps - 1
            region |= shell
        return region

    @property
    def is_chain(self):
        """Whether the graph consists of chains and rings."""
        return all(number_of_sites(near) <= 2 for near in self.neighbours.values())

    def nearest_outside(self, support, region):
        """The distance from the support to the nearest site outside the region. The strongest coupling has length 1; a weaker one is as long as
        a chain of strong ones with the same influence. Infinite if the region holds everything that is connected to the support."""
        distances, waiting = {}, [(0.0, site) for site in sites_of(support)]
        while waiting:
            distance, site = heappop(waiting)
            if not region >> site & 1:
                return distance
            if site not in distances:
                distances[site] = distance
                for other, length in self.lengths.get(site, {}).items():
                    if other not in distances:
                        heappush(waiting, (distance + length, other))
        return np.inf

    def connected_part(self, region, support):
        """The part of the region that is connected to the support inside the region."""
        found = new = support
        while new:
            near = 0
            for site in sites_of(new):
                near |= self.neighbours.get(site, 0)
            new = near & region & ~found
            found |= new
        return found

    def shortest_loops(self, first, second, longest):
        """All shortest loops of strong couplings through a pair of neighbours, as sets of sites, if they have no more than `longest` sites."""
        shells, seen = [1 << first], 1 << first
        while not shells[-1] >> second & 1:                # the ways from the first site to the second one, without the direct one
            near = 0
            for site in sites_of(shells[-1]):
                near |= self.strong[site] & ~(1 << second if site == first else 0)
            shells.append(near & ~seen)
            seen |= near
            if not shells[-1] or len(shells) > longest:
                return set()
        paths = [(second, 1 << second)]
        for shell in reversed(shells[:-1]):
            paths = [(site, visited | 1 << site) for last, visited in paths for site in sites_of(self.strong[last] & shell)]
        return {visited for _, visited in paths}

    def growing_windows(self, center, most_sites):
        """The windows that grow from a center, from small to large, with no more than `most_sites` sites."""
        window, outside, new = center, {}, dict.fromkeys(sites_of(center), 1.0)
        while number_of_sites(window) <= most_sites:
            yield window
            for site, influence in new.items():
                for other, factor in self.influence.get(site, {}).items():
                    if not window >> other & 1:
                        outside[other] = outside.get(other, 0.0) + influence * factor
            if not outside:
                return
            least = max(outside.values()) * (1 - TOLERANCE)
            new = {site: influence for site, influence in outside.items() if influence >= least}
            for site in new:
                del outside[site]
                window |= 1 << site


class WindowFamilies:
    """The growing families of windows for an observable. `supports` are the sets of qubits on which its terms act; the weights are computed for
    each of them, from the windows that hold it. The sizes up to `usual_sites` are chosen as if
    there were no larger ones."""

    def __init__(self, graph, supports, most_sites, usual_sites=None):
        self.graph, self.supports = graph, sorted(set(supports))
        self.limits = most_sites, usual_sites or most_sites
        usual_sites, sites = usual_sites or most_sites, region_of({site for support in self.supports for site in sites_of(support)})
        near = graph.within(sites, most_sites // 2)
        pairs, loops = [(site, other) for site in sites_of(near) for other in sites_of(graph.strong.get(site, 0) & near) if other > site], set()
        for first, second in pairs:
            loops |= graph.shortest_loops(first, second, most_sites)
            if len(loops) > MOST_LOOPS_PER_SITE * number_of_sites(near):
                loops = set()
                break
        centers = {1 << site for site in sites_of(near)} | {1 << first | 1 << second for first, second in pairs} | loops | set(self.supports)
        self.growths = [windows for windows in (list(graph.growing_windows(center, most_sites)) for center in sorted(centers)) if windows]
        self.parts_of_support = {support: graph.within(support) for support in self.supports}
        self.known_weights, self.known_distances, self.latest = {}, {}, (None, {})
        self.known_windows, self.weights_of = {}, {}                   # for every support and size
        self.sizes = self.useful_sizes(usual_sites, graph.within(sites, usual_sites // 2))

    def useful_sizes(self, usual_sites, usual_centers):
        """The numbers of sites of the families, from small to large. At some numbers, such as 9, 12 and 16 on a square lattice, most windows
        grow at the same time, and at others only a few near the edges, so the former are chosen. Every term of the observable has to fit into a
        window, and so do the strongest couplings of its qubits: what fits into no window would be missing without a trace. Beyond the usual size
        every further site is expensive, and the windows grow by two or three at a time, so that the next family is affordable for longer."""
        windows_of_size = Counter()
        for windows in self.growths:
            windows_of_size.update(size for size, window in ((number_of_sites(window), window) for window in windows)
                                   if (size > usual_sites or not windows[0] & ~usual_centers) and self.holds_a_term(window))
        all_sizes = [size for size in sorted(windows_of_size) if self.distance_covered(size) > 1 + TOLERANCE]
        possible, larger = ([size for size in all_sizes if (size > usual_sites) == is_larger] for is_larger in (False, True))
        sizes, least, most_in_a_step = [], FEWEST_SITES, GROWTH[1] / GROWTH[0]
        while possible or larger:
            if not possible:
                possible, larger, least = larger, [], min(least, max([usual_sites, *sizes[-1:]]) + 2)
                most_in_a_step = 1 + 1 / least
            large_enough = [size for size in possible if size >= least] or [size for size in possible[-1:] if self.is_whole(size)]
            if not large_enough:
                possible = []
                continue
            near = [size for size in large_enough if size <= max(large_enough[0], least * most_in_a_step + TOLERANCE)]
            most = max(windows_of_size[size] for size in near)
            sizes.append(next(size for size in near if 3 * windows_of_size[size] >= 2 * most))
            least = sizes[-1] + 2 if sizes[-1] > usual_sites else GROWTH[0] * sizes[-1]
            possible = [size for size in possible if size > sizes[-1]]
        return sizes

    def holds_a_term(self, window):
        return any(window & support == support for support in self.supports)

    def holding(self, support, size):
        """The windows with no more than `size` sites that hold the support, without those that lie inside another one."""
        if (support, size) in self.known_windows:
            return self.known_windows[support, size]
        if self.latest[0] != size:
            by_site = {}
            for windows in self.growths:
                largest = next((window for window in reversed(windows) if number_of_sites(window) <= size), 0)
                for site in sites_of(largest):
                    by_site.setdefault(site, set()).add(largest)
            self.latest = size, by_site
        found = {window for window in self.latest[1].get(sites_of(support)[0], ()) if window & support == support}
        largest, same_number = [], {}
        for window in found:
            same_number.setdefault(number_of_sites(window), []).append(window)
        for number in sorted(same_number, reverse=True):               # a window can only lie inside one with more sites
            largest += [window for window in same_number[number] if not any(window & other == window for other in largest)]
        self.known_windows[support, size] = largest
        return largest

    def join(self, size, large_windows):
        """Another family: the windows with no more than `size` sites, and one large window {support: window} for every term of the observable. It is
        known by the number of sites of the largest one, which is returned."""
        name = max(map(number_of_sites, large_windows.values()))
        for support, large in large_windows.items():
            self.known_windows[support, name] = [window for window in self.holding(support, size) if window & large != window] + [large]
            self.weights_of.pop((support, name), None)
        self.known_distances.pop(name, None)
        return name

    def windows(self, size):
        """All windows of a family, without those that lie inside another one."""
        return sorted({window for support in self.supports for window in self.holding(support, size)})

    def weights(self, support, size):
        """{region: weight} for the windows that hold the support, and for their overlaps, without those of weight 0. What is not connected to the
        support has no influence on it, and is left out of the regions."""
        return self.weights_and_overlaps(support, size)[0]

    def overlaps(self, support, size):
        """The same with all sites of the regions."""
        return self.weights_and_overlaps(support, size)[1]

    def weights_and_overlaps(self, support, size):
        if (support, size) not in self.weights_of:
            self.weights_of[support, size] = self.find_weights(support, self.holding(support, size))
        return self.weights_of[support, size]

    def find_weights(self, support, windows):
        """Those of a translated copy are known already, if the same sites are neighbours in it."""
        if not windows:
            return {}, {}
        everything = 0
        for window in windows:
            everything |= window
        shift = (everything & -everything).bit_length() - 1
        key = (support >> shift, tuple(sorted(window >> shift for window in windows)),
               tuple((self.graph.neighbours.get(site, 0) & everything) >> shift for site in sites_of(everything)))
        if key not in self.known_weights:
            self.known_weights[key] = [{region >> shift: weight for region, weight in weights.items()}
                                       for weights in self.compute_weights(support, windows)]
        return [{region << shift: weight for region, weight in weights.items()} for weights in self.known_weights[key]]

    def compute_weights(self, support, windows):
        """The windows are added one by one, each without its overlaps with what is there already."""
        weights = Counter()
        for window in windows:
            overlaps = Counter({window: 1})
            for region, weight in weights.items():
                overlaps[window & region] -= weight
            weights.update(overlaps)
            weights = Counter({region: weight for region, weight in weights.items() if weight})
            if len(weights) > MOST_REGIONS:
                raise TooManyRegions
        connected = Counter()
        for region, weight in weights.items():
            connected[self.graph.connected_part(region, support)] += weight
        return {region: weight for region, weight in connected.items() if weight}, weights

    def is_manageable(self, size):
        """Whether the overlaps of the windows are not too many."""
        try:
            return all(self.weights(support, size) is not None for support in self.supports)
        except TooManyRegions:
            return False

    def distance_covered(self, size):
        """The distance from a term of the observable to the nearest site that shares no window with it, for the term for which it is smallest. It
        is 0 if a term fits into no window, and infinite if everything that is connected to the terms is reached."""
        if size not in self.known_distances:
            distances = [self.graph.nearest_outside(support, self.reached(support, size)) for support in self.supports]
            self.known_distances[size] = min(distances, default=0.0)
        return self.known_distances[size]

    def reached(self, support, size):
        """The sites that share a window with a term of the observable."""
        reached = 0
        for window in self.holding(support, size):
            reached |= window
        return reached

    def is_whole(self, size):
        """Whether for every term a single window holds everything that is connected to it. Then the value is exact."""
        return all(any(window & part == part for window in self.holding(support, size)) for support, part in self.parts_of_support.items())
