"""A Hamiltonian that changes in time.

A time step replaces it by its average. This is accurate if the Hamiltonian changes smoothly during the step. Where it jumps, the step has to be
divided, so the jumps are located first."""
import numpy as np

from .operators import as_operator

INTERVALS_PER_STEP = 4
DEPTH = 24                       # a jump is located by halving an interval so many times
SMOOTH = 0.6                     # half an interval has about half of the change, and one with a jump almost all of it
EVALUATIONS_PER_INTERVAL = 20    # on average; the search ends there if the Hamiltonian is rough everywhere
NODES, WEIGHTS = np.polynomial.legendre.leggauss(3)


class Drive:
    """The function of time that the user has written, and its jumps. Times count from the beginning of the evolution, also if it runs backwards."""

    def __init__(self, function, duration, time_step):
        self.function, self.direction, self.jumps, self.time_step = function, -1 if duration < 0 else 1, [], time_step
        intervals = INTERVALS_PER_STEP * max(1, int(np.ceil(abs(duration) / time_step - 1e-9)))
        times = np.linspace(0, abs(duration), intervals + 1)
        inside = 1e-6 * times[1]                         # the function may be undefined at the very beginning or end
        times[0], times[-1] = inside, times[-1] - inside
        if duration:
            self.evaluations_left = EVALUATIONS_PER_INTERVAL * intervals
            operators = [self.at(time) for time in times]
            for start, end, first, last in zip(times, times[1:], operators, operators[1:]):
                self.search(start, end, first, last, largest_coefficient(last - first), DEPTH)

    def at(self, time):
        return as_operator(self.function(self.direction * time))

    def search(self, start, end, first, last, largest_change, depth):
        """Add the jumps between two times to self.jumps, given the Hamiltonian at both of them."""
        change, middle = largest_coefficient(last - first), (start + end) / 2
        if depth == 0:
            if change > 2.0 ** (-DEPTH / 2) * largest_change:
                self.jumps.append(middle)
            return
        if self.evaluations_left <= 0:
            return
        self.evaluations_left -= 1
        halfway = self.at(middle)
        changes = [largest_coefficient(halfway - first), largest_coefficient(last - halfway)]
        negligible = 1e-9 * max(map(largest_coefficient, (first, halfway, last)))
        for part, part_change in zip(((start, middle, first, halfway), (middle, end, halfway, last)), changes):
            if part_change > max(SMOOTH * change, negligible):
                self.search(*part, max(largest_change, part_change), depth - 1)

    def smooth_pieces(self, start, end, divisions):
        """[(time, start, length), ...] for the parts of a time step between the jumps inside it, each of them divided further. The time belongs to
        the gates of this part. Without divisions all parts belong to the end of the time step."""
        margin = 1e-4 * (end - start)
        cuts = [start] + [jump for jump in self.jumps if start + margin < jump < end - margin] + [end]
        if divisions == 1:
            return [(end, first, last - first) for first, last in zip(cuts, cuts[1:])]
        points = [first + number * (last - first) / divisions for first, last in zip(cuts, cuts[1:]) for number in range(divisions)] + [end]
        return [(last, first, last - first) for first, last in zip(points, points[1:])]

    def average(self, start, end):
        return sum(0.5 * weight * self.at(start + 0.5 * (1 + node) * (end - start)) for node, weight in zip(NODES.tolist(), WEIGHTS.tolist()))


def largest_coefficient(operator):
    return max(map(abs, operator.terms.values()), default=0.0)
