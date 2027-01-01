"""A path tube in a large window, next to exact small ones.

The small windows around the observable are solved exactly (linked_cluster.py). One large window of up to 62 qubits joins them. By inclusion and
exclusion it counts once, and everything else lies in small windows, so that the error of the path tube is not multiplied.

A path tube discards a part of the state, and its value is off by an amount that depends mostly on the discarded weight. In a smaller window around
the observable, the reference window, the exact value is known. So the error is measured there and subtracted in the large window, once for tubes
that discard the same weight, and once for tubes that discard the same weight per qubit. The same is done with a still smaller window in the place
of the reference window and the reference window in the place of the large one. The value is known there, and tells how good the correction is.

The tubes take longer time steps than the exact windows, because every step costs the same however short it is. What this changes is a part of their
error, and is subtracted with it. The reference window does not show what the longer steps do to a signal that comes from outside of it. This is
measured in the large window, by a comparison with half and a quarter of the time step, and is a part of the estimated error.

How much the edge of the large window matters is measured as in small windows (tilted_edges.py): with the field from outside turned to four sides,
and a path tube for each of them. They get along with fewer configurations, because only the change of the value counts, and most of what the tubes
discard is the same for all sides.
"""
from dataclasses import dataclass, field

import numpy as np

from . import path_tube
from .linked_cluster import MORE_SITES, Comparison
from .operators import Operator
from .sparse_state import MAX_QUBITS
from .tilted_edges import SAFETY as SAFETY_FOR_EDGES, edges_of
from .time_step import COARSEST, MOST_HALVINGS, SAFETY as SAFETY_FOR_STEPS, number_of_steps
from .window_problems import WindowProblems
from .windows import number_of_sites, region_of

LARGEST_REFERENCE = 25           # sites of the reference window
SMALLER = 0.85                   # number of sites of the window that checks the reference window, in units of the latter, at most
GROWTH = 1.2                     # least ratio between the sites of a large window and of the one before
MOST_CONFIGURATIONS = 2 ** 18    # in the large window, by default,
MOST_WITHOUT_BEING_ASKED = 2 ** 16         # or if other methods could be tried as well. With more, a window can take an hour on 8 processors
FEWEST_CONFIGURATIONS = 1024     # A step takes hardly less time with fewer.
WORK_WITHOUT_BEING_ASKED = 2.5e8           # configurations times steps, after which no larger window is tried if other methods could be: about ten
CONFIGURATIONS_IN_NO_TIME = 4096           # minutes on 8 processors. A step takes as much time as if there were so many configurations more.
MOST_DISCARDED = 0.1             # weight; by a tube of so many configurations if the target is to be reached
USUAL_DECREASE = 2.5             # of the error with four times the configurations, at most
FEWER_FOR_THE_REFERENCE = 16     # The search for tubes in the reference window that discard as much begins with this many times fewer configurations.
LONGER_TIME_STEPS = 16, 8, 4, 2  # factors to try,
SHARE_OF_LONGER_STEPS = 0.5      # as long as the value in the smallest of the three windows changes by no more than this part of the target,
SHARE_OF_WHAT_IS_LEFT = 0.15     # and that in the large window, after the correction, by no more than this one,
CONFIGURATIONS_FOR_STEPS = 1024, 4096, 16384         # measured with as few configurations as possible, at most a quarter of the largest number,
TARGET_WITHOUT_A_TARGET = 0.01   # or of this
MOST_WINDOWS = 6                 # different large windows, times the strings of a term; every one takes path tubes of its own
MOST_TERMS = 200                 # of the observable
SHARES_FOR_EDGES = 16, 4, 1      # The tubes with a turned edge have this many times fewer configurations, as long as the target is not reached.
FEWEST_FOR_EDGES = 4096          # configurations of these tubes, unless there are fewer in the other ones
SITES_FOR_EDGES = 16             # in the exact windows next to them
UPDATES_FOR_A_STEP = 3e9         # amplitudes times gates of exact windows that take as long as one step of all path tubes of a large window: about
                                 # fifteen of them, most of 4096 to 16384 configurations
SAFETY = 2.5                     # factor between the largest difference of the values and the estimated error. With windows of 31 sites, whose exact
                                 # values are known for nine quenches on the square lattice, the error was up to 1.7 times the difference.


@dataclass
class Reading:
    """What a path tube says: the discarded weight, the value, and the value without the influence of the omissions to first order."""
    configurations: int
    discarded_weight: float
    value: float
    corrected_value: float

    @property
    def values(self):
        return np.array([self.value, self.corrected_value])


class WindowWithTubes:
    """A string of the observable in one window. `exact_value` can be that for shorter time steps than those of the tubes."""

    def __init__(self, problem, qubits_per_group, selection, memory_limit, exact_value=None, readings=None):
        self.problem, self.plan, self.selection, self.memory_limit = problem, problem.simulation_plan(qubits_per_group), selection, memory_limit
        self.exact_value, self.readings = exact_value, {} if readings is None else readings

    def reading(self, configurations):
        if configurations not in self.readings:
            in_parts = None if self.plan.fits(configurations, self.memory_limit) else self.plan.steps_per_part
            run = path_tube.run_once(self.problem, self.plan, configurations, self.selection, in_parts)
            weight = 0.0 if run.is_exact else max(run.discarded_weight, np.finfo(float).tiny)
            self.readings[configurations] = Reading(configurations, weight, run.value, run.corrected_value)
        return self.readings[configurations]

    def errors_at(self, weight, configurations=FEWEST_CONFIGURATIONS):
        """The errors of the two values of a tube that discards this weight, if the exact value is known. They are interpolated between tubes that
        discard more and less; nan if even the smallest tube discards less. `configurations` are those of the tube in the larger window."""
        fewer = more = max(FEWER_FOR_THE_REFERENCE, configurations // FEWER_FOR_THE_REFERENCE)
        while self.reading(fewer).discarded_weight < weight:
            if fewer == 1:
                return np.full(2, np.nan)
            fewer = max(1, fewer // 4)
        while self.reading(more).discarded_weight > weight:
            more *= 4
        heavier = min((r for r in self.readings.values() if r.discarded_weight >= weight), key=lambda r: r.discarded_weight)
        lighter = max((r for r in self.readings.values() if r.discarded_weight <= weight), key=lambda r: r.discarded_weight)
        errors, others = heavier.values - self.exact_value, lighter.values - self.exact_value
        if heavier.discarded_weight == lighter.discarded_weight:
            return errors
        if lighter.discarded_weight == 0:
            share = weight / heavier.discarded_weight
        else:
            share = np.log(weight / lighter.discarded_weight) / np.log(heavier.discarded_weight / lighter.discarded_weight)
        return share * errors + (1 - share) * others


def corrected_values(window, configurations, reference):
    """The two values of a tube without the errors that they have in the reference window, for the same discarded weight there, and for the same
    weight per qubit."""
    reading, share = window.reading(configurations), min(1, reference.plan.active_qubits / window.plan.active_qubits)
    weights = reading.discarded_weight, share * reading.discarded_weight
    return np.concatenate([reading.values - reference.errors_at(weight, configurations) for weight in weights])


@dataclass
class Windows:
    """One string in the windows that grow around it."""
    large: WindowWithTubes
    reference: WindowWithTubes
    smaller: WindowWithTubes
    history: list = field(default_factory=list)

    def value_and_error(self, configurations):
        reading, values = self.large.reading(configurations), corrected_values(self.large, configurations, self.reference)
        value = float(np.median(values))
        differences = [self.known_error(reading.discarded_weight, configurations)]
        if reading.discarded_weight:
            differences += [np.ptp(values), abs(value - self.history[-1]) if self.history else np.inf]
        self.history.append(value)
        return value, float(path_tube.enlarged(SAFETY * max(differences), reading.discarded_weight)) if np.isfinite(differences).all() else np.inf

    def known_error(self, weight, configurations):
        """The error of the correction one window smaller, where the value is known, for the tubes that discard about as much."""
        of_the_reference = self.reference.errors_at(weight, configurations)              # computes the tubes on both sides
        if weight == 0:                                              # only the time step makes a difference
            return np.abs(of_the_reference - self.smaller.errors_at(weight, configurations)).max()
        near = sorted((r for r in self.reference.readings.values() if r.discarded_weight), key=lambda r: abs(np.log(r.discarded_weight / weight)))[:2]
        values = [np.median(corrected_values(self.reference, reading.configurations, self.smaller)) for reading in near]
        errors = np.abs(np.array(values) - self.reference.exact_value)
        return np.nanmax(errors) if np.isfinite(errors[:1]).any() else np.inf         # Nothing is known if nothing happens in the reference window.


@dataclass
class LargeWindows:
    """The value from all windows together, without the constant part of the observable."""
    value: float
    truncation_error: float
    window_error: float
    window_size: int
    configurations: int
    discarded_weight: float
    sizes: list                      # numbers of sites of the exact families, and of the large windows,
    values: list                     # with their values


class LargeWindowSolver:
    """`series` are the exact windows, a WindowSeries for the end of the evolution."""

    def __init__(self, series, memory_limit, qubits_per_group, selection):
        self.series, self.problems, self.families = series, series.problems[0], series.problems[0].families
        self.memory_limit, self.qubits_per_group, self.selection = memory_limit, qubits_per_group, selection
        self.known, self.readings, self.with_longer_steps = {}, {}, {1: self.problems}
        self.coefficients = self.problems.expectation.observable.terms
        self.places = [(support, string) for support, strings in self.problems.strings.items() for string in strings]
        self.longer = self.problems_for_tubes = self.edges = None    # see choose_time_steps()

    def choose_time_steps(self, target_error):
        """Time steps for the tubes that are as long as possible, judged by the smallest of the three windows."""
        tolerance = SHARE_OF_LONGER_STEPS * (target_error or TARGET_WITHOUT_A_TARGET)

        def values(problems):
            return np.array([self.coefficients[string] * self.exact_value(problems, self.smaller(support), string)
                             for support, string in self.places])

        def is_suitable(factor):
            return self.can_take_steps(factor) and np.abs(values(self.problems_with(factor)) - values(self.problems)).sum() <= tolerance

        self.take_steps(next(filter(is_suitable, LONGER_TIME_STEPS), 1))

    def can_take_steps(self, factor):
        """Whether the error of time steps that are longer by the factor can be measured."""
        evolution = self.problems.expectation.evolution
        if evolution.splitting is None:
            return False
        return evolution.splitting.every_part_has_fewer_steps(factor) and evolution.with_time_steps(factor).splitting.coarseness <= COARSEST

    def take_steps(self, factor):
        """Time steps for the tubes that are longer by the factor, also in the windows with a turned edge."""
        self.longer, self.problems_for_tubes = factor, self.problems_with(factor)
        self.edges = None if self.series.comparison.has_long_products else edges_of(self.problems_for_tubes)

    def problems_with(self, factor):
        """The windows with time steps that are longer by the factor."""
        if factor not in self.with_longer_steps:
            evolution = self.problems.expectation.evolution.with_time_steps(factor)
            windows = WindowProblems(self.problems.expectation.with_evolution(evolution), np.array([evolution.duration]), self.families,
                                     self.memory_limit)
            self.with_longer_steps[factor] = windows if type(self.problems) is WindowProblems else type(self.problems)(windows)
        return self.with_longer_steps[factor]

    def settle_time_steps(self, size, target_error, most_configurations=MOST_CONFIGURATIONS):
        """Shorten the time steps of the tubes until they are short enough for the large windows as well, or as far as the memory allows, and return
        the error that is left. It is infinite if the values cannot be corrected, or if there is not enough memory to compare them."""
        tolerance, splitting = SHARE_OF_WHAT_IS_LEFT * (target_error or TARGET_WITHOUT_A_TARGET), self.problems.expectation.evolution.splitting
        if splitting is None or np.isinf(splitting.fewest_steps):
            return 0.0                                                    # nothing was split, or only terms that commute
        if splitting.coarseness > COARSEST * 2 ** MOST_HALVINGS:
            return np.inf
        while True:
            most = min(most_configurations, self.number_that_fits(min(self.compared_steps(self.longer)), size))
            if most < min(FEWEST_CONFIGURATIONS, most_configurations):
                return np.inf
            error = np.nan
            for configurations in CONFIGURATIONS_FOR_STEPS:
                before, error = error, self.error_of_the_steps(size, min(configurations, most))
                if error <= tolerance or np.isclose(error, before, rtol=1e-3) or (4 * configurations >= most and not np.isnan(error)):
                    break                                                 # also if more configurations make no difference
            if (error <= tolerance or self.longer == 1 or np.isnan(error) or
                    self.number_that_fits(min(self.compared_steps(self.longer // 2)), size) < min(4 * FEWEST_CONFIGURATIONS, most_configurations)):
                return np.inf if np.isnan(error) else error
            self.take_steps(self.longer // 2)

    def compared_steps(self, longer):
        """The factors of two other time steps with which those that are longer by the given factor are compared, because the values for two steps can
        agree by accident. Half of the steps and a quarter of them, if the steps are longer than the given ones. These can be too long for something
        far away that the exact windows do not know, and are compared with steps that are short enough. A drive can change so fast that all longer
        steps see the same average, so half of the given steps is among them."""
        splitting = self.problems.expectation.evolution.splitting
        if longer > 1:
            return (1, 0.5) if splitting.follows_a_drive else (longer / 2, longer / 4)
        if self.can_take_steps(2):
            return 2, 0.5
        halvings = max(1, int(np.ceil(np.log2(max(splitting.coarseness, COARSEST) / COARSEST))))
        return 0.5 ** halvings, 0.5 ** (halvings + 1)

    def error_of_the_steps(self, size, configurations):
        """The error of the corrected value due to the time steps of the tubes, from the larger one of the differences to the values for other steps.
        It falls with a power of the number of steps."""
        compared, differences = [self.problems_with(factor) for factor in (self.longer, *self.compared_steps(self.longer))], 0.0
        for support, string in self.places:
            large, reference = (self.around(support, sites) for sites in (size, self.largest_exact(support)))
            value, *others = (np.median(corrected_values(self.tubes(large, string, problems=problems), configurations,
                                                         self.tubes(reference, string, self.problems, problems))) for problems in compared)
            differences = differences + np.abs(self.coefficients[string] * (value - np.array(others)))
        steps, *others = (number_of_steps(problems.expectation.evolution) for problems in compared)
        ratios = (steps / np.array(others)) ** self.problems.expectation.evolution.splitting.order
        return SAFETY_FOR_STEPS * float(np.max(differences / np.abs(1 - ratios)))

    def number_that_fits(self, factor, size):
        """The number of configurations for which there is enough memory if the time steps in the large windows are longer by the factor."""
        return min(self.tubes(self.around(support, size), string, problems=self.problems_with(factor)).plan.number_that_fits(self.memory_limit, True)
                   for support, string in self.places)

    @staticmethod
    def exact_value(problems, region, string):
        """At the end of the evolution."""
        number, key = problems.pose(region)
        local = tuple((number[site], letter) for site, letter in string)
        known = problems.solved.get(key, {}).get(local)
        return float(problems.expectation_values([(number, [local])], problems.times)[0][-1, 0] if known is None else known[-1])

    def is_suitable(self):
        """Whether there are only a few different large windows, and small exact ones that can be compared."""
        strings = self.problems.strings
        if sum(map(len, strings.values())) > MOST_TERMS or self.series.comparison.first_compared(len(self.series.sizes) - 1) is None:
            return False
        different = {self.problems.pose(self.around(support, self.largest_exact(support)))[1] for support in strings}
        return len(different) * max(map(len, strings.values())) <= MOST_WINDOWS

    def updates_that_take_as_long(self, target_error):
        """As the path tubes in the first of the large windows, or infinitely many if there is none."""
        self.choose_time_steps(target_error)
        size = next(iter(self.sizes(MAX_QUBITS)), None)
        if size is None:
            return np.inf
        different = {id(tubes): tubes.plan for tubes in (self.tubes(self.around(support, size), string) for support, string in self.places)}
        return UPDATES_FOR_A_STEP * sum(plan.entangling_steps for plan in different.values())

    def around(self, support, most_sites):
        """The largest window with no more than so many sites that grows from the support."""
        return list(self.families.graph.growing_windows(support, most_sites))[-1]

    def largest_exact(self, support):
        grown = list(self.families.graph.growing_windows(support, LARGEST_REFERENCE))
        return max(number_of_sites(window) for window in grown if window == grown[0] or self.problems.bytes_for(window) <= self.memory_limit)

    def tubes(self, region, string, exact_from=None, problems=None):
        """The window with its tubes, for the given state or for a turned edge. Equal problems share them. The exact value is that in `exact_from`."""
        problems = problems or self.problems_for_tubes
        number, key = problems.pose(region)
        local = tuple((number[site], letter) for site, letter in string)
        place = problems, exact_from, key, local
        if place not in self.known:
            self.known[place] = WindowWithTubes(problems.problem(number, Operator({local: 1.0})), self.qubits_per_group, self.selection,
                                                self.memory_limit, None if exact_from is None else self.exact_value(exact_from, region, string),
                                                self.readings.setdefault((problems, key, local), {}))
        return self.known[place]

    def sizes(self, most_sites):
        """The largest numbers of sites that are allowed in the large windows, one after the other. They grow by as many sites as exact windows that
        are compared with each other, or else the value could change little although much is missing."""
        support, sizes = min(self.families.supports, key=self.largest_exact), []
        last = self.largest_exact(support)
        grown = [number_of_sites(window) for window in self.families.graph.growing_windows(support, most_sites)]
        for size in grown:
            if size >= max(GROWTH * last, last + MORE_SITES):
                sizes.append(size)
                last = size
        if grown[-1] > last and self.join(grown[-1]) is not None and self.families.is_whole(self.join(grown[-1])):
            sizes.append(grown[-1])                                 # nothing is missing then, however little it has grown
        return sizes

    def work(self):
        """Of all path tubes so far: the sum of their configurations times steps."""
        different = {id(tubes.readings): tubes for tubes in self.known.values()}.values()
        return sum(tubes.plan.entangling_steps * (number + CONFIGURATIONS_IN_NO_TIME) for tubes in different for number in tubes.readings)

    def windows_of(self, support, string, most_sites):
        reference = self.around(support, self.largest_exact(support))
        return Windows(self.tubes(self.around(support, most_sites), string), self.tubes(reference, string, self.problems),
                       self.tubes(self.smaller(support), string, self.problems))

    def smaller(self, support):
        """The window that checks the reference window."""
        return self.around(support, max(number_of_sites(support), int(SMALLER * self.largest_exact(support))))

    def join(self, most_sites, exact_sizes=None):
        """The family with the large windows and all exact ones, or only the smaller ones of these if there would be too many overlaps. A large
        window is compact. Exact ones that are long reach further, so without them the new family would not contain the one before."""
        large = {support: self.around(support, most_sites) for support in self.families.supports}
        for size in sorted(exact_sizes or self.series.sizes, reverse=True):
            name = self.families.join(size, large)
            if self.families.is_manageable(name):
                return name
        return None

    def compute(self, target_error, most_configurations=None, most_sites=MAX_QUBITS, only_if_promising=False):
        """Let the large windows grow until the target is reached or the path tubes are no longer good enough. Without a target, there is only the
        largest number of configurations and of its quarter. If wanted, nothing is tried that will hardly reach the target or takes very long."""
        comparison = Comparison(self.problems.expectation, self.families, self.series.sizes)
        self.choose_time_steps(target_error)
        given = best = None
        for size in self.sizes(most_sites):
            name, parts = self.join(size), self.parts(size)
            if name is None or name in comparison.sizes or any(windows.large.plan.active_qubits > MAX_QUBITS for _, windows in parts):
                break
            if self.number_that_fits(self.longer, size) < min(FEWEST_CONFIGURATIONS, most_configurations or np.inf):
                break
            weights = (windows.large.reading(FEWEST_CONFIGURATIONS).discarded_weight for _, windows in parts) if only_if_promising else ()
            if any(weight > MOST_DISCARDED for weight in weights):
                break
            from_the_steps = self.settle_time_steps(size, target_error, self.largest_number(parts, most_configurations, only_if_promising))
            if not np.isfinite(from_the_steps):
                break
            parts, enough = self.parts(size), None if target_error is None else max(target_error / 2 - from_the_steps, target_error / 4)
            limit = self.largest_number(parts, most_configurations, only_if_promising)            # shorter steps take more memory
            values, error, configurations = self.with_enough_configurations(parts, enough, limit, only_if_promising)
            if not np.isfinite(error):
                break
            if given is None:                                             # can take long, and is not needed if the path tubes are not good enough
                given, second, hidden = self.exact_values()
            comparison.sizes.append(name)
            given.append(None)
            whole = self.families.is_whole(name)

            def error_with(from_the_edge):
                """For the value from the family as it is now. It has fewer exact windows after the edge has been turned. The tubes know the value
                at the end only, so before it the changes are those of the exact windows."""
                given[-1] = np.append(given[-2][:-1], self.value_with(self.problems, name, size, values))
                left = self.series.entanglement_left
                return 0.0 if whole else float(comparison.errors(given, second, left, hidden=hidden, from_the_edge=np.array([from_the_edge]))[-1])

            window_error, from_the_edge = self.window_error(error_with, error + from_the_steps, size, configurations, target_error)
            room = 0.0 if target_error is None else target_error - window_error - from_the_steps
            if error > room >= error / USUAL_DECREASE:                    # more configurations do it, a larger window is not needed
                values, error, configurations = self.with_enough_configurations(parts, room, limit, only_if_promising, at_least=configurations)
                window_error = error_with(from_the_edge)
            error += from_the_steps
            found = LargeWindows(float(given[-1][-1]), error, window_error, name, configurations,
                                 max(windows.large.reading(configurations).discarded_weight for _, windows in parts), list(comparison.sizes),
                                 [float(values[-1]) for values in given])
            if best is None or error + window_error < best.truncation_error + best.window_error:
                best = found
            is_reached = target_error is not None and error + window_error <= target_error
            if whole or is_reached or (only_if_promising and (error > (target_error or np.inf) or self.work() > WORK_WITHOUT_BEING_ASKED)):
                break
        return best

    def window_error(self, error_with, tube_error, size, configurations, target_error):
        """The error, and the influence of the edge for which `error_with` returns it. The edges of the large windows are turned if this can bring the
        error below the target."""
        from_the_edge = self.from_the_edge()
        error, least = error_with(from_the_edge), error_with(0.0)
        shares = SHARES_FOR_EDGES if target_error is not None else SHARES_FOR_EDGES[-1:]
        for number in sorted({min(configurations, max(FEWEST_FOR_EDGES, configurations // share)) for share in shares}):
            if self.edges is None or error == least or (target_error is not None and not tube_error + least <= target_error < tube_error + error):
                break
            from_the_edge = self.influence_of_the_edge(size, number)
            error, least = error_with(from_the_edge), error_with(0.0)
        return error, from_the_edge

    def exact_values(self):
        """The values in the exact windows for the given and for the second initial state, which is followed in all of them that fit into the memory,
        and what the changes of the latter do not show. At all times, because a change can be small by accident at one of them."""
        given, second = map(list, self.series.histories)
        problems, sizes = self.series.problems[1], self.series.sizes
        for size in sizes[len(second):]:
            if problems.bytes_needed(size) > self.memory_limit:
                break
            second.append(problems.value(size))
        return given, second, problems.hidden_changes(sizes[:len(second)])

    def from_the_edge(self):
        """What the edge of the exact windows changed at the end, or before. In larger ones it changes less."""
        return float(np.max(self.series.from_the_edge, initial=0.0)) if np.ndim(self.series.from_the_edge) else np.inf

    def value_with(self, problems, name, size, values):
        """The value from a family with these values {(support, string): value} in the large windows. They are not exact, so nothing of this is kept
        for other calculations."""
        before = {}
        for (support, string), value in values.items():
            number, key = problems.pose(self.around(support, size))
            solved, local = problems.solved.setdefault(key, {}), tuple((number[site], letter) for site, letter in string)
            before.setdefault((key, local), solved.get(local))
            solved[local] = np.full(len(problems.times), value)
        value = float(problems.find_value(name)[-1])
        for (key, local), exact in before.items():
            if exact is None:
                del problems.solved[key][local]
            else:
                problems.solved[key][local] = exact
        return value

    def influence_of_the_edge(self, size, configurations):
        """The largest change of the value when the field from outside is turned to one side: of the whole family, and of the large windows alone,
        because the small ones around them can hide a part. The four values that are corrected in different ways give four changes each. From then on
        the family has only the smaller ones of the exact windows, so that its value and the influence of the edge belong together."""
        name, values = self.join(size, [exact for exact in self.series.sizes if exact <= SITES_FOR_EDGES] or self.series.sizes[:1]), []
        if name is None:
            self.join(size)
            return np.inf
        for problems in (self.problems_for_tubes, *self.edges.tilted):
            found = {}
            for support, string in self.places:
                large, reference = (self.around(support, sites) for sites in (size, self.largest_exact(support)))
                found[support, string] = corrected_values(self.tubes(large, string, problems=problems), configurations,
                                                          self.tubes(reference, string, problems, problems))
            alone = sum(self.coefficients[string].real * found[support, string] for support, string in self.places)
            family = [self.value_with(problems, name, size, {place: four[kind] for place, four in found.items()}) for kind in range(4)]
            values.append([*alone, *family])
        given, *turned = np.array(values)
        largest = np.abs(np.array(turned) - given).max()
        return SAFETY_FOR_EDGES * float(largest) if np.isfinite(largest) else np.inf

    def parts(self, size):
        """The windows of every string of the observable."""
        return [(string, self.windows_of(support, string, size)) for support, string in self.places]

    def largest_number(self, parts, most_configurations, only_if_promising):
        """Of configurations, for the user, for the memory, and for the time it may take."""
        limit = min(windows.large.plan.largest_number_of_configurations(most_configurations, self.memory_limit, True) for _, windows in parts)
        return min(limit, most_configurations or (MOST_WITHOUT_BEING_ASKED if only_if_promising else MOST_CONFIGURATIONS))

    def with_enough_configurations(self, parts, enough, limit, only_if_promising=False, at_least=0):
        """{(support, string): value}, the sum of the errors, and the number of configurations. They grow until the error is as small as `enough`. It
        can stay the same once, but not twice."""
        numbers = path_tube.ladder(limit, 3, enough is not None)
        if enough is not None:
            numbers = [number for number in numbers[:-2] if number >= FEWEST_CONFIGURATIONS] + numbers[-2:]
        errors = []
        for _, windows in parts:
            windows.history.clear()
        for configurations in numbers:
            found = {(region_of(site for site, _ in string), string): windows.value_and_error(configurations) for string, windows in parts}
            error = sum(abs(self.coefficients[string]) * error for (_, string), (_, error) in found.items())
            errors.append(error)
            if enough is None or configurations < at_least:
                continue
            grows = len(errors) > 2 and np.isfinite(errors[-3]) and min(errors[-2:]) > errors[-3]
            hopeless = only_if_promising and np.isfinite(error) and error > 2 * enough * USUAL_DECREASE ** (len(numbers) - len(errors))
            if error <= enough or grows or hopeless:
                break
        return {place: value for place, (value, _) in found.items()}, float(error), configurations
