"""Lattices: where the qubits are, and which of them are neighbours."""
from math import dist, sqrt


class Lattice:
    """Any graph of qubits: the pairs of neighbours, as (first site, second site). The sites are numbered from 0.

    bonds                all pairs of neighbours
    bonds_by_direction   the same pairs, in one list for each direction in which they point
    coordinates          (x, y) of every site, for pictures and for the center, if they are known
    center               a site in the middle, far from the edges
    """

    def __init__(self, bonds, number_of_sites=None, coordinates=None):
        self.set_up([[(int(first), int(second)) for first, second in bonds]], number_of_sites, coordinates)

    def set_up(self, bonds_by_direction, number_of_sites=None, coordinates=None):
        self.coordinates = coordinates = None if coordinates is None else [tuple(float(value) for value in point) for point in coordinates]
        self.bonds_by_direction = bonds_by_direction
        self.bonds = [bond for bonds in bonds_by_direction for bond in bonds]
        ends = [site for bond in self.bonds for site in bond]
        self.number_of_sites = int(number_of_sites) if number_of_sites else len(coordinates) if coordinates else max(ends, default=-1) + 1
        if self.number_of_sites < 1:
            raise ValueError("a lattice needs at least one site")
        if any(first == second for first, second in self.bonds) or len({frozenset(bond) for bond in self.bonds}) < len(self.bonds):
            raise ValueError("a bond joins two different sites, and is given once")
        if ends and not 0 <= min(ends) <= max(ends) < self.number_of_sites or coordinates and len(coordinates) != self.number_of_sites:
            raise ValueError(f"the sites are numbered from 0 to {self.number_of_sites - 1}, and each has one pair of coordinates")

    def __len__(self):
        return self.number_of_sites

    def site(self, *name):
        """The number of a site from its name. Here the names are the numbers."""
        if len(name) != 1:
            raise TypeError("the sites of this lattice have numbers only")
        number, = name
        if not 0 <= number < self.number_of_sites:
            raise IndexError(f"there is no site {number} on this lattice")
        return number

    def position(self, number):
        """The name of a site."""
        return self.site(number)

    @property
    def center(self):
        if not self.coordinates:
            raise ValueError("the center needs to know where the sites are: Lattice(bonds, coordinates=[(x, y), ...])")
        middle = [sum(values) / len(self) for values in zip(*self.coordinates)]
        distances = [dist(point, middle) for point in self.coordinates]
        return max(site for site in range(len(self)) if distances[site] < min(distances) + 1e-9)

    def two_colors(self):
        """0 or 1 for every site, different for neighbours, and 0 for the first site of every connected part."""
        neighbours, colors = {}, {}
        for first, second in self.bonds:
            neighbours.setdefault(first, []).append(second)
            neighbours.setdefault(second, []).append(first)
        for start in range(len(self)):
            if start not in colors:
                colors[start], found = 0, [start]
                for site in found:
                    for other in neighbours.get(site, ()):
                        if other not in colors:
                            colors[other] = 1 - colors[site]
                            found.append(other)
                        elif colors[other] == colors[site]:
                            raise ValueError("this lattice has loops of odd length, so not all neighbours can be opposite")
        return [colors[site] for site in range(len(self))]


class NamedSites(Lattice):
    """A lattice whose sites have names, such as (row, column). `coordinates` is {name: (x, y)}; the sites are numbered in this order."""

    def __init__(self, bonds_by_direction, coordinates):
        self.names = list(coordinates)
        self.numbers = {name: number for number, name in enumerate(self.names)}
        self.set_up([[tuple(sorted((self.numbers[first], self.numbers[second]))) for first, second in bonds if first in self.numbers and second in
                      self.numbers] for bonds in bonds_by_direction], coordinates=list(coordinates.values()))

    def site(self, *name):
        """The number of the site with this name."""
        if name not in self.numbers:
            raise IndexError(f"there is no site {name} on this lattice")
        return self.numbers[name]

    def position(self, site):
        """The name of a site."""
        return self.names[site]


def rows_and_columns(rows, columns):
    if int(rows) < 1 or int(columns) < 1:
        raise ValueError("a lattice needs at least one row and one column")
    return int(rows), int(columns)


class SquareLattice(NamedSites):
    """A square lattice with open edges. Site (row, column) has the number row * columns + column."""

    def __init__(self, rows, columns):
        self.rows, self.columns = rows_and_columns(rows, columns)
        sites = {(row, column): (float(column), float(row)) for row in range(self.rows) for column in range(self.columns)}
        super().__init__([[((r, c), (r, c + 1)) for r, c in sites], [((r, c), (r + 1, c)) for r, c in sites]], sites)


class Chain(SquareLattice):
    """An open chain. The sites have numbers; as a lattice with one row it also knows them as (0, number)."""

    def __init__(self, number_of_sites):
        super().__init__(1, number_of_sites)

    def site(self, *name):
        return Lattice.site(self, *name) if len(name) == 1 else super().site(*name)

    def position(self, number):
        return self.site(number)


class TriangularLattice(NamedSites):
    """A triangular lattice with open edges. The sites are (row, column), and every second row is shifted by half a site."""

    def __init__(self, rows, columns):
        self.rows, self.columns = rows_and_columns(rows, columns)
        sites = {(row, column): (column + row % 2 / 2, row * sqrt(3) / 2) for row in range(self.rows) for column in range(self.columns)}
        super().__init__([[((r, c), (r, c + 1)) for r, c in sites], [((r, c), (r + 1, c + r % 2)) for r, c in sites],
                          [((r, c), (r + 1, c + r % 2 - 1)) for r, c in sites]], sites)


class HoneycombLattice(NamedSites):
    """A honeycomb lattice of rows x columns hexagons, with open edges. The sites are (line, place): a zigzag line runs above and below every row
    of hexagons, and the places on it are counted from the left. The third direction in `bonds_by_direction` holds the vertical bonds."""

    def __init__(self, rows, columns):
        self.rows, self.columns = rows_and_columns(rows, columns)
        sites = {(line, place): (place * sqrt(3) / 2, 1.5 * line + (0.25 if (line + place) % 2 == 0 else -0.25))
                 for line, place in zigzag_lines(self.rows, self.columns, 2)}
        along = [((line, place), (line, place + 1)) for line, place in sites]
        super().__init__([[bond for bond in along if sum(bond[0]) % 2 == 0], [bond for bond in along if sum(bond[0]) % 2],
                          [((line, place), (line + 1, place)) for line, place in sites if (line + place) % 2 == 0]], sites)


class HeavyHexLattice(NamedSites):
    """Rows x columns hexagons with a qubit on every corner and on every edge, with open edges, as on the processors of IBM. The sites are
    (line, place): the lines along the hexagons have even numbers, and the qubits that join them, on the lines between, have odd ones."""

    def __init__(self, rows, columns):
        self.rows, self.columns = rows_and_columns(rows, columns)
        lines, sites = {}, {}
        for line, place in zigzag_lines(self.rows, self.columns, 4):
            lines.setdefault(line, []).append(place)
        height = {0: 0.5, 1: 0.0, 2: -0.5, 3: 0.0}                         # of the places on a line; at 0 the way leads down, at 2 up
        for line, places in lines.items():
            sites.update({(2 * line, place): (place * sqrt(3) / 2, 3 * line + height[(place - 2 * line) % 4]) for place in places})
            sites.update({(2 * line + 1, place): (place * sqrt(3) / 2, 3 * line + 1.5) for place in places
                          if (place - 2 * line) % 4 == 0 and line < self.rows})
        along = [((line, place), (line, place + 1)) for line, place in sites if line % 2 == 0]
        super().__init__([[bond for bond in along if (bond[0][1] - bond[0][0]) // 2 % 2 == half] for half in (0, 1)] +
                         [[((line, place), (line + 1, place)) for line, place in sites]], sites)


class KagomeLattice(NamedSites):
    """A kagome lattice of rows x columns triangles that point in the same direction, with open edges. The sites are (row, column, corner)."""

    def __init__(self, rows, columns):
        self.rows, self.columns = rows_and_columns(rows, columns)
        corners = (0.0, 0.0), (0.5, sqrt(3) / 2), (1.0, 0.0)
        sites = {(row, column, corner): (2 * column + row + x, row * sqrt(3) + y)
                 for row in range(self.rows) for column in range(self.columns) for corner, (x, y) in enumerate(corners)}
        cells = [(row, column) for row in range(self.rows + 1) for column in range(self.columns + 1)]
        super().__init__([
            [pair for r, c in cells for pair in (((r, c, 0), (r, c, 2)), ((r, c - 1, 2), (r, c, 0)))],
            [pair for r, c in cells for pair in (((r, c, 0), (r, c, 1)), ((r - 1, c, 1), (r, c, 0)))],
            [pair for r, c in cells for pair in (((r, c, 1), (r, c, 2)), ((r - 1, c, 1), (r, c - 1, 2)))]], sites)


def zigzag_lines(rows, columns, width):
    """(line, place) of the sites on the lines around rows x columns hexagons that are `width` places wide. Every second row is shifted by half a
    hexagon."""
    shifts = [row % 2 * (width // 2) for row in range(rows)]
    for line in range(rows + 1):
        near = shifts[max(0, line - 1):line + 1]
        yield from ((line, place) for place in range(min(near), max(near) + columns * width + 1))
