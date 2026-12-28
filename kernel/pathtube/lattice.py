"""Lattices: where the qubits are, and which of them are neighbours."""


class SquareLattice:
    """A square lattice with open edges. Site (row, column) has the number row * columns + column."""

    def __init__(self, rows, columns):
        self.rows, self.columns = int(rows), int(columns)
        if self.rows < 1 or self.columns < 1:
            raise ValueError("a lattice needs at least one row and one column")

    def __len__(self):
        return self.rows * self.columns

    def site(self, row, column):
        if not (0 <= row < self.rows and 0 <= column < self.columns):
            raise IndexError(f"site ({row}, {column}) is outside the lattice of {self.rows} rows and {self.columns} columns")
        return row * self.columns + column

    def position(self, site):
        return divmod(site, self.columns)

    @property
    def bonds(self):
        """All pairs of neighbouring sites."""
        horizontal = [(site, site + 1) for site in range(len(self)) if (site + 1) % self.columns]
        return horizontal + [(site, site + self.columns) for site in range(len(self) - self.columns)]


class Chain(SquareLattice):
    """An open chain."""

    def __init__(self, number_of_sites):
        super().__init__(1, number_of_sites)
