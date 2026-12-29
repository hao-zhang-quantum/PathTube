# /// script
# dependencies = ["pathtube"]
# ///
"""Near a phase transition a system reacts so slowly that no ramp is slow enough to follow. Distant parts choose their order independently, and defects remain
where the choices do not fit together. Kibble proposed this for the early universe and Zurek for helium. In a chain of spins the defects are kinks between
domains, and their number falls with the square root of the duration. This program performs the ramp and counts them."""
import numpy as np
import pathtube as pt

SPINS = 40
MIDDLE = SPINS // 2

qubits = pt.Qubits(pt.Chain(SPINS))
x, z = qubits.pauli_x, qubits.pauli_z
field = -sum(x)
coupling = -sum(z[i] * z[j] for i, j in qubits.lattice.bonds)


def kinks(duration):
    """The density of kinks at the end of the ramp."""
    ramp = pt.time_evolution(
        lambda t: (1 - t / duration) * field + t / duration * coupling, duration, time_step=0.05)
    along_x = qubits.product_state([[1, 1]] * SPINS)
    observable = (1 - z[MIDDLE] * z[MIDDLE + 1]) / 2
    return pt.expectation(observable, along_x, ramp).compute(target_error=0.005)


def exact(duration, momenta=400, step=0.01):
    """The average over all momenta, each of which is a Landau-Zener problem with two states."""
    k = (np.arange(momenta) + 0.5) * np.pi / momenta
    lower, upper = np.ones(momenta, complex), np.zeros(momenta, complex)
    times = np.arange(step / 2, duration, step)
    for share in times / duration:
        difference = (1 - share) - share * np.cos(k)
        mixing = share * np.sin(k)
        energy = np.hypot(difference, mixing)
        cosine, sine = np.cos(2 * energy * step), -1j * np.sin(2 * energy * step) / energy
        lower, upper = (cosine * lower + sine * (mixing * upper - difference * lower),
                        cosine * upper + sine * (mixing * lower + difference * upper))
    excited = np.cos(k / 2) * lower + np.sin(k / 2) * upper          # the upper state for t = T
    return np.mean(abs(excited) ** 2)


if __name__ == "__main__":
    print("duration   kinks per bond   estimated error   exact     1/(π √T)")
    for duration in (1.0, 4.0, 16.0):
        result = kinks(duration)
        print(f"{duration:4.1f}       {result.value:.5f}          {result.estimated_error:.4f}"
              f"            {exact(duration):.5f}   {1 / (np.pi * np.sqrt(duration)):.5f}")
