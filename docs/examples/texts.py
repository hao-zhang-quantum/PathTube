"""The words of the example library: one entry per page, in the order of the overview.

card: what the overview says.  lead: what the page starts with.  equation: the Hamiltonian or the circuit.  look: what to see in the picture.
method: how the values were calculated.  try_: changes of the script that are worth a try."""

GROUPS = [("Magnets after a sudden change", ["ising_quench", "triangular_lattice", "kagome_quench", "kitaev_honeycomb", "two_magnons"]),
          ("Quantum simulators and circuits", ["long_range_ions", "time_crystal", "kicked_ising_127", "quantum_echo", "maxcut_qaoa"]),
          ("A look inside", ["sensitivity_map", "weak_plaquettes", "worldlines", "growing_windows"])]

PAGES = {
    "ising_quench": dict(
        name="Ising quench",
        card="36 spins point up when a magnetic field is switched on across them.",
        lead="A good first example. The spins of a 6 × 6 lattice point up, and neighbours want to stay parallel. At time 0 a field perpendicular "
             "to them is switched on. The script asks for the magnetization of one spin at a later time, together with an estimate of its error.",
        equation="H = − Σ<sub>⟨ij⟩</sub> Z<sub>i</sub>Z<sub>j</sub> − h Σ<sub>i</sub> X<sub>i</sub>",
        look=["At h = 0.5 the neighbours hold each spin in place, and the magnetization barely moves.",
              "At h = 3 the field wins. All spins turn over together and point down before t = 0.6.",
              "Spins at the edge have fewer neighbours, so they turn earlier than those in the middle. Select a corner to compare."],
        method="PathTube cuts windows out of the lattice, solves each of them exactly, and adds up what every window contributes beyond the smaller "
               "ones inside it. Up to t = 0.8, windows of up to 20 sites keep the estimated error below 0.05. By symmetry, six of the 36 spins "
               "determine the whole map.",
        try_=["Set <code>duration=1.2</code> and watch the estimated error grow.",
              "Replace <code>SquareLattice(6, 6)</code> by <code>SquareLattice(20, 20)</code> and ask for the spin (10, 10). The lattice has "
              "eleven times as many spins, and the calculation takes only a few times longer."]),
    "triangular_lattice": dict(
        name="Triangular lattice",
        card="An antiferromagnet loses its order faster when a third bond frustrates it.",
        lead="Neighbouring spins start in opposite directions, the order that a square lattice favours. A bond along one diagonal turns the square "
             "lattice into the triangular one, where three mutual neighbours cannot all be opposite. The diagonal coupling J′ goes "
             "continuously from one lattice to the other.",
        equation="H = J Σ<sub>⟨ij⟩</sub> S<sub>i</sub>·S<sub>j</sub> + J′ Σ<sub>diagonals</sub> S<sub>i</sub>·S<sub>j</sub>, &nbsp; J = 1",
        look=["In the middle of the lattice the order decays faster with the diagonal bond than without it. The dashed curve is the square lattice.",
              "At early times all lattices behave alike, because the diagonal bonds connect parallel spins and at first have nothing to flip.",
              "With J′ = 1.5 the entanglement spreads fastest, and the estimated error grows first."],
        method="A lattice is a list of bonds, so the script only adds the diagonals to those of the square lattice. The windows grow along the "
               "strongest bonds, so their shape changes with J′ by itself.",
        try_=["Give the diagonal bonds random strengths. Nothing else in the script has to change.",
              "Couple only every second diagonal, and compare the spins with and without the extra bond."]),
    "kagome_quench": dict(
        name="Kagome lattice",
        card="The three spins of every triangle start at 120 degrees to each other, and this order fades.",
        lead="Three antiferromagnetic neighbours cannot all point in opposite directions. The best that classical spins can do is an angle of 120 "
             "degrees between any two of them. In the triangular lattice the triangles share their edges, and in the kagome lattice they only share "
             "their corners. All spins start in this order, and quantum fluctuations wash it out.",
        equation="H = Σ<sub>⟨ij⟩</sub> S<sub>i</sub>·S<sub>j</sub>",
        look=["The arrows keep their directions and become shorter.",
              "On the triangular lattice every spin has six neighbours instead of four, and the order fades faster."],
        method="Both lattices come with PathTube, and any other one can be given as a list of bonds. The windows grow along the bonds, starting "
               "from sites, bonds and triangles.",
        try_=["Give <code>order</code> the pattern <code>lambda row, column, corner: 0</code>. All spins are then parallel, which is an eigenstate, and nothing happens.",
              "Replace the lattice by <code>pt.HoneycombLattice(5, 5)</code>, start from <code>neel_state()</code>, and compare."]),
    "kitaev_honeycomb": dict(
        name="Kitaev honeycomb",
        card="Energy moves between three kinds of bonds that each couple a different spin component.",
        lead="On the honeycomb lattice of the Kitaev model, the direction of a bond decides which spin component it couples: X, Y or Z. All spins "
             "point up at the start, so the energy sits in the z bonds. The bonds compete, and the energy spreads to the other two kinds.",
        equation="H = − K<sub>x</sub> Σ<sub>x bonds</sub> X<sub>i</sub>X<sub>j</sub> − K<sub>y</sub> Σ<sub>y bonds</sub> Y<sub>i</sub>Y<sub>j</sub> "
                 "− K<sub>z</sub> Σ<sub>z bonds</sub> Z<sub>i</sub>Z<sub>j</sub>",
        look=["With equal couplings, the three kinds of bonds come close to equal shares of the energy.",
              "The energy is conserved, so the shares add up to one at all times. This confirms the time steps. The windows need their own "
              "check, because each of them conserves its energy by itself, and that is what the estimated errors are for.",
              "With a strong z coupling the energy stays mostly where it was."],
        method="<code>HoneycombLattice</code> has its bonds sorted by direction, so each direction gets its own spin component. The 63 bonds are 63 "
               "separate calculations.",
        try_=["Add a magnetic field, for example <code>- 0.3 * sum(qubits.pauli_x)</code>.",
              "Start from <code>neel_state()</code> and see how the energy flows then."]),
    "long_range_ions": dict(
        name="Trapped ions",
        card="Correlations spread along a chain whose spins interact over any distance.",
        lead="In a chain of trapped ions, every spin interacts with every other one, and the strength falls off with a power of the distance. The "
             "picture shows how strongly the ion in the middle becomes correlated with the others as time goes on.",
        equation="H = − Σ<sub>i&lt;j</sub> Z<sub>i</sub>Z<sub>j</sub> / |i − j|<sup>n</sup> − Σ<sub>i</sub> X<sub>i</sub>",
        look=["For n = 6 only neighbours matter, and the correlations spread in a cone with a sharp edge.",
              "For n = 1 there is no cone. Even the ions at the ends of the chain are correlated almost from the start.",
              "The value n = 3 is in between: a cone, with a faint glow that runs ahead of it."],
        method="With couplings between all pairs, no window could hold everything that matters. The complete state of the 17 ions has only 131,072 "
               "amplitudes, so PathTube uses it directly.",
        try_=["Set <code>ions=24</code>. For n = 1 PathTube then keeps all 16.8 million amplitudes. For n = 6 it finds that a path tube of about a "
              "thousand configurations is enough.",
              "Flip the sign of the interaction, which frustrates the chain at small n."]),
    "two_magnons": dict(
        name="Two magnons",
        card="Two flipped spins spread as waves, or stay together as a bound pair.",
        lead="A ferromagnet of 64 spins has two neighbouring spins flipped. Each flip can move to a neighbouring site, and two flips next to each "
             "other attract. The attraction Δ decides whether they fly apart or travel as a pair.",
        equation="H = − ¼ Σ<sub>⟨ij⟩</sub> ( X<sub>i</sub>X<sub>j</sub> + Y<sub>i</sub>Y<sub>j</sub> + Δ Z<sub>i</sub>Z<sub>j</sub> )",
        look=["Without attraction, the two flips run to the edges and come back as a ripple.",
              "At Δ = 5 separating the pair costs more energy than the motion can pay. The pair moves slowly, and the flips stay near the start.",
              "The number of flips is conserved, and the sum under the curve confirms it."],
        method="The evolution never changes how many spins are flipped. PathTube finds this out by itself and keeps only the 2,016 "
               "configurations with two flips, out of 18 quintillion. That is why one calculation takes less than a second.",
        try_=["Flip a third spin. There are then 41,664 configurations, still a small calculation.",
              "Place the two flips in opposite corners and watch the waves meet."]),
    "time_crystal": dict(
        name="Time crystal",
        card="A kicked magnet repeats itself every second period, although the kicks are imperfect.",
        lead="Once per period all spins are kicked. A perfect kick would flip them, so that the magnetization returns every second period. The "
             "kicks here turn the spins slightly too little. For single spins these errors add up, and interactions between the spins correct them.",
        equation="one period = kick by the angle π (1 − ε), then exp( i J Σ<sub>⟨ij⟩</sub> Z<sub>i</sub>Z<sub>j</sub> )",
        look=["Without interactions (dashed) the errors add up. With kicks that are off by 5 percent, nothing is left of the magnetization after "
              "ten periods.",
              "In the middle of the lattice, with J = 0.3, the magnetization returns to nearly the same value every second period, whether the "
              "kick is off by 5 or by 15 percent.",
              "With J = 0.1 the interaction is too weak to correct an error of 15 percent."],
        method="A period consists of two evolutions joined with <code>then</code>. The state stays close to one simple pattern, so the path tube "
               "needs few configurations.",
        try_=["Set <code>kick_error = 0.3</code>. The rhythm is then gone after a few periods.",
              "Start from a Néel state instead of parallel spins."]),
    "kicked_ising_127": dict(
        name="Kicked Ising model",
        card="A circuit on 127 qubits, connected as on an IBM processor and read from OpenQASM.",
        lead="These 127 qubits are connected as on IBM's Eagle processor, which ran this circuit in an experiment in 2023. Every step turns all "
             "qubits by the same angle about the x axis, and then all neighbours interact. The script writes the circuit as OpenQASM and reads it "
             "back, as it would read one that comes from another program.",
        equation="one step = Π<sub>⟨ij⟩</sub> R<sub>ZZ</sub>(−π/2) · Π<sub>i</sub> R<sub>X</sub>(θ)",
        look=["For small angles the qubits stay close to where they started.",
              "At 90 degrees all gates are Clifford gates, and the magnetization is exactly 0 after every step.",
              "In between, qubits with three neighbours behave differently from those with two."],
        method="During five steps, only qubits that are at most four bonds away can influence the measured one. PathTube leaves out all others and "
               "calculates the rest without approximation.",
        try_=["Take more steps. The number of qubits that matter grows quickly, and PathTube then reports an estimated error.",
              "Read a circuit of your own with <code>pt.Circuit.from_openqasm(text)</code>."]),
    "quantum_echo": dict(
        name="Quantum echo",
        card="One flipped qubit disturbs an echo. The map shows how far the disturbance reaches.",
        lead="A random circuit runs forward, one qubit is flipped, and the circuit runs backward. If the flip did not matter for the measured "
             "qubit in the center, the echo is perfect. The out-of-time-order correlator (OTOC) tells how much it mattered.",
        equation="OTOC = ⟨ B(t) M B(t) M ⟩, &nbsp; B(t) = U<sup>†</sup> X<sub>b</sub> U, &nbsp; M = Z<sub>center</sub>",
        look=["After one layer, a flip is noticed only on the center itself and on the qubit that shares a gate with it.",
              "Layer by layer the disturbance spreads outwards. Outside its front the OTOC is exactly 1.",
              "After six layers a flip of any of the 25 qubits is noticed, though the corners still matter less than the middle."],
        method="Gates that cannot connect the flipped qubit with the measured one cancel between the forward and the backward circuit. PathTube "
               "removes them first, and what is left fits into a complete state vector.",
        try_=["Change <code>seed</code> to get another random circuit.",
              "Replace the angle <code>0.25 * np.pi</code> of the two-qubit gates by a smaller one. The front keeps its speed and becomes fainter."]),
    "maxcut_qaoa": dict(
        name="MaxCut with QAOA",
        card="A quantum optimization circuit divides a network of 48 nodes into two groups.",
        lead="Divide the nodes of a network into two groups so that as many edges as possible run between them. The quantum approximate "
             "optimization algorithm (QAOA) prepares a state in which good divisions are likely. How good it is follows from one expectation "
             "value per edge.",
        equation="cut(i, j) = ½ ( 1 − ⟨Z<sub>i</sub>Z<sub>j</sub>⟩ )",
        look=["Click on an edge. With one layer, its value depends on 6 of the 48 qubits at most, and with two layers on 14.",
              "With one layer all edges are cut with the same probability, because the neighbourhoods all look alike: the network has no triangles.",
              "The second layer sees farther, notices the short loops of the network, and cuts more edges."],
        method="No lattice is needed, only a list of edges. For each of them, PathTube removes every gate that cannot matter and "
               "calculates the rest without approximation.",
        try_=["Change <code>seed</code> for another network.",
              "Vary the angles in <code>ANGLES</code>. An optimizer on top of <code>cut</code> would find the best ones."]),
    "sensitivity_map": dict(
        name="Sensitivity map",
        card="The influence of every bond and every field on the spin in the middle.",
        lead="A measured value depends on every term of the Hamiltonian, on some strongly and on most hardly at all. PathTube returns the "
             "derivative with respect to any term. Here it is shown for every field and bond around the spin in the middle of a 7 × 7 lattice.",
        equation="H = − Σ<sub>⟨ij⟩</sub> Z<sub>i</sub>Z<sub>j</sub> − 2 Σ<sub>i</sub> X<sub>i</sub>, &nbsp; shown: ∂⟨Z<sub>middle</sub>⟩ / "
                 "∂(strength of one term)",
        look=["A stronger field on the middle spin turns it faster (blue), and stronger bonds to its neighbours hold it back (orange).",
              "The influence spreads with time. At t = 0.1 only the middle counts, and at t = 0.5 so do the second neighbours.",
              "The same map tells which parameters of an experiment need a careful calibration."],
        method="The derivatives come from the same windows as the value. A backward pass through each window delivers them for all "
               "terms at once, so that 133 derivatives need no additional runs.",
        try_=["Ask for the derivative with respect to a term that is not in the Hamiltonian, such as <code>z[3, 3]</code>. It tells what a small "
              "longitudinal field would do.",
              "Use the derivatives to fit the parameters of a Hamiltonian to measured data."]),
    "weak_plaquettes": dict(
        name="Weak plaquettes",
        card="Nine blocks oscillate almost on their own, and the path tube follows them to late times.",
        lead="The 36 spins are arranged in blocks of four, with strong bonds inside a block and weak ones between the blocks. The spins oscillate "
             "for a long time, and few configurations of a path tube are enough to follow them.",
        equation="H = Σ<sub>inside</sub> S<sub>i</sub>·S<sub>j</sub> + w Σ<sub>between</sub> S<sub>i</sub>·S<sub>j</sub>",
        look=["With w = 0.1 both methods give the same curve. For a spin in the middle, the windows report an estimated error above 0.1 "
              "from t = 3.1 on, although their value is still right. The path tube reaches t = 8 with an estimated error that stays below 0.1.",
              "The curve below shows how few configurations carry the measured value.",
              "On the uniform lattice (w = 1) the blocks mix, and the windows are the better choice."],
        method="Each block has its own basis of 16 states, which moves with the state of the block. The path tube keeps the configurations that "
               "matter for the measured spin, and the change of the value with their number gives the estimated error.",
        try_=["Leave out <code>method=</code>. <code>compute</code> then tries both methods and returns the one that reaches the target.",
              "Shift the blocks by one site, so that they no longer match the groups of the path tube, and compare the number of configurations."]),
    "worldlines": dict(
        name="Worldlines",
        card="Quantum states travel through a circuit. A few of them are followed, and random signs replace the others.",
        lead="An echo on 36 qubits. Every two-qubit gate swaps its qubits and adds a phase, so each quantum state moves through the lattice along "
             "a path of its own, its worldline. The averaging engine keeps the few worldlines that matter most for the measured qubit. All others "
             "act on them only through random signs.",
        equation="OTOC = ⟨ B(t) M B(t) M ⟩, &nbsp; two-qubit gate = SWAP · e<sup>i a ZZ</sup> · single-qubit gates",
        look=["Follow a colored tile. It is one quantum state on its way through the lattice.",
              "On the way back every state returns to where it started, and the signs return in the opposite order. This keeps the echo intact.",
              "Move the second slider. With 10 of the 36 worldlines the value agrees with a calculation that keeps all of them."],
        method="The complete state of 36 qubits would take a terabyte of memory. PathTube first leaves out the gates that cancel in the echo, so the "
               "path that the script prints turns back earlier than the one in the picture. It starts with the worldlines that connect the flipped "
               "qubit with the measured one, tries the others one by one, in pairs and many at once, and adds those that change the value most. "
               "Each value is an average over 16 draws of the signs and takes a few seconds on a laptop. The dashed line needs no signs: it "
               "keeps all 36 worldlines, and between the two halves of the circuit 270 million configurations that are selected at random.",
        try_=["Replace <code>swap_angle=np.pi / 2</code> by <code>np.pi / 4</code>. The gates then swap only halfway, so the worldlines stay in "
              "place, and more of them are needed.",
              "Call <code>problem.compute(target_error=0.02)</code>. PathTube then decides on its own how many worldlines to keep."]),
    "growing_windows": dict(
        name="Growing windows",
        card="Small pieces of a chain, added and subtracted, give the value on the whole chain.",
        lead="Information spreads at a finite speed, so for a while a spin only knows its neighbourhood, and a small piece of the "
             "lattice is enough to calculate it. PathTube uses many overlapping windows instead of a single one, which makes the result far more "
             "accurate.",
        equation="⟨Z⟩ = Σ<sub>windows of L sites</sub> ⟨Z⟩ − Σ<sub>windows of L − 1 sites</sub> ⟨Z⟩",
        look=["A single window around the spin goes wrong as soon as the reflection from its ends comes back.",
              "In the combination, the errors of the individual windows largely cancel. With 10 sites at t = 2 it is over 100 times more accurate.",
              "Windows that are much too small make the combination worse than a single window. PathTube recognizes this from the change of the "
              "value "
              "with the window size, and reports a large error."],
        method="On other lattices the windows grow along the bonds, and overlaps of overlaps are taken into account as well. Windows with the same "
               "content are calculated once, so a uniform lattice of any size needs only a small number of them.",
        try_=["Give every bond of the chain a random strength. All windows are then different, and the combination still works.",
              "Measure a product such as <code>pauli_z[middle] * pauli_z[middle + 1]</code>."]),
}
