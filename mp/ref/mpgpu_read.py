"""Reader of the CUDA engine's dumps (written by mp/gpu/mp_main.cu): read_dump(path) returns keys, amps and the node bases
W[c][(n_up, n_dn)] (|q| x |q| complex, columns on the block's ascending local indices), the layout of mp2_engine.MPEngine.W.
File format (little endian): "MPS1"; int64 n; n uint64 keys; n complex128 amplitudes (normalized state); int32 number of nodes; per node:
int32 number of blocks; per block int32 n_up, n_dn, size m and the m x m complex128 matrix, column-major."""
import numpy as np

def read_dump(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"MPS1", "not an mpgpu dump"
        n = int(np.frombuffer(f.read(8), np.int64)[0]); keys = np.frombuffer(f.read(8 * n), np.uint64).astype(np.int64)
        amps = np.frombuffer(f.read(16 * n), np.complex128).copy(); nn = int(np.frombuffer(f.read(4), np.int32)[0]); W = []
        for _ in range(nn):
            nq = int(np.frombuffer(f.read(4), np.int32)[0]); d = {}
            for _ in range(nq):
                qu, qd, m = (int(x) for x in np.frombuffer(f.read(12), np.int32))
                d[(qu, qd)] = np.frombuffer(f.read(16 * m * m), np.complex128).reshape(m, m).T.copy()   # stored column-major
            W.append(d)
    return keys, amps, W
