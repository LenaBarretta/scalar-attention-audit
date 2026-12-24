"""Standard-library verification of Mini layer 2, head 1, Alice window 81."""
from ast import literal_eval
from fractions import Fraction
from math import lcm, prod
from pathlib import Path
from struct import iter_unpack
from zipfile import ZipFile

from dense_verify import _integers, verify


def verify_tv(P):
    """Conservative layered mean-TV bound as a Fraction for a table of floats."""
    n = len(P)
    if not n or not len(P[0]):
        raise ValueError("Empty routing table.")
    m = len(P[0])
    # Every harmonic increment is exact on this grid. Rounding each normalized
    # probability down costs at most m/scale, since order statistics are monotone.
    scale = lcm(*range(1, (m+1)//2 + 1)) << 50
    rows = []
    for row in P:
        (w,), _ = _integers([row])
        total = sum(w)
        if len(w) != m or min(w) < 0 or not total:
            raise ValueError("Invalid probability row.")
        rows.append([x*scale//total for x in w])
    loss = 0
    for layer in zip(*(sorted(col, reverse=True) for col in zip(*rows))):
        excess = best = 0
        for k, x in enumerate(sorted(layer, reverse=True)):
            excess += x - scale//(1 + k//2)
            best = max(best, excess)
        loss += best
    return Fraction(loss, n*scale)


def _read(z, name, shape):
    """Read just the archived C-order little-endian float64 NPY format."""
    with z.open(name+'.npy') as f:
        if f.read(8) != b'\x93NUMPY\x01\x00':
            raise ValueError("Expected NPY v1.")
        size = int.from_bytes(f.read(2), 'little')
        if size > 1024 or literal_eval(f.read(size).decode('ascii').strip()) != {
                'descr': '<f8', 'fortran_order': False, 'shape': shape}:
            raise ValueError("Unexpected NPY header.")
        length = 8*prod(shape)
        raw = f.read(length + 1)
        if len(raw) != length:
            raise ValueError("Unexpected NPY payload size.")
        rows = [list(row) for row in iter_unpack(f'<{shape[-1]}d', raw)]
        if len(shape) == 2:
            return rows
        h = shape[1]
        return [rows[i:i+h] for i in range(0, len(rows), h)]


def check(path):
    with ZipFile(path) as z:
        P = _read(z, 'P', (4,64,64))
        V = _read(z, 'V', (4,64,256))
        D, U, J = (_read(z, name, (64,256)) for name in ('D','U','J'))
    tv = verify_tv(P[0])
    single = verify(P[0], V[0], D, U)
    joint = verify(P[0], V[0], D, J, zip(P[1:], V[1:]))
    floors = (int(tv * 1_000_000), single, joint)
    if floors != (751157, 290339, 218886):
        raise AssertionError(f"Unexpected certificate values {floors}")
    print("Certified millionths (layered TV, single, joint)", floors)


if __name__ == '__main__':
    check(Path(__file__).resolve().parent/'results'/'native.npz')
