# linear-solver-lu

Solving linear systems with LU decomposition and partial pivoting, in plain Python: factor, forward and back substitute, plus determinant and inverse built on the same factorisation.

## Layout

```
linsolve/lu.py        solve, lu_decompose, determinant, inverse
tests/test_lu.py     10 tests
demo.py               the run below
```

## Run it

```
pip install -r requirements.txt
python demo.py
python -m pytest -q
```

## Real output

`python demo.py`:

```
system:
  [4.0, -2.0, 1.0] x = 11.0
  [-2.0, 4.0, -2.0] x = -16.0
  [1.0, -2.0, 4.0] x = 17.0
solution: [1.0, -2.0, 3.0]
residual: ['0.00e+00', '0.00e+00', '0.00e+00']

permutation [0, 1, 2], sign 1
U diagonal: [4.0, 3.0, 3.0]
determinant: 36.0000

a system that needs a row swap:
  [[0.0, 2.0], [1.0, 1.0]] x = [4, 3] -> [1.0, 2.0]

a singular matrix:
  refused: matrix is singular to working precision
```

`python -m pytest -q`:

```
..........                                                               [100%]
10 passed in 0.01s
```

## What the numbers say

- The 3x3 demo system solves to [1, -2, 3] with a residual of 0.00e+00 on every row, and its determinant comes out at 36.
- A 6x6 random system in the tests leaves a residual below 1e-9, and inverse times matrix is the identity to 1e-9.
- A matrix with a zero in the top-left corner solves correctly after the pivot swap, which is the case that breaks naive elimination.
- A singular matrix is refused with `matrix is singular to working precision` instead of returning infinities.

## Limits

- Dense and O(n^3) in pure Python. Fine up to a few hundred unknowns, slow beyond that, and no sparse path at all.
- Partial pivoting only, choosing the largest element in the column. That is enough for ordinary systems but not for matrices that need row scaling or complete pivoting.
- No condition number estimate and no iterative refinement, so a badly conditioned matrix can return an answer with no warning beyond the singularity check.
- The singularity threshold is a hard-coded 1e-12, which is a choice, not a measurement.
- No least squares for overdetermined systems and no complex arithmetic.
