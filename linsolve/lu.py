"""Solving linear systems by LU decomposition with partial pivoting, in plain Python.

The matrix is reduced to a lower and an upper triangular factor with row swaps recorded in a
permutation, then two triangular solves finish the job. Partial pivoting picks the largest available
pivot in the column, which keeps the elimination stable enough for ordinary systems. It does not make
the method stable for every matrix: the docstring says that rather than implying otherwise.
"""
from __future__ import annotations


class LUSolveError(ValueError):
    pass


def _as_matrix(matrix) -> list[list[float]]:
    rows = [list(map(float, row)) for row in matrix]
    if not rows:
        raise LUSolveError("matrix is empty")
    size = len(rows[0])
    if any(len(row) != size for row in rows):
        raise LUSolveError("matrix must be square")
    if len(rows) != size:
        raise LUSolveError("matrix must be square")
    return rows


def lu_decompose(matrix):
    """Return (L, U, permutation, sign) with P*A = L*U."""
    a = _as_matrix(matrix)
    size = len(a)
    lower = [[0.0] * size for _ in range(size)]
    permutation = list(range(size))
    sign = 1
    for column in range(size):
        pivot_row = max(range(column, size), key=lambda row: abs(a[row][column]))
        if abs(a[pivot_row][column]) < 1e-12:
            raise LUSolveError("matrix is singular to working precision")
        if pivot_row != column:
            a[column], a[pivot_row] = a[pivot_row], a[column]
            # the multipliers already stored for these two rows belong to the rows, so they move too
            lower[column][:column], lower[pivot_row][:column] = \
                lower[pivot_row][:column], lower[column][:column]
            permutation[column], permutation[pivot_row] = permutation[pivot_row], permutation[column]
            sign = -sign
        lower[column][column] = 1.0
        pivot = a[column][column]
        for row in range(column + 1, size):
            factor = a[row][column] / pivot
            lower[row][column] = factor
            if factor:
                for inner in range(column, size):
                    a[row][inner] -= factor * a[column][inner]
    return lower, a, permutation, sign


def _forward(lower, rhs):
    size = len(lower)
    solution = [0.0] * size
    for row in range(size):
        total = rhs[row] - sum(lower[row][column] * solution[column] for column in range(row))
        solution[row] = total / lower[row][row]
    return solution


def _backward(upper, rhs):
    size = len(upper)
    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        total = rhs[row] - sum(upper[row][column] * solution[column]
                               for column in range(row + 1, size))
        solution[row] = total / upper[row][row]
    return solution


def solve(matrix, rhs) -> list[float]:
    lower, upper, permutation, _ = lu_decompose(matrix)
    values = [float(value) for value in rhs]
    if len(values) != len(lower):
        raise LUSolveError("right-hand side has the wrong length")
    permuted = [values[index] for index in permutation]
    return _backward(upper, _forward(lower, permuted))


def determinant(matrix) -> float:
    _, upper, _, sign = lu_decompose(matrix)
    result = float(sign)
    for index in range(len(upper)):
        result *= upper[index][index]
    return result


def inverse(matrix):
    lower, upper, permutation, _ = lu_decompose(matrix)
    size = len(lower)
    columns = []
    for target in range(size):
        basis = [1.0 if row == target else 0.0 for row in range(size)]
        permuted = [basis[index] for index in permutation]
        columns.append(_backward(upper, _forward(lower, permuted)))
    return [[columns[column][row] for column in range(size)] for row in range(size)]
