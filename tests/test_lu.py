import random

import pytest

from linsolve import LUSolveError, determinant, inverse, lu_decompose, solve


def test_solve_two_by_two():
    assert solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0]) == pytest.approx([1.0, 3.0])


def test_solve_three_by_three():
    matrix = [[4.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 4.0]]
    rhs = [11.0, -16.0, 17.0]
    solution = solve(matrix, rhs)
    assert solution == pytest.approx([1.0, -2.0, 3.0], abs=1e-9)


def test_identity():
    assert solve([[1.0, 0.0], [0.0, 1.0]], [7.0, -3.0]) == pytest.approx([7.0, -3.0])


def test_pivoting_is_needed_and_works():
    # a zero in the top-left corner forces a row swap
    solution = solve([[0.0, 2.0], [1.0, 1.0]], [4.0, 3.0])
    assert solution == pytest.approx([1.0, 2.0])


def test_decomposition_reconstructs_the_matrix():
    rng = random.Random(2)
    matrix = [[rng.uniform(-5, 5) for _ in range(4)] for _ in range(4)]
    lower, upper, permutation, _ = lu_decompose(matrix)
    for row in range(4):
        for column in range(4):
            total = sum(lower[row][k] * upper[k][column] for k in range(4))
            assert total == pytest.approx(matrix[permutation[row]][column], abs=1e-9)


def test_determinant():
    assert determinant([[1.0, 2.0], [3.0, 4.0]]) == pytest.approx(-2.0)
    assert determinant([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]) == pytest.approx(24.0)


def test_inverse_times_matrix_is_identity():
    rng = random.Random(5)
    matrix = [[rng.uniform(1, 3) for _ in range(3)] for _ in range(3)]
    matrix[0][0] += 5.0                     # keep it well conditioned
    product = [[sum(matrix[i][k] * inverse(matrix)[k][j] for k in range(3)) for j in range(3)]
               for i in range(3)]
    for i in range(3):
        for j in range(3):
            assert product[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-9)


def test_residual_is_small():
    rng = random.Random(9)
    size = 6
    matrix = [[rng.uniform(-2, 2) for _ in range(size)] for _ in range(size)]
    for index in range(size):
        matrix[index][index] += size
    rhs = [rng.uniform(-5, 5) for _ in range(size)]
    solution = solve(matrix, rhs)
    for row in range(size):
        assert sum(matrix[row][column] * solution[column] for column in range(size)) == \
            pytest.approx(rhs[row], abs=1e-9)


def test_singular_matrix_raises():
    with pytest.raises(LUSolveError):
        solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])


def test_validation():
    with pytest.raises(LUSolveError):
        solve([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])
    with pytest.raises(LUSolveError):
        solve([[1.0, 2.0]], [1.0, 2.0, 3.0])
    with pytest.raises(LUSolveError):
        lu_decompose([])
