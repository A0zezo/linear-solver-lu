"""Solve a system, check the residual, then look at a determinant and a singular matrix."""
from linsolve import LUSolveError, determinant, lu_decompose, solve

matrix = [
    [4.0, -2.0, 1.0],
    [-2.0, 4.0, -2.0],
    [1.0, -2.0, 4.0],
]
rhs = [11.0, -16.0, 17.0]

solution = solve(matrix, rhs)
print("system:")
for row, value in zip(matrix, rhs):
    print(f"  {row} x = {value}")
print(f"solution: {[round(value, 9) for value in solution]}")
residual = [sum(matrix[i][k] * solution[k] for k in range(3)) - rhs[i] for i in range(3)]
print(f"residual: {[f'{value:.2e}' for value in residual]}")

lower, upper, permutation, sign = lu_decompose(matrix)
print()
print(f"permutation {permutation}, sign {sign}")
print(f"U diagonal: {[round(upper[i][i], 4) for i in range(3)]}")
print(f"determinant: {determinant(matrix):.4f}")

print()
print("a system that needs a row swap:")
swap = [[0.0, 2.0], [1.0, 1.0]]
print(f"  {swap} x = [4, 3] -> {solve(swap, [4.0, 3.0])}")

print()
print("a singular matrix:")
try:
    solve([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])
except LUSolveError as exc:
    print(f"  refused: {exc}")
