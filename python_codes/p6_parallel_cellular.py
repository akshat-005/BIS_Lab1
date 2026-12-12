import numpy as np

rng = np.random.default_rng(3)


# Objective function: f(x, y) = x^2 + y^2, minimum value 0 at (0, 0)
def objective(x, y):
    return x ** 2 + y ** 2


# Parameters
GRID_SIZE = 5
MAX_ITERATIONS = 100
MUTATION_RATE = 0.1
LOW, HIGH = -5.0, 5.0

print("PARALLEL CELLULAR ALGORITHM - MATHEMATICAL FUNCTION OPTIMIZATION")
print("Objective function: f(x, y) = x^2 + y^2")
print(f"Grid size: {GRID_SIZE} x {GRID_SIZE} | Neighbourhood: 8 cells | "
      f"Max iterations: {MAX_ITERATIONS} | Mutation rate: {MUTATION_RATE}")
print()

# Initialize a grid of cells with random positions (x, y)
grid = rng.uniform(LOW, HIGH, size=(GRID_SIZE, GRID_SIZE, 2))
fitness = np.array([[objective(*grid[r, c]) for c in range(GRID_SIZE)]
                    for r in range(GRID_SIZE)])

# Global best = cell with minimum fitness
best_index = np.unravel_index(np.argmin(fitness), fitness.shape)
global_best = grid[best_index].copy()
global_best_fitness = fitness[best_index]


def neighbourhood(r, c):
    cells = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if (dr, dc) == (0, 0):
                continue
            rr, cc = r + dr, c + dc
            if 0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE:
                cells.append((rr, cc))
    return cells


for iteration in range(1, MAX_ITERATIONS + 1):
    # Create a copy of the current grid so every cell is updated simultaneously
    old_grid = grid.copy()
    old_fitness = fitness.copy()
    new_grid = grid.copy()
    new_fitness = fitness.copy()

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            # Find the neighbouring cell with minimum fitness
            nbrs = neighbourhood(r, c)
            br, bc = min(nbrs, key=lambda rc: old_fitness[rc])
            # If the neighbour is better, move the cell towards it
            if old_fitness[br, bc] < old_fitness[r, c]:
                step = rng.random()
                move = old_grid[br, bc] - old_grid[r, c]
                new_grid[r, c] = old_grid[r, c] + step * move
            # Mutation: with mutation rate, modify the cell position randomly
            if rng.random() < MUTATION_RATE:
                new_grid[r, c] = rng.uniform(LOW, HIGH, size=2)
            new_grid[r, c] = np.clip(new_grid[r, c], LOW, HIGH)
            new_fitness[r, c] = objective(*new_grid[r, c])
            # Accept the new position only if its fitness is better
            if new_fitness[r, c] >= old_fitness[r, c]:
                new_grid[r, c] = old_grid[r, c]
                new_fitness[r, c] = old_fitness[r, c]

    grid = new_grid
    fitness = new_fitness

    # Update the global best if a better solution is found
    index = np.unravel_index(np.argmin(fitness), fitness.shape)
    if fitness[index] < global_best_fitness:
        global_best = grid[index].copy()
        global_best_fitness = fitness[index]

    if iteration in (1, 2) or iteration % 10 == 0:
        print(f"Iteration {iteration}: Best fitness = {global_best_fitness:.6f}")

print()
print("Parallel Cellular Algorithm")
print(f"Best X: {global_best[0]:.5f}")
print(f"Best Y: {global_best[1]:.5f}")
print(f"Minimum Function Value: {global_best_fitness:.6f}")
