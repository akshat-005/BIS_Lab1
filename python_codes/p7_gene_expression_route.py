import numpy as np

rng = np.random.default_rng(11)

# Step 1: cities (0 = warehouse / depot) and the distance matrix (km)
cities = ["Warehouse", "Market", "School", "Hospital", "Mall"]
dist = np.array([
    [0, 9, 25, 14, 27],
    [9, 0, 44, 20, 23],
    [25, 44, 0, 42, 9],
    [14, 20, 42, 0, 22],
    [27, 23, 9, 22, 0],
])
n = len(cities)

print("GENE EXPRESSION ALGORITHM - SHORTEST DELIVERY ROUTE")
print("City indices: " + ", ".join(f"{i} = {name}" for i, name in enumerate(cities)))
print()

# Step 3: GA parameters
POP_SIZE = 30
GENERATIONS = 100
MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8


# Gene expression: a gene is a vector of random keys; expressing the gene gives
# the route by ordering the cities by their key values.
def express(genes):
    return [int(c) for c in np.argsort(genes)]


def route_distance(route):
    return sum(dist[route[i], route[(i + 1) % n]] for i in range(n))


def fitness(genes):
    return 1 / route_distance(express(genes))


# Step 4: population of random routes (genes)
population = rng.random((POP_SIZE, n))
best_genes = max(population, key=fitness).copy()
best_distance = route_distance(express(best_genes))
print(f"Generation 0: best distance = {best_distance:.1f}")

# Step 5-8: repeat selection, crossover, mutation and population update
for generation in range(1, GENERATIONS + 1):
    ranked = sorted(population, key=fitness, reverse=True)
    parents_pool = ranked[: POP_SIZE // 2]
    new_population = [best_genes.copy()]              # keep the best gene

    while len(new_population) < POP_SIZE:
        i, j = rng.choice(len(parents_pool), size=2, replace=False)
        parent1, parent2 = parents_pool[i], parents_pool[j]
        if rng.random() < CROSSOVER_RATE:
            point = rng.integers(1, n)
            child = np.concatenate([parent1[:point], parent2[point:]])
        else:
            child = parent1.copy()
        mask = rng.random(n) < MUTATION_RATE
        child[mask] = rng.random(mask.sum())
        new_population.append(child)

    population = np.array(new_population)
    current = max(population, key=fitness)
    current_distance = route_distance(express(current))
    if current_distance < best_distance:
        best_genes = current.copy()
        best_distance = current_distance
        print(f"Generation {generation}: best distance = {best_distance:.1f}")

# Express the best gene into a route that starts and ends at the warehouse
route = express(best_genes)
start = route.index(0)
route = route[start:] + route[:start]
if route[1] > route[-1]:                 # same loop in both directions; pick one
    route = [route[0]] + route[1:][::-1]

print()
print("Best Route:", route)
names = " -> ".join(cities[c] for c in route) + " -> " + cities[route[0]]
print("Best Route (names):", names)
print(f"Minimum dist: {route_distance(route):.1f}")
