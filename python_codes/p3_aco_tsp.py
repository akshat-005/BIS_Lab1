import math
import random

random.seed(7)

# Step 1: cities with their coordinates (the colony nest is city E)
cities = {
    "A": (8.64, 2.39),
    "B": (5.05, 7.53),
    "C": (2.08, 5.57),
    "D": (2.01, 4.16),
    "E": (7.83, 7.44),
}
names = list(cities.keys())
NEST = "E"

# Step 2: distance matrix between all cities
dist = {}
for a in names:
    for b in names:
        dist[(a, b)] = math.dist(cities[a], cities[b])

# Step 3: ACO parameters
NUM_ANTS = 10
ITERATIONS = 50
ALPHA = 1                  # importance of pheromone
BETA = 2                   # importance of distance (heuristic)
EVAPORATION_RATE = 0.5
Q = 100                    # pheromone deposit constant

print("ANT COLONY OPTIMIZATION - TRAVELLING SALESMAN PROBLEM")
print(f"Number of cities: {len(names)}")
print(f"Number of ants: {NUM_ANTS}")
print(f"Number of iterations: {ITERATIONS}")
print(f"Alpha: {ALPHA} | Beta: {BETA} | Evaporation rate: {EVAPORATION_RATE} | Q: {Q}")
print()
print("Distance matrix:")
print("     " + "".join(f"{c:>7}" for c in names))
for a in names:
    print(f"{a:>4} " + "".join(f"{dist[(a, b)]:7.2f}" for b in names))
print()

# Step 4: equal pheromone on all paths
pheromone = {(a, b): 1.0 for a in names for b in names if a != b}


# Step 5: construct a tour -> start at nest, move probabilistically, return to nest
def construct_tour():
    tour = [NEST]
    unvisited = [c for c in names if c != NEST]
    while unvisited:
        current = tour[-1]
        weights = [
            (pheromone[(current, c)] ** ALPHA) * ((1 / dist[(current, c)]) ** BETA)
            for c in unvisited
        ]
        next_city = random.choices(unvisited, weights=weights)[0]
        tour.append(next_city)
        unvisited.remove(next_city)
    tour.append(NEST)
    return tour


def tour_length(tour):
    return sum(dist[(tour[i], tour[i + 1])] for i in range(len(tour) - 1))


best_tour = None
best_length = float("inf")

# Step 6: repeat for each iteration
for iteration in range(1, ITERATIONS + 1):
    completed = []
    for ant in range(NUM_ANTS):
        tour = construct_tour()
        length = tour_length(tour)
        completed.append((tour, length))
        if length < best_length:                      # keep shorter route
            best_tour, best_length = tour, length

    # evaporate pheromone on all paths
    for key in pheromone:
        pheromone[key] *= (1 - EVAPORATION_RATE)

    # deposit pheromone on completed paths: deposit = Q / tour distance
    for tour, length in completed:
        deposit = Q / length
        for i in range(len(tour) - 1):
            pheromone[(tour[i], tour[i + 1])] += deposit
            pheromone[(tour[i + 1], tour[i])] += deposit

    if iteration == 1 or iteration % 10 == 0:
        print(f"Iteration {iteration:2d}: best distance = {best_length:.2f}")

# Step 7: display best route and its total distance
# A closed tour has two directions of equal length; print the direction that
# goes first to the alphabetically larger neighbour of the nest.
route = best_tour[:]
if route[1] < route[-2]:
    route = [NEST] + route[1:-1][::-1] + [NEST]

route_text = " -> ".join(route)
print()
print("Optimization completed!")
print(f"Best Route found: {route_text}")
print(f"Total Distance: {best_length:.2f} units")
print(f"Shortest Route: {route_text}")
print(f"Minimum distance: {best_length:.2f} units")
