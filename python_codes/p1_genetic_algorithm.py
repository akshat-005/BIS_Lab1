import random

random.seed(2)

# Step 1: doctors and shifts
doctors = ["D1", "D2", "D3", "D4", "D5", "D6"]
shifts = ["M", "E", "N"]                      # Morning, Evening, Night
shift_names = {"M": "Morning", "E": "Evening", "N": "Night"}
REQUIRED_PER_SHIFT = 2                        # each shift needs exactly 2 doctors

# Step 3: GA parameters
POPULATION_SIZE = 20
GENERATIONS = 100
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.2


# Step 4: generate population of random rosters (gene = shift of a doctor)
def generate_population(size):
    return [[random.choice(shifts) for _ in doctors] for _ in range(size)]


# Step 5: fitness -> penalty = |M-2| + |E-2| + |N-2|, fitness = 1 / (1 + penalty)
def calculate_fitness(chromosome):
    penalty = 0
    for shift in shifts:
        penalty += abs(chromosome.count(shift) - REQUIRED_PER_SHIFT)
    return 1 / (1 + penalty)


# Step 6: selection -> two parents from the better half of the population
def selection(population):
    ranked = sorted(population, key=calculate_fitness, reverse=True)
    better_half = ranked[: len(ranked) // 2]
    return random.sample(better_half, 2)


# Step 7: crossover -> exchange gene parts at a random crossover point
def crossover(parent1, parent2):
    point = random.randint(1, len(doctors) - 1)
    return parent1[:point] + parent2[point:]


# Step 8: mutation -> change one randomly selected gene with mutation probability
def mutation(chromosome):
    if random.random() < MUTATION_RATE:
        gene = random.randrange(len(chromosome))
        chromosome[gene] = random.choice(shifts)
    return chromosome


# Step 9: genetic algorithm
def genetic_algorithm():
    population = generate_population(POPULATION_SIZE)
    best = max(population, key=calculate_fitness)[:]
    best_fitness = calculate_fitness(best)
    print("GENETIC ALGORITHM - DUTY DOCTOR SHIFT SCHEDULING")
    print(f"Doctors: {len(doctors)} | Shifts: {len(shifts)} | "
          f"Required per shift: {REQUIRED_PER_SHIFT}")
    print(f"Generation 0: best fitness = {best_fitness:.4f}")

    for generation in range(1, GENERATIONS + 1):
        new_population = [best[:]]                      # keep the best roster
        while len(new_population) < POPULATION_SIZE:
            parent1, parent2 = selection(population)
            if random.random() < CROSSOVER_RATE:
                child = crossover(parent1, parent2)
            else:
                child = parent1[:]
            new_population.append(mutation(child))
        population = new_population

        current = max(population, key=calculate_fitness)
        if calculate_fitness(current) > best_fitness:
            best = current[:]
            best_fitness = calculate_fitness(best)
            print(f"Generation {generation}: best fitness = {best_fitness:.4f}")
        if best_fitness == 1.0:
            print(f"Optimal roster found at generation {generation}")
            break
    return best


# Step 10: display best duty roster and its fitness
best_roster = genetic_algorithm()
print()
print("Best Duty Doctor Schedule:")
for doctor, shift in zip(doctors, best_roster):
    print(f"{doctor} -> {shift_names[shift]}")

print()
print("Shift Distribution:")
for shift in shifts:
    print(f"{shift_names[shift]} = {best_roster.count(shift)}")

conflicts = sum(abs(best_roster.count(s) - REQUIRED_PER_SHIFT) for s in shifts)
print(f"Conflicts = {conflicts}")
print(f"Fitness = {calculate_fitness(best_roster):.3f}")
