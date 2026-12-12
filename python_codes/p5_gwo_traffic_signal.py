import numpy as np

rng = np.random.default_rng(1)

# Problem: green time for the four approaches of a junction
approaches = ["North", "South", "East", "West"]
demand = np.array([420, 360, 480, 330])     # arriving vehicles per hour
SATURATION_FLOW = 1800                      # vehicles per hour of green
LOST_TIME = 3                               # seconds lost per approach
LOW, HIGH = 10.0, 90.0                      # green time limits (seconds)
DIM = len(approaches)

# GWO parameters
N_WOLVES = 40
MAX_ITER = 300


# Fitness: flow-weighted average vehicle delay (sec/veh) using Webster's
# uniform delay model; an oversaturated approach (x >= 1) gets a large penalty.
def fitness(green):
    cycle = green.sum() + LOST_TIME * DIM
    total_delay = 0.0
    for q, g in zip(demand, green):
        lam = g / cycle                          # green ratio
        x = q * cycle / (SATURATION_FLOW * g)    # degree of saturation
        if x >= 1:
            delay = 1000 * x
        else:
            delay = cycle * (1 - lam) ** 2 / (2 * (1 - lam * x))
        total_delay += q * delay
    return total_delay / demand.sum()


print("Smart traffic signal optimization (Grey Wolf Optimization)")
print("Demand (vehicles/hour): " + ", ".join(
    f"{name} {q}" for name, q in zip(approaches, demand)))
print(f"Wolves: {N_WOLVES} | Iterations: {MAX_ITER}")
print()

# Start: initialize N wolves randomly and identify alpha, beta and delta
wolves = rng.uniform(LOW, HIGH, size=(N_WOLVES, DIM))
fit = np.array([fitness(w) for w in wolves])
order = np.argsort(fit)
alpha = wolves[order[0]].copy()
beta = wolves[order[1]].copy()
delta = wolves[order[2]].copy()
best_pos = alpha.copy()
best_fit = fit[order[0]]

# while (t < max_iterations)
for t in range(MAX_ITER):
    a = 2 - 2 * t / MAX_ITER                    # a decreases from 2 to 0

    for i in range(N_WOLVES):
        candidates = []
        for leader in (alpha, beta, delta):
            r1 = rng.random(DIM)
            r2 = rng.random(DIM)
            A = 2 * a * r1 - a
            C = 2 * r2
            D = np.abs(C * leader - wolves[i])
            candidates.append(leader - A * D)     # X1, X2, X3
        # X = (X1 + X2 + X3) / 3, then apply boundary constraints
        wolves[i] = np.clip(np.mean(candidates, axis=0), LOW, HIGH)

    # recalculate fitness, update alpha, beta, delta
    fit = np.array([fitness(w) for w in wolves])
    order = np.argsort(fit)
    alpha = wolves[order[0]].copy()
    beta = wolves[order[1]].copy()
    delta = wolves[order[2]].copy()
    if fit[order[0]] < best_fit:
        best_fit = fit[order[0]]
        best_pos = alpha.copy()

    if (t + 1) % 20 == 0:
        print(f"Iteration {t + 1:3d}: best fitness = {best_fit:.4f}")

# Return alpha as the best solution
cycle = best_pos.sum() + LOST_TIME * DIM
print()
for name, g in zip(approaches, best_pos):
    print(f"{name} Green Time: {g:.2f} sec")
print(f"Total cycle length: {cycle:.2f} sec")
print(f"Fitness = {best_fit:.3f}")
print(f"Fixed-time baseline (30 sec each) fitness = {fitness(np.full(DIM, 30.0)):.3f}")
