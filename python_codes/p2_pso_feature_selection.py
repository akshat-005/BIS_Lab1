import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier

# Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
n_features = X.shape[1]

print("PARTICLE SWARM OPTIMIZATION - FEATURE SELECTION (IRIS)")
print("Dataset: Iris")
print(f"Total samples: {X.shape[0]}")
print(f"Total features: {n_features}")
print(f"Number of classes: {len(np.unique(y))}")

# PSO parameters
n_particles = 10
n_iterations = 30
w = 0.7      # inertia weight
c1 = 1.5     # cognitive coefficient
c2 = 1.5     # social coefficient

print()
print("PSO Parameters:")
print(f"Particles: {n_particles}")
print(f"Iterations: {n_iterations}")
print(f"Inertia Weight: {w}")
print(f"Cognitive (c1): {c1}")
print(f"Social (c2): {c2}")
print()

rng = np.random.default_rng(42)

# Initialize particle positions as random binary vectors (1 = feature selected)
pos = rng.integers(0, 2, size=(n_particles, n_features))
for i in range(n_particles):
    if np.sum(pos[i]) == 0:
        pos[i, rng.integers(0, n_features)] = 1
# Initialize particle velocities randomly
vel = rng.uniform(-1, 1, size=(n_particles, n_features))


# Fitness: 0.95 * (1 - accuracy) + 0.05 * (selected features / total features)
def fitness(position):
    selected = np.where(position == 1)[0]
    if len(selected) == 0:
        return 1.0
    knn = KNeighborsClassifier(n_neighbors=5)
    accuracy = cross_val_score(knn, X[:, selected], y, cv=5, scoring="accuracy").mean()
    return 0.95 * (1 - accuracy) + 0.05 * (len(selected) / n_features)


# Personal best (pbest) for each particle and global best (gbest) over the swarm
pbest = pos.copy()
pbest_fitness = np.array([fitness(p) for p in pos])
best_index = np.argmin(pbest_fitness)
gbest = pbest[best_index].copy()
gbest_fitness = pbest_fitness[best_index]

for iteration in range(1, n_iterations + 1):
    for i in range(n_particles):
        r1 = rng.random(n_features)
        r2 = rng.random(n_features)
        vel[i] = (w * vel[i]
                  + c1 * r1 * (pbest[i] - pos[i])
                  + c2 * r2 * (gbest - pos[i]))
        # sigmoid of velocity gives the probability of each bit being 1
        probability = 1 / (1 + np.exp(-np.clip(vel[i], -500, 500)))
        pos[i] = (rng.random(n_features) < probability).astype(int)

        current_fitness = fitness(pos[i])
        if current_fitness < pbest_fitness[i]:
            pbest[i] = pos[i].copy()
            pbest_fitness[i] = current_fitness
        if pbest_fitness[i] < gbest_fitness:
            gbest = pbest[i].copy()
            gbest_fitness = pbest_fitness[i]
    print(f"Iteration {iteration:2d}: best fitness = {gbest_fitness:.4f}")

selected_features = np.where(gbest == 1)[0]
print()
print("Best Feature Subset:", gbest.tolist())
print("Selected Feature:", ", ".join(feature_names[i] for i in selected_features))
print("Number of selected features:", len(selected_features))
print(f"Best fitness: {gbest_fitness:.4f}")

X_best = X[:, selected_features]
knn = KNeighborsClassifier(n_neighbors=5)
accuracy = cross_val_score(knn, X_best, y, cv=5, scoring="accuracy").mean()
print(f"Cross-validation accuracy: {accuracy * 100:.2f}%")
