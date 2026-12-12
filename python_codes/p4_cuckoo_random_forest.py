from math import gamma, pi, sin

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split

rng = np.random.default_rng(42)

# Step 1-2: load Iris and split into training and testing data (80:20)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42, stratify=iris.target)

# Step 3: parameter ranges (low, high)
PARAM_NAMES = ["n_estimators", "max_depth", "min_samples_split",
               "min_samples_leaf", "max_features"]
LOW = np.array([10, 2, 2, 1, 1], dtype=float)
HIGH = np.array([200, 20, 10, 5, 4], dtype=float)

# Cuckoo search parameters
N_NESTS = 10
MAX_ITERATIONS = 20
PA = 0.25            # discovery probability: fraction of worst nests abandoned
ALPHA = 0.5          # step size scaling
BETA = 1.5           # Levy flight exponent


def levy_step(size):
    sigma_u = (gamma(1 + BETA) * sin(pi * BETA / 2) /
               (gamma((1 + BETA) / 2) * BETA * 2 ** ((BETA - 1) / 2))) ** (1 / BETA)
    u = rng.normal(0, sigma_u, size)
    v = rng.normal(0, 1, size)
    return u / np.abs(v) ** (1 / BETA)


def clip_to_range(nest):
    return np.clip(nest, LOW, HIGH)


def decode(nest):
    values = np.round(nest).astype(int)
    return {name: int(v) for name, v in zip(PARAM_NAMES, values)}


# Fitness = 1 - mean 5-fold cross-validation accuracy on training data (minimise)
def fitness(nest):
    model = RandomForestClassifier(random_state=42, **decode(nest))
    accuracy = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy").mean()
    return 1 - accuracy


print("CUCKOO SEARCH - RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
print("Dataset: Iris | Train : Test = 80 : 20")
print(f"Nests: {N_NESTS} | Iterations: {MAX_ITERATIONS} | Discovery probability: {PA}")
print()

# Initialize nests randomly within parameter ranges and evaluate them
nests = rng.uniform(LOW, HIGH, size=(N_NESTS, len(PARAM_NAMES)))
fit = np.array([fitness(n) for n in nests])
best_index = np.argmin(fit)
best_nest = nests[best_index].copy()
best_fit = fit[best_index]

for iteration in range(1, MAX_ITERATIONS + 1):
    # Generate a new candidate for each nest using Levy flight
    for i in range(N_NESTS):
        step = levy_step(len(PARAM_NAMES))
        candidate = clip_to_range(nests[i] + ALPHA * step * (nests[i] - best_nest))
        candidate_fit = fitness(candidate)
        # compare with a randomly selected nest
        j = rng.integers(N_NESTS)
        if candidate_fit < fit[j]:
            nests[j] = candidate
            fit[j] = candidate_fit

    # Abandon the worst fraction (pa) of nests and build new random nests
    n_abandon = max(1, int(PA * N_NESTS))
    for k in np.argsort(fit)[-n_abandon:]:
        nests[k] = rng.uniform(LOW, HIGH)
        fit[k] = fitness(nests[k])

    # Update the best nest if a better solution is found
    index = np.argmin(fit)
    if fit[index] < best_fit:
        best_nest = nests[index].copy()
        best_fit = fit[index]

    print(f"Iteration {iteration:2d}: Best Fitness = {best_fit:.4f}")

# Decode best nest into optimal parameters and train Random Forest on full training set
best_params = decode(best_nest)
cv_accuracy = 1 - best_fit

optimized_rf = RandomForestClassifier(random_state=42, **best_params)
optimized_rf.fit(X_train, y_train)
optimized_pred = optimized_rf.predict(X_test)
optimized_acc = accuracy_score(y_test, optimized_pred)

default_rf = RandomForestClassifier(random_state=42)
default_rf.fit(X_train, y_train)
default_acc = accuracy_score(y_test, default_rf.predict(X_test))

print()
print("Best hyperparameters:")
for name in PARAM_NAMES:
    print(f"{name}: {best_params[name]}")
print()
print(f"Best Cross-validation Accuracy: {cv_accuracy * 100:.2f}%")
print(f"Default Accuracy: {default_acc * 100:.2f}%")
print(f"Optimized Random Forest Acc: {optimized_acc * 100:.2f}%")
print("Confusion matrix:")
print(confusion_matrix(y_test, optimized_pred))
