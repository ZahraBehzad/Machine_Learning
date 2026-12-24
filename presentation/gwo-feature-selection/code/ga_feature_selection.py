import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import random
import time   


num_features = 20
population_size = 10
num_generations = 20
mutation_rate = 0.1
crossover_rate = 0.8
RANDOM_STATE = 42
THRESHOLD = 0.5

random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


data_df = pd.read_csv('data/mobile_price_dataset.csv')
X = data_df.iloc[:, :num_features]
y = data_df.iloc[:, -1]

train_x, test_x, train_y, test_y = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)


def safe_n_splits(y, desired=3):
    counts = np.bincount(np.asarray(y))
    if len(counts) == 0:
        return 2
    min_count = counts.min()
    return min(desired, max(2, min_count))


def fitness_function(chromosome):
    features = np.where(chromosome >= THRESHOLD)[0]
    if len(features) == 0:
        return 1.0  

    X_sub = train_x.iloc[:, features]
    clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
    n_splits = safe_n_splits(train_y, desired=3)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(clf, X_sub, train_y, cv=cv, scoring='accuracy', n_jobs=-1)
    mean_acc = scores.mean()

    w = 0.9
    return -(w * mean_acc + (1 - w) * (1.0 / len(features)))


def initialize_population(pop_size, dim):
    return np.random.uniform(0, 1, (pop_size, dim))

def selection(population, fitness):
    i, j = np.random.randint(0, len(population), 2)
    return population[i] if fitness[i] < fitness[j] else population[j]

def crossover(parent1, parent2):
    if np.random.rand() < crossover_rate:
        point = np.random.randint(1, len(parent1) - 1)
        child1 = np.concatenate((parent1[:point], parent2[point:]))
        child2 = np.concatenate((parent2[:point], parent1[point:]))
        return child1, child2
    else:
        return parent1.copy(), parent2.copy()

def mutate(chromosome):
    for i in range(len(chromosome)):
        if np.random.rand() < mutation_rate:
            chromosome[i] = np.clip(chromosome[i] + np.random.normal(0, 0.1), 0, 1)
    return chromosome

def simple_ga(objf, dim, pop_size, generations):
    print(f"GA is optimizing '{objf.__name__}'")
    timerStart = time.time()  

    population = initialize_population(pop_size, dim)
    fitness_values = np.array([objf(ind) for ind in population])

    best_idx = np.argmin(fitness_values)
    gbest = population[best_idx].copy()
    gbest_score = fitness_values[best_idx]
    convergence_curve = []

    for gen in range(generations):
        new_population = [gbest.copy()]
        while len(new_population) < pop_size:
            parent1 = selection(population, fitness_values)
            parent2 = selection(population, fitness_values)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutate(child1)
            child2 = mutate(child2)
            new_population.extend([child1, child2])

        population = np.array(new_population[:pop_size])
        fitness_values = np.array([objf(ind) for ind in population])

        best_idx = np.argmin(fitness_values)
        if fitness_values[best_idx] < gbest_score:
            gbest_score = fitness_values[best_idx]
            gbest = population[best_idx].copy()

        convergence_curve.append(gbest_score)
        print(f"Generation {gen+1} | Best Fitness: {gbest_score}")

    timerEnd = time.time()  
    print("Completed in", round(timerEnd - timerStart, 3), "seconds")

    return gbest, convergence_curve



best_sol_ga, conv_ga = simple_ga(fitness_function, num_features, population_size, num_generations)
selected_features_ga = np.where(best_sol_ga >= THRESHOLD)[0]

print("\n=== GA Results ===")
print(f"Selected features: {selected_features_ga}")
print(f"Number of selected features: {len(selected_features_ga)} / {num_features}")

if len(selected_features_ga) == 0:
    print("No features selected.")
else:
    train_x_ga = train_x.iloc[:, selected_features_ga]
    test_x_ga = test_x.iloc[:, selected_features_ga]

    final_clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))
    final_clf.fit(train_x_ga, train_y)
    predicted_ga = final_clf.predict(test_x_ga)

    acc_ga = accuracy_score(test_y, predicted_ga)
    print("GA Accuracy on test set:", acc_ga)
    print("Confusion Matrix:")
    print(confusion_matrix(test_y, predicted_ga))

plt.figure()
plt.plot(conv_ga, label="GA")
plt.title("Genetic Algorithm Convergence Curve")
plt.xlabel("Generation")
plt.ylabel("Fitness (lower is better)")
plt.legend()
plt.grid(True)
plt.show()