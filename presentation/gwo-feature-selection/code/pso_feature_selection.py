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
num_particles = 10
max_iter = 20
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




def fitness_function(positions):
    features = np.where(positions >= THRESHOLD)[0]

    if len(features) == 0:
        return 1.0

    X_sub = train_x.iloc[:, features]
    if len(np.unique(train_y)) < 2:
        return 1.0

    n_splits = safe_n_splits(train_y, desired=3)
    n_train = len(train_y)
    k_safe = min(7, max(1, n_train - 1))

    clf = make_pipeline(StandardScaler(),
                        KNeighborsClassifier(n_neighbors=k_safe))

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    try:
        scores = cross_val_score(clf, X_sub, train_y, cv=cv, scoring='accuracy', n_jobs=-1)
    except Exception:
        clf.fit(X_sub, train_y)
        scores = np.array([clf.score(X_sub, train_y)])

    mean_acc = scores.mean()
    w = 0.9
    return -(w * mean_acc + (1 - w) * (1.0 / len(features)))




def PSO(objf, lb, ub, dim, num_particles, max_iter, seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    X = np.random.uniform(lb, ub, (num_particles, dim))
    V = np.zeros((num_particles, dim))

    pbest = X.copy()
    pbest_score = np.array([objf(x) for x in X])
    gbest_idx = np.argmin(pbest_score)
    gbest = X[gbest_idx].copy()
    gbest_score = pbest_score[gbest_idx]

    w = 0.7
    c1, c2 = 1.5, 1.5
    convergence_curve = []

    print(f"PSO is optimizing '{objf.__name__}'")
    timerStart = time.time()

    for t in range(max_iter):
        for i in range(num_particles):
            r1, r2 = np.random.rand(dim), np.random.rand(dim)
            V[i] = (w * V[i]) + (c1 * r1 * (pbest[i] - X[i])) + (c2 * r2 * (gbest - X[i]))
            X[i] = np.clip(X[i] + V[i], lb, ub)

            fit = objf(X[i])
            if fit < pbest_score[i]:
                pbest[i] = X[i].copy()
                pbest_score[i] = fit
                if fit < gbest_score:
                    gbest = X[i].copy()
                    gbest_score = fit

        convergence_curve.append(gbest_score)
        print(f"Iteration {t} | Best Fitness: {gbest_score}")

    timerEnd = time.time()
    print("Completed in", (timerEnd - timerStart), "seconds")

    return gbest, np.array(convergence_curve)





fit_pso, conv_pso = PSO(fitness_function, 0, 1, num_features, num_particles, max_iter, seed=RANDOM_STATE)
selected_features_pso = np.where(fit_pso >= THRESHOLD)[0]

print("\n=== PSO Results ===")
print(f"Selected features: {selected_features_pso}")
print(f"Number of selected features: {len(selected_features_pso)} / {num_features}")

if len(selected_features_pso) == 0:
    print("No features selected. Consider lowering the threshold or check data.")
else:
    train_x_pso = train_x.iloc[:, selected_features_pso]
    test_x_pso = test_x.iloc[:, selected_features_pso]

    final_clf = make_pipeline(StandardScaler(),
                              KNeighborsClassifier(n_neighbors=min(7, max(1, len(train_y) - 1))))
    final_clf.fit(train_x_pso, train_y)
    predicted_pso = final_clf.predict(test_x_pso)

    acc_pso = accuracy_score(test_y, predicted_pso)
    print("PSO Accuracy on test set:", acc_pso)
    print("Confusion Matrix:")
    print(confusion_matrix(test_y, predicted_pso))

plt.figure()
plt.plot(conv_pso, label="PSO")
plt.title("PSO Convergence Curve")
plt.xlabel("Iteration")
plt.ylabel("Fitness (lower is better)")
plt.legend()
plt.grid(True)
plt.show()
