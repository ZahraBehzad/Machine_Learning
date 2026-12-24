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

def GWO(objf, lb, ub, dim, SearchAgents_no, Max_iter, seed=None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    Alpha_pos = np.zeros(dim)
    Alpha_score = float("inf")
    
    Beta_pos = np.zeros(dim)
    Beta_score = float("inf")
    
    Delta_pos = np.zeros(dim)
    Delta_score = float("inf")

    if not isinstance(lb, list):
        lb = [lb] * dim
    if not isinstance(ub, list):
        ub = [ub] * dim
    
    Positions = np.zeros((SearchAgents_no, dim))
    for i in range(dim):
        Positions[:, i] = np.random.uniform(0, 1, SearchAgents_no) * (ub[i] - lb[i]) + lb[i]
    
    Convergence_curve = np.zeros(Max_iter)

    name = getattr(objf, "__name__", str(objf))
    print(f"GWO is optimizing '{name}'")
    timerStart = time.time()

    for l in range(Max_iter):
        for i in range(SearchAgents_no):
            # clip each dimension
            for j in range(dim):
                Positions[i, j] = np.clip(Positions[i, j], lb[j], ub[j])

            fitness = objf(Positions[i, :])

            if fitness < Alpha_score:
                Alpha_score = fitness
                Alpha_pos = Positions[i, :].copy()

            elif fitness < Beta_score:
                Beta_score = fitness
                Beta_pos = Positions[i, :].copy()

            elif fitness < Delta_score:
                Delta_score = fitness
                Delta_pos = Positions[i, :].copy()

        a = 2 - l * (2 / Max_iter)

        for i in range(SearchAgents_no):
            for j in range(dim):
                r1, r2 = random.random(), random.random()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * Alpha_pos[j] - Positions[i, j])
                X1 = Alpha_pos[j] - A1 * D_alpha

                r1, r2 = random.random(), random.random()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * Beta_pos[j] - Positions[i, j])
                X2 = Beta_pos[j] - A2 * D_beta

                r1, r2 = random.random(), random.random()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * Delta_pos[j] - Positions[i, j])
                X3 = Delta_pos[j] - A3 * D_delta

                Positions[i, j] = (X1 + X2 + X3) / 3

        Convergence_curve[l] = Alpha_score
        print(f"Iteration {l} | Best Fitness: {Alpha_score}")

    timerEnd = time.time()
    print("Completed in", (timerEnd - timerStart), "seconds")
    return Alpha_pos, Convergence_curve







num_features = 20
SearchAgents_no = 10
Max_iter = 20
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
    return min( desired, max(2, min_count) )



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




fit, conv_gwo = GWO(fitness_function, 0, 1, num_features, SearchAgents_no, Max_iter, seed=RANDOM_STATE)
selected_features_gwo = np.where(fit >= THRESHOLD)[0]

print("\n=== GWO Results ===")
print(f"Selected features: {selected_features_gwo}")
print(f"Number of selected features: {len(selected_features_gwo)} / {num_features}")

if len(selected_features_gwo) == 0:
    print("No features selected. Consider lowering the threshold or check data.")
else:
    train_x_gwo = train_x.iloc[:, selected_features_gwo]
    test_x_gwo = test_x.iloc[:, selected_features_gwo]

    final_clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=min(7, max(1, len(train_y)-1))))
    final_clf.fit(train_x_gwo, train_y)
    predicted_gwo = final_clf.predict(test_x_gwo)

    acc_gwo = accuracy_score(test_y, predicted_gwo)
    print("GWO Accuracy on test set:", acc_gwo)
    print("Confusion Matrix:")
    print(confusion_matrix(test_y, predicted_gwo))

plt.figure()
plt.plot(conv_gwo, label="GWO")
plt.title("GWO Convergence Curve")
plt.xlabel("Iteration")
plt.ylabel("Fitness (lower is better)")
plt.legend()
plt.grid(True)
plt.show()