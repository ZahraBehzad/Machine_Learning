import numpy as np
import matplotlib.pyplot as plt


def objective_function(x):
    return np.sum(x**2)


num_wolves = 8       
dimensions = 2       
max_iter = 30        
lb, ub = -10, 10       

wolves = np.random.uniform(lb, ub, (num_wolves, dimensions))


alpha_pos = np.zeros(dimensions)
alpha_score = float("inf")
beta_pos = np.zeros(dimensions)
beta_score = float("inf")
delta_pos = np.zeros(dimensions)
delta_score = float("inf")

convergence_curve = []


plt.ion()
fig, ax = plt.subplots(figsize=(6, 6))

scat_wolves = ax.scatter(wolves[:, 0], wolves[:, 1], color='gray', label='Wolves')
alpha_point, = ax.plot([], [], 'r*', markersize=15, label='Alpha')
beta_point, = ax.plot([], [], 'D', color='orange', markersize=8, label='Beta')
delta_point, = ax.plot([], [], 'P', color='blue', markersize=8, label='Delta')

ax.set_xlim(lb, ub)
ax.set_ylim(lb, ub)
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_title("Grey Wolf Optimization")
ax.legend()
ax.grid(True)




for t in range(max_iter):
    for i in range(num_wolves):
        fitness = objective_function(wolves[i])
        
        if fitness < alpha_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = alpha_score, alpha_pos.copy()
            alpha_score, alpha_pos = fitness, wolves[i].copy()
        elif fitness < beta_score:
            delta_score, delta_pos = beta_score, beta_pos.copy()
            beta_score, beta_pos = fitness, wolves[i].copy()
        elif fitness < delta_score:
            delta_score, delta_pos = fitness, wolves[i].copy()


    a = 2 - 2 * t / max_iter


    for i in range(num_wolves):
        r1, r2 = np.random.rand(dimensions), np.random.rand(dimensions)
        A1 = 2 * a * r1 - a
        C1 = 2 * r2
        D_alpha = np.abs(C1 * alpha_pos - wolves[i])
        X1 = alpha_pos - A1 * D_alpha

        r1, r2 = np.random.rand(dimensions), np.random.rand(dimensions)
        A2 = 2 * a * r1 - a
        C2 = 2 * r2
        D_beta = np.abs(C2 * beta_pos - wolves[i])
        X2 = beta_pos - A2 * D_beta

        r1, r2 = np.random.rand(dimensions), np.random.rand(dimensions)
        A3 = 2 * a * r1 - a
        C3 = 2 * r2
        D_delta = np.abs(C3 * delta_pos - wolves[i])
        X3 = delta_pos - A3 * D_delta


        wolves[i] = (X1 + X2 + X3) / 3
        wolves[i] = np.clip(wolves[i], lb, ub)


    convergence_curve.append(alpha_score)


    scat_wolves.set_offsets(wolves)
    alpha_point.set_data(alpha_pos[0], alpha_pos[1])
    beta_point.set_data(beta_pos[0], beta_pos[1])
    delta_point.set_data(delta_pos[0], delta_pos[1])

    ax.set_title(f"Grey Wolf Optimization - Iteration {t+1}/{max_iter}\nBest = {alpha_score:.5f}")
    plt.pause(0.9)


plt.ioff()
plt.show()


plt.figure(figsize=(7, 4))
plt.plot(convergence_curve, 'r-', linewidth=2)
plt.title("Grey Wolf Optimization convergence plot")
plt.xlabel("Iteration")
plt.ylabel("Best Fitness Value")
plt.grid(True)
plt.show()

print("alpha position:", alpha_pos)
print("alpha score:", alpha_score)
