"""
TD(λ) Learning Implementation.

This module implements temporal difference learning with eligibility traces
for predicting state values in a random walk Markov chain, reproducing
experiments from Sutton's work.
"""

import matplotlib.pyplot as plt
import numpy as np


def generate_sequence():
    """
    Generate a single random walk sequence through states B, C, D, E, F.

    Starting from state D (index 3), the walk proceeds randomly left or right
    with equal probability until reaching a terminal state (0 or 6).

    Returns
    -------
    tuple
        A tuple containing:
        - np.ndarray: Sequence of one-hot encoded state vectors (5 states)
        - int: Reward value (1 if terminal state is 6, 0 otherwise)
    """
    # Starting state D corresponds to index 3 in [B, C, D, E, F]
    state = 3
    x = []
    while state != 0 and state != 6:
        xt = np.array([0, 0, 0, 0, 0])
        xt[state - 1] = 1
        x.append(xt)
        r = np.random.random()
        if r >= 0.5:
            state += 1
        else:
            state -= 1

    z = 0
    if state == 6:
        z = 1
    return np.array(x), z


def fig_3():
    """
    Generate Figure 3: RMS error vs lambda for fixed alpha.

    Implements TD(λ) learning to reproduce Sutton's Figure 3, showing
    the relationship between lambda values and RMS error for a fixed
    learning rate (alpha=0.001). Uses 100 training sets with 10
    sequences each.

    The function trains weights until convergence (delta_w < alpha),
    then plots RMS error against lambda values and saves the result.
    """
    num_sets = 100
    num_sequences = 10
    # Sutton uses 100 training sets with 10 sequences each
    training_sets = []
    reward_sets = []
    for _ in range(num_sets):
        training_set = []
        reward_set = []
        for _ in range(num_sequences):
            sequence, z = generate_sequence()
            training_set.append(sequence)
            reward_set.append(z)
        training_set = np.array(training_set)
        training_sets.append(training_set)
        reward_sets.append(reward_set)

    training_sets = np.array(training_sets)
    true_prob = np.array([1/6, 1/3, 1/2, 2/3, 5/6])
    for alpha in [0.001]:
        rms_errs = []
        lams = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1]
        for lam in lams:
            rms_err = 0
            for i in range(num_sets):
                w = np.array([1/2, 1/2, 1/2, 1/2, 1/2])
                # Initialize delta_w to enter while loop
                delta_w = np.array([1., 0., 0., 0., 0.])
                while sum(np.abs(delta_w)) > alpha:
                    delta_w = np.array([0., 0., 0., 0., 0.])
                    for j in range(num_sequences):
                        et = np.array([0., 0., 0., 0., 0.])
                        sequence = training_sets[i][j]
                        z = reward_sets[i][j]
                        for k in range(len(sequence)):
                            et = sequence[k] + lam * et
                            pt = np.dot(w, sequence[k])
                            if k == len(sequence) - 1:
                                pt_plus_1 = z
                            else:
                                pt_plus_1 = np.dot(w, sequence[k+1])
                            delta_w += alpha * (pt_plus_1 - pt) * et
                    w += delta_w
                err = true_prob - w
                rms_err += np.sqrt(np.sum(np.power(err, 2))/len(w))
            rms_err /= num_sets
            rms_errs.append(rms_err)
        fig, ax = plt.subplots()
        ax.plot(lams, rms_errs)
        fig.savefig(f'Curve_{alpha*1000}.jpeg')
        print("Done")


def fig_4_and_5():
    """
    Generate Figures 4 and 5: RMS error vs alpha and best RMS vs lambda.

    Implements TD(λ) learning to reproduce Sutton's Figures 4 and 5:
    - Figure 4: RMS error vs learning rate (alpha) for different lambda values
    - Figure 5: Best RMS error vs lambda across all alpha values

    Uses 100 training sets with 10 sequences each. Updates weights after
    each sequence (online learning) rather than waiting for convergence.
    """
    num_sets = 100
    num_sequences = 10
    # Sutton uses 100 training sets with 10 sequences each
    training_sets = []
    reward_sets = []
    for _ in range(num_sets):
        training_set = []
        reward_set = []
        for _ in range(num_sequences):
            sequence, z = generate_sequence()
            training_set.append(sequence)
            reward_set.append(z)
        training_set = np.array(training_set)
        training_sets.append(training_set)
        reward_sets.append(reward_set)

    training_sets = np.array(training_sets)
    true_prob = np.array([1/6, 1/3, 1/2, 2/3, 5/6])
    alphas = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    lams = [0, 0.3, 0.8, 1]
    rms_errs = {}
    for lam in lams:
        rms_errs[lam] = []
        for alpha in alphas:
            rms_err = 0
            for i in range(num_sets):
                w = np.array([1/2, 1/2, 1/2, 1/2, 1/2])
                for j in range(num_sequences):
                    delta_w = np.array([0., 0., 0., 0., 0.])
                    et = np.array([0., 0., 0., 0., 0.])
                    sequence = training_sets[i][j]
                    z = reward_sets[i][j]
                    for k in range(len(sequence)):
                        et = sequence[k] + lam * et
                        pt = np.dot(w, sequence[k])
                        if k == len(sequence) - 1:
                            pt_plus_1 = z
                        else:
                            pt_plus_1 = np.dot(w, sequence[k+1])
                        delta_w += alpha * (pt_plus_1 - pt) * et
                    w += delta_w
                err = true_prob - w
                rms_err += np.sqrt(np.sum(np.power(err, 2))/len(w))
            rms_err /= num_sets
            rms_errs[lam].append(rms_err)

    # Generate Figure 4: RMS error vs alpha for different lambda values
    fig, ax = plt.subplots()
    for lam in lams:
        ax.plot(alphas, rms_errs[lam], label=f'lambda = {lam}')
    ax.legend()
    fig.savefig('fig4.jpeg')
    print("Done")

    # Generate Figure 5: Best RMS error vs lambda
    best_rms_errs = []
    for lam in lams:
        best_rms_errs.append(min(rms_errs[lam]))
    fig, ax = plt.subplots()
    ax.plot(lams, best_rms_errs)
    fig.savefig('fig5.jpeg')


if __name__ == '__main__':
    fig_3()
    fig_4_and_5()
