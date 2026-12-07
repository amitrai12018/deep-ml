import numpy as np


def trajectory_log_prob(p0, P, pi, states, actions):
    if len(states) != len(actions) + 1:
        raise ValueError("Invalid trajectory")

    pi = np.asarray(pi)
    P = np.asarray(P)
    states = np.asarray(states, dtype=int)
    actions = np.asarray(actions, dtype=int)

    start = p0[states[0]]
    v = pi[states[:-1], actions]
    v2 = P[states[:-1], actions, states[1:]]

    if start == 0 or np.any(v == 0) or np.any(v2 == 0):
        return float("-inf")

    val = np.log(start) + np.sum(np.log(v)) + np.sum(np.log(v2))

    return round(float(val), 4)


def trajectory_prob(p0, P, pi, states, actions):
    if len(states) != len(actions) + 1:
        raise ValueError("Invalid trajectory")

    pi = np.asarray(pi)
    P = np.asarray(P)
    states = np.asarray(states, dtype=int)
    actions = np.asarray(actions, dtype=int)

    prod = p0[states[0]] * np.prod(
        pi[states[:-1], actions] *
        P[states[:-1], actions, states[1:]]
    )

    return round(float(prod), 6)


def log_policy_ratio(pi_a, pi_b, states, actions):
    if len(states) != len(actions) + 1:
        raise ValueError("Invalid trajectory")

    pi_a = np.asarray(pi_a)
    pi_b = np.asarray(pi_b)
    states = np.asarray(states, dtype=int)
    actions = np.asarray(actions, dtype=int)

    v = np.sum(
        np.log(pi_a[states[:-1], actions]) -
        np.log(pi_b[states[:-1], actions])
    )

    return round(float(v), 4)