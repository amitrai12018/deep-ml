import numpy as np


def likert_margins(chosen_ratings, rejected_ratings):
    chosen = np.asarray(chosen_ratings, dtype=float)
    rejected = np.asarray(rejected_ratings, dtype=float)
    return chosen - rejected


def margin_pair_losses(r_chosen, r_rejected, margins=None):
    r_chosen = np.asarray(r_chosen, dtype=float)
    r_rejected = np.asarray(r_rejected, dtype=float)

    if margins is None:
        margins = 0.0
    else:
        margins = np.asarray(margins, dtype=float)

    z = r_chosen - r_rejected - margins

    # -log(sigmoid(z)) = log(1 + exp(-z)), computed stably.
    return np.logaddexp(0.0, -z)


def margin_reward_loss(r_chosen, r_rejected, margins=None):
    r_chosen = np.asarray(r_chosen, dtype=float)
    r_rejected = np.asarray(r_rejected, dtype=float)

    losses = margin_pair_losses(r_chosen, r_rejected, margins)

    loss = np.mean(losses)
    accuracy = np.mean(r_chosen > r_rejected)

    return round(float(loss), 4), round(float(accuracy), 4)


def chosen_reward_grad(r_chosen, r_rejected, margins=None):
    r_chosen = np.asarray(r_chosen, dtype=float)
    r_rejected = np.asarray(r_rejected, dtype=float)

    if margins is None:
        margins = 0.0
    else:
        margins = np.asarray(margins, dtype=float)

    z = r_chosen - r_rejected - margins

    # dL/dr_chosen = -sigmoid(-z), evaluated stably.
    grad = -np.exp(-np.logaddexp(0.0, z))

    return np.round(grad, 4).astype(float)