import numpy as np


def calculate_log_loss(prediction):

    winner = prediction[prediction["Winner"] == 1]      #red u kom se nalazi stvarni pobednik trke
    winner_probability = winner["Probability"].iloc[0]  #njegova verovatnoca pobede pre trke

    return -np.log(winner_probability)


def calculate_brier_score(prediction):

    actual = prediction["Winner"]
    probabilities = prediction["Probability"]

    return np.sum((actual - probabilities) ** 2)