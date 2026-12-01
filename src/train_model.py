"""
train_model.py
--------------
Trains Gaussian Hidden Markov Models (HMM) on normal sensor data
and selects the best number of hidden states (e.g., 2, 3, or 4).
"""

import numpy as np
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM


def count_hmm_parameters(n_states, n_features=1):
    """
    Count the number of free parameters in a GaussianHMM with diagonal covariance:
      - Initial state probabilities: n_states - 1
      - Transition matrix:           n_states * (n_states - 1)
      - Means:                       n_states * n_features
      - Diagonal variances:          n_states * n_features
    """
    init_params = n_states - 1
    trans_params = n_states * (n_states - 1)
    mean_params = n_states * n_features
    var_params = n_states * n_features
    return init_params + trans_params + mean_params + var_params


def train_and_select_model(train_values, state_candidates=(2, 3, 4), seed=42):
    """
    Train a GaussianHMM for each candidate state count, compare their
    log-likelihood and BIC scores, and return the best model and scaler.

    Note:
      Log-likelihood always tends to increase as more states are added.
      BIC (Bayesian Information Criterion) balances high log-likelihood
      against model complexity (lower BIC is better).
    """
    # Scale the 1D sensor values to mean=0, std=1 for stable HMM training
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(train_values.reshape(-1, 1))
    n_samples = len(scaled_train)

    results = []
    best_model = None
    best_bic = float("inf")
    best_n_states = None

    print("\n--- Model Selection (Gaussian HMM) ---")
    print(f"{'States':<8} {'Log-Likelihood':<18} {'BIC (lower=better)':<20}")
    print("-" * 48)

    for n_states in state_candidates:
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            min_covar=0.05,
            n_iter=200,
            random_state=seed,
        )
        model.fit(scaled_train)

        log_likelihood = model.score(scaled_train)
        n_params = count_hmm_parameters(n_states, n_features=1)
        bic = -2 * log_likelihood + n_params * np.log(n_samples)

        results.append({
            "n_states": n_states,
            "log_likelihood": log_likelihood,
            "bic": bic,
            "model": model,
        })

        print(f"{n_states:<8} {log_likelihood:<18.2f} {bic:<20.2f}")

        if bic < best_bic:
            best_bic = bic
            best_model = model
            best_n_states = n_states

    print("-" * 48)
    print(f"Selected best model: {best_n_states} hidden states (lowest BIC = {best_bic:.2f})")

    return best_model, scaler, results
