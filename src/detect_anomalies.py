"""
detect_anomalies.py
-------------------
Computes the anomaly threshold from normal training windows,
runs sliding-window anomaly detection on the test sensor stream,
and plots the results with Matplotlib.
"""

import os
import numpy as np
import matplotlib

# Use the non-GUI Agg backend so plots save to PNG without opening a Tkinter window
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_window_scores(model, scaler, values, window_size=20):
    """
    Slide a window of length `window_size` across `values` (step = 1)
    and compute the HMM log-likelihood for each window.

    Returns:
      window_starts: array of start indices for each window
      scores:        array of log-likelihood scores for each window
    """
    scaled = scaler.transform(values.reshape(-1, 1))
    n_points = len(scaled)

    if n_points < window_size:
        raise ValueError(
            f"Data length ({n_points}) is smaller than window_size ({window_size})."
        )

    window_starts = np.arange(0, n_points - window_size + 1)
    scores = np.zeros(len(window_starts))

    # A sliding window can start in any normal operating state, not just t=0.
    # Temporarily use uniform start probabilities so normal windows aren't penalized.
    original_startprob = model.startprob_.copy()
    model.startprob_ = np.full(model.n_components, 1.0 / model.n_components)
    try:
        for idx, start in enumerate(window_starts):
            window = scaled[start : start + window_size]
            scores[idx] = model.score(window)
    finally:
        model.startprob_ = original_startprob

    return window_starts, scores


def calculate_threshold(train_scores, n_std=3.0):
    """
    Set the anomaly threshold using the normal training log-likelihood distribution:
      threshold = mean(train_scores) - n_std * std(train_scores)

    Any test window with a log-likelihood below this threshold is flagged as anomalous.
    """
    mean_score = np.mean(train_scores)
    std_score = np.std(train_scores)
    threshold = mean_score - n_std * std_score
    return threshold, mean_score, std_score


def detect_anomalies(model, scaler, train_values, test_values, window_size=20, n_std=3.0):
    """
    Run the full anomaly detection pipeline:
      1. Score normal training windows to establish a baseline threshold.
      2. Score test windows using the sliding window.
      3. Flag windows below the threshold and map them back to time steps.
    """
    _, train_scores = compute_window_scores(model, scaler, train_values, window_size)
    threshold, mean_ll, std_ll = calculate_threshold(train_scores, n_std=n_std)

    window_starts, test_scores = compute_window_scores(model, scaler, test_values, window_size)
    anomalous_windows = test_scores < threshold

    # Map window-level flags to individual time steps using the window center
    point_anomalies = np.zeros(len(test_values), dtype=bool)
    half_win = window_size // 2
    for start, is_anom in zip(window_starts, anomalous_windows):
        if is_anom:
            center = start + half_win
            point_anomalies[center] = True

    return {
        "threshold": threshold,
        "train_mean_ll": mean_ll,
        "train_std_ll": std_ll,
        "window_starts": window_starts,
        "window_centers": window_starts + half_win,
        "test_scores": test_scores,
        "anomalous_windows": anomalous_windows,
        "point_anomalies": point_anomalies,
    }


def find_anomaly_intervals(point_anomalies):
    """
    Group consecutive True values in `point_anomalies` into (start, end) intervals.
    """
    intervals = []
    in_interval = False
    start_idx = 0

    for idx, flag in enumerate(point_anomalies):
        if flag and not in_interval:
            start_idx = idx
            in_interval = True
        elif not flag and in_interval:
            intervals.append((start_idx, idx - 1))
            in_interval = False

    if in_interval:
        intervals.append((start_idx, len(point_anomalies) - 1))

    return intervals


def plot_results(test_df, detection_result, output_path="outputs/anomaly_plot.png", show_plot=True):
    """
    Plot raw sensor readings over time with detected anomaly regions highlighted in red,
    along with the sliding-window log-likelihood and threshold below it.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    time = test_df["time"].values if "time" in test_df.columns else np.arange(len(test_df))
    sensor_values = test_df["sensor_value"].values
    point_anomalies = detection_result["point_anomalies"]
    intervals = find_anomaly_intervals(point_anomalies)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})

    # Top plot: Raw sensor readings + red highlighted anomaly regions
    ax1.plot(time, sensor_values, color="#1f77b4", linewidth=1.3, label="Sensor Reading")

    for i, (start_idx, end_idx) in enumerate(intervals):
        label = "Detected Anomaly Region" if i == 0 else None
        ax1.axvspan(time[start_idx], time[end_idx], color="red", alpha=0.28, label=label)

    ax1.scatter(
        time[point_anomalies],
        sensor_values[point_anomalies],
        color="red",
        s=14,
        zorder=3,
        label="Anomalous Points",
    )

    ax1.set_title("Machine Sensor Anomaly Detection using Gaussian HMM", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Sensor Value", fontsize=11)
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Bottom plot: Sliding-window log-likelihood vs. threshold
    centers = detection_result["window_centers"]
    scores = detection_result["test_scores"]
    threshold = detection_result["threshold"]

    ax2.plot(time[centers], scores, color="#2ca02c", linewidth=1.2, label="Window Log-Likelihood")
    ax2.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax2.set_xlabel("Time Step", fontsize=11)
    ax2.set_ylabel("Log-Likelihood", fontsize=11)
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved anomaly visualization to '{output_path}'")
