"""
generate_data.py
----------------
Generates simulated machine sensor datasets for training (normal behavior only)
and testing (normal behavior + injected anomalies), and saves them as CSV files.
"""

import os
import numpy as np
import pandas as pd


def simulate_normal_sensor(n_steps=1200, seed=42):
    """
    Simulate normal machine sensor readings using a 3-state Markov process:
      - State 0 (Idle / Low load):   mean = 20.0, std = 0.8
      - State 1 (Normal operation):  mean = 50.0, std = 1.5
      - State 2 (Peak load):         mean = 75.0, std = 1.2
    """
    rng = np.random.default_rng(seed)

    # Transition matrix: machine stays in its current state most of the time
    transition_matrix = np.array([
        [0.92, 0.08, 0.00],
        [0.05, 0.90, 0.05],
        [0.00, 0.08, 0.92],
    ])

    state_means = [20.0, 50.0, 75.0]
    state_stds = [0.8, 1.5, 1.2]

    values = np.zeros(n_steps)
    current_state = 0

    for t in range(n_steps):
        values[t] = rng.normal(state_means[current_state], state_stds[current_state])
        current_state = rng.choice([0, 1, 2], p=transition_matrix[current_state])

    return values


def generate_datasets(data_dir="data", seed=42):
    """
    Create training and test CSV files in `data_dir`.
    Returns (train_path, test_path).
    """
    os.makedirs(data_dir, exist_ok=True)
    train_path = os.path.join(data_dir, "train_normal.csv")
    test_path = os.path.join(data_dir, "test_sensor.csv")

    # 1. Training data: purely normal sensor behavior
    train_values = simulate_normal_sensor(n_steps=1200, seed=seed)
    train_df = pd.DataFrame({
        "time": np.arange(len(train_values)),
        "sensor_value": np.round(train_values, 3),
    })
    train_df.to_csv(train_path, index=False)

    # 2. Test data: normal behavior + 3 clear abnormal regions
    rng = np.random.default_rng(seed + 100)
    test_values = simulate_normal_sensor(n_steps=600, seed=seed + 1)
    true_labels = np.zeros(600, dtype=int)

    # Anomaly 1: Sudden high-vibration spike (steps 140 to 175)
    test_values[140:175] = rng.normal(loc=110.0, scale=4.0, size=35)
    true_labels[140:175] = 1

    # Anomaly 2: Sensor drop / stuck near zero (steps 310 to 345)
    test_values[310:345] = rng.normal(loc=4.0, scale=0.5, size=35)
    true_labels[310:345] = 1

    # Anomaly 3: Erratic high-variance oscillation (steps 460 to 500)
    test_values[460:500] = rng.uniform(low=5.0, high=98.0, size=40)
    true_labels[460:500] = 1

    test_df = pd.DataFrame({
        "time": np.arange(len(test_values)),
        "sensor_value": np.round(test_values, 3),
        "true_label": true_labels,
    })
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


def load_or_generate_data(data_dir="data", seed=42):
    """
    Load existing CSV datasets if both exist; otherwise generate them first.
    Returns (train_df, test_df).
    """
    train_path = os.path.join(data_dir, "train_normal.csv")
    test_path = os.path.join(data_dir, "test_sensor.csv")

    if os.path.exists(train_path) and os.path.exists(test_path):
        print(f"Found existing datasets in '{data_dir}/'. Loading...")
    else:
        print(f"Datasets not found in '{data_dir}/'. Generating simulated sensor data...")
        train_path, test_path = generate_datasets(data_dir=data_dir, seed=seed)
        print(f"Saved training data to '{train_path}'")
        print(f"Saved test data to '{test_path}'")

    try:
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
    except Exception as exc:
        raise RuntimeError(f"Failed to read dataset CSV files: {exc}") from exc

    if "sensor_value" not in train_df.columns or "sensor_value" not in test_df.columns:
        raise ValueError("Both CSV files must contain a 'sensor_value' column.")

    return train_df, test_df
