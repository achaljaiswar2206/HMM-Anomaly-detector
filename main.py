"""
main.py
-------
Entry point for the HMM Anomaly Detector project.
Runs the complete pipeline:
  1. Load or generate normal training and test sensor datasets.
  2. Train Gaussian HMMs with 2, 3, and 4 hidden states and select the best one.
  3. Compute the anomaly threshold from normal training log-likelihoods.
  4. Detect anomalies in the test dataset using a sliding window.
  5. Save and display the Matplotlib visualization.
  6. Print a clear summary of detected anomalies.
"""

import os
import sys

# Verify required packages are installed before running
REQUIRED_PACKAGES = ["numpy", "pandas", "matplotlib", "sklearn", "hmmlearn"]
missing = []
for pkg in REQUIRED_PACKAGES:
    try:
        __import__(pkg)
    except ImportError:
        missing.append("scikit-learn" if pkg == "sklearn" else pkg)

if missing:
    print("Error: Missing required packages:", ", ".join(missing))
    print("Please install them using: pip install -r requirements.txt")
    sys.exit(1)

from src.generate_data import load_or_generate_data
from src.train_model import train_and_select_model
from src.detect_anomalies import (
    detect_anomalies,
    find_anomaly_intervals,
    plot_results,
)


def main():
    SEED = 42
    WINDOW_SIZE = 20
    N_STD = 3.0
    DATA_DIR = "data"
    OUTPUT_PATH = os.path.join("outputs", "anomaly_plot.png")

    print("=" * 55)
    print("   HMM Machine Sensor Anomaly Detector")
    print("=" * 55)

    # 1. Load or generate datasets
    train_df, test_df = load_or_generate_data(data_dir=DATA_DIR, seed=SEED)
    train_values = train_df["sensor_value"].values
    test_values = test_df["sensor_value"].values
    print(f"Training samples: {len(train_values)} | Test samples: {len(test_values)}")

    # 2 & 3. Train HMMs and select the best number of hidden states
    best_model, scaler, _ = train_and_select_model(
        train_values,
        state_candidates=(2, 3, 4),
        seed=SEED,
    )

    # 4 & 5. Calculate threshold and detect anomalies with a sliding window
    print(f"\nRunning sliding-window detection (window_size={WINDOW_SIZE}, threshold=mean - {N_STD}*std)...")
    result = detect_anomalies(
        best_model,
        scaler,
        train_values,
        test_values,
        window_size=WINDOW_SIZE,
        n_std=N_STD,
    )

    # 6. Save the visualization as a PNG image
    plot_results(test_df, result, output_path=OUTPUT_PATH, show_plot=False)

    # 7. Print summary of detected anomalies
    point_anomalies = result["point_anomalies"]
    intervals = find_anomaly_intervals(point_anomalies)
    n_anomalies = int(point_anomalies.sum())
    pct_anomalies = (n_anomalies / len(test_values)) * 100

    print("\n--- Anomaly Detection Summary ---")
    print(f"Normal window log-likelihood : {result['train_mean_ll']:.2f} +/- {result['train_std_ll']:.2f}")
    print(f"Anomaly threshold            : {result['threshold']:.2f}")
    print(f"Total test points            : {len(test_values)}")
    print(f"Detected anomalous points    : {n_anomalies} ({pct_anomalies:.1f}%)")
    print(f"Detected anomaly intervals   : {len(intervals)}")
    for idx, (start, end) in enumerate(intervals, start=1):
        print(f"  Region {idx}: time steps {start} to {end} (length {end - start + 1})")

    if "true_label" in test_df.columns:
        true_labels = test_df["true_label"].values.astype(bool)
        overlap = int((point_anomalies & true_labels).sum())
        total_true = int(true_labels.sum())
        print(f"True anomaly overlap         : {overlap}/{total_true} true anomalous points covered")

    print("=" * 55)


if __name__ == "__main__":
    main()
