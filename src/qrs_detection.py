import os
import wfdb
import numpy as np
import pandas as pd
from scipy.signal import lfilter, find_peaks

DATA_PATH = "data"

RECORDS = [
    "100", "101", "102", "103", "104", "105",
    "106", "107", "108", "109", "111", "112",
    "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215",
    "217", "219", "220", "221", "222", "223",
    "228", "230", "231", "232", "233", "234"
]

VALID_SYMBOLS = {
    "N", "L", "R", "e", "j", "A", "a", "J",
    "S", "V", "E", "F", "/", "f", "Q"
}

TOLERANCE_SEC = 0.150


def pan_tompkins_qrs(signal, fs):

    # Low-pass filter
    b_lp = np.zeros(13)
    b_lp[0] = 1
    b_lp[6] = -2
    b_lp[12] = 1

    a_lp = np.array([1, -2, 1])
    lp = lfilter(b_lp, a_lp, signal) / 32.0

    # High-pass filter
    b_hp = np.zeros(33)
    b_hp[0] = -1
    b_hp[32] = 1

    a_hp = np.array([1, -1])
    filtered = lfilter(b_hp, a_hp, lp)

    # Derivative filter
    derivative = np.zeros_like(filtered)

    derivative[2:-2] = (
        -filtered[:-4]
        - 2 * filtered[1:-3]
        + 2 * filtered[3:-1]
        + filtered[4:]
    ) / 8.0

    # Squaring
    squared = derivative ** 2

    # Moving-window integration
    window_size = int(0.150 * fs)

    if window_size < 1:
        window_size = 1

    window = np.ones(window_size) / window_size
    mwi = np.convolve(squared, window, mode="same")

    # Normalization
    max_mwi = np.max(mwi)

    if max_mwi > 0:
        mwi = mwi / max_mwi

    # Initial peak detection
    refractory = int(0.200 * fs)
    peaks, _ = find_peaks(mwi, distance=refractory)

    if len(peaks) == 0:
        return np.array([], dtype=int)

    # Initial thresholds
    first_peaks = peaks[:8]

    if len(first_peaks) > 0:
        spki = np.max(mwi[first_peaks]) * 0.25
    else:
        spki = 0.0

    npki = np.mean(mwi) * 0.5
    threshold = npki + 0.25 * (spki - npki)

    detected_peaks = []

    # Adaptive thresholding
    for p in peaks:

        value = mwi[p]

        if value >= threshold:
            detected_peaks.append(p)
            spki = 0.125 * value + 0.875 * spki
        else:
            npki = 0.125 * value + 0.875 * npki

        threshold = npki + 0.25 * (spki - npki)

    # R-peak refinement
    search_r = int(0.050 * fs)
    refined_peaks = []

    for p in detected_peaks:

        left = max(0, p - search_r)
        right = min(len(filtered), p + search_r + 1)

        if right > left:
            local_signal = np.abs(filtered[left:right])
            real_peak = left + np.argmax(local_signal)
            refined_peaks.append(real_peak)

    if len(refined_peaks) == 0:
        return np.array([], dtype=int)

    return np.unique(np.array(refined_peaks, dtype=int))


def get_ground_truth(annotation):

    # Extract reference QRS annotations
    truth_peaks = []

    for sample, symbol in zip(
        annotation.sample, annotation.symbol
    ):
        if symbol in VALID_SYMBOLS:
            truth_peaks.append(sample)

    return np.array(truth_peaks, dtype=int)


def evaluate_qrs(
    detected_peaks, truth_peaks, tolerance_samples
):

    # Match detected and reference peaks
    tp = 0
    matched_truth = set()

    for detected in detected_peaks:

        if len(truth_peaks) == 0:
            continue

        differences = np.abs(truth_peaks - detected)
        index = np.argmin(differences)

        if (
            differences[index] <= tolerance_samples
            and index not in matched_truth
        ):
            tp += 1
            matched_truth.add(index)

    # Calculate FP and FN
    fn = len(truth_peaks) - tp
    fp = len(detected_peaks) - tp

    # Calculate performance metrics
    sensitivity = (
        100 * tp / (tp + fn) if tp + fn > 0 else 0.0
    )

    precision = (
        100 * tp / (tp + fp) if tp + fp > 0 else 0.0
    )

    f1 = (
        2 * sensitivity * precision
        / (sensitivity + precision)
        if sensitivity + precision > 0
        else 0.0
    )

    return tp, fp, fn, sensitivity, precision, f1


# Reconstructed execution section:
# The original main function is incomplete in the thesis PDF.

def main():

    print("MIT-BIH PAN-TOMPKINS ANALYSIS")

    results = []

    for record_name in RECORDS:

        print("Processing record:", record_name)

        record_path = os.path.join(DATA_PATH, record_name)

        record = wfdb.rdrecord(record_path)
        annotation = wfdb.rdann(record_path, "atr")

        signal = record.p_signal[:, 0]
        fs = record.fs

        detected_peaks = pan_tompkins_qrs(signal, fs)
        truth_peaks = get_ground_truth(annotation)

        tolerance_samples = int(TOLERANCE_SEC * fs)

        tp, fp, fn, sensitivity, precision, f1 = evaluate_qrs(
            detected_peaks,
            truth_peaks,
            tolerance_samples
        )

        results.append({
            "Record": record_name,
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "Sensitivity": sensitivity,
            "Precision": precision,
            "F1_Score": f1
        })

    df = pd.DataFrame(results)

    os.makedirs("results", exist_ok=True)

    df.to_csv(
        "results/qrs_detection_results.csv",
        index=False
    )

    print(df.to_string(index=False))

    total_tp = df["TP"].sum()
    total_fp = df["FP"].sum()
    total_fn = df["FN"].sum()

    sensitivity = (
        100 * total_tp / (total_tp + total_fn)
        if total_tp + total_fn > 0 else 0.0
    )

    precision = (
        100 * total_tp / (total_tp + total_fp)
        if total_tp + total_fp > 0 else 0.0
    )

    f1 = (
        2 * sensitivity * precision
        / (sensitivity + precision)
        if sensitivity + precision > 0 else 0.0
    )

    print("\nOverall Performance")
    print(f"Sensitivity: {sensitivity:.2f}%")
    print(f"Precision: {precision:.2f}%")
    print(f"F1-Score: {f1:.2f}%")


if __name__ == "__main__":
    main()
