import os
import wfdb
import numpy as np
import pandas as pd

# Settings
DATA_FOLDER = "data"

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

# Valid heartbeat labels
VALID_SYMBOLS = {
    "N", "L", "R", "e", "j", "A", "a", "J",
    "S", "V", "E", "F", "/", "f", "Q"
}


# Convert MIT-BIH labels to two classes
def convert_label(symbol):

    if symbol == "N":
        return "Normal"

    elif symbol in VALID_SYMBOLS:
        return "Arrhythmia"

    return None


# Extract features from one heartbeat
def extract_beat_features(
    signal, r_index, rr_before, rr_after, fs
):

    # Beat window: 200 ms before and 400 ms after R
    left = int(0.20 * fs)
    right = int(0.40 * fs)

    start = max(0, r_index - left)
    end = min(len(signal), r_index + right)

    beat = signal[start:end]

    if len(beat) < 10:
        return None

    # Statistical features
    beat_mean = np.mean(beat)
    beat_std = np.std(beat)
    beat_min = np.min(beat)
    beat_max = np.max(beat)

    peak_to_peak = beat_max - beat_min

    # Energy
    energy = np.sum(beat ** 2)

    # Root mean square
    rms = np.sqrt(np.mean(beat ** 2))

    # RR ratio
    if rr_before > 0:
        rr_ratio = rr_after / rr_before
    else:
        rr_ratio = 0

    # Approximate QRS width
    threshold = 0.5 * peak_to_peak
    center = r_index - start

    qrs_left = center
    qrs_right = center

    while qrs_left > 0:

        if abs(beat[qrs_left] - beat[center]) < threshold:
            qrs_left -= 1
        else:
            break

    while qrs_right < len(beat) - 1:

        if abs(beat[qrs_right] - beat[center]) < threshold:
            qrs_right += 1
        else:
            break

    qrs_width = (qrs_right - qrs_left) / fs

    return {
        "Pre_RR": rr_before / fs,
        "Post_RR": rr_after / fs,
        "RR_Ratio": rr_ratio,
        "Beat_Mean": beat_mean,
        "Beat_Std": beat_std,
        "Beat_Min": beat_min,
        "Beat_Max": beat_max,
        "Peak_to_Peak": peak_to_peak,
        "Energy": energy,
        "RMS": rms,
        "QRS_Width": qrs_width
    }


def main():

    all_features = []

    print("MIT-BIH FEATURE EXTRACTION")

    # Process all records
    for record_name in RECORDS:

        print(f"\nProcessing record: {record_name}")

        try:

            # Read ECG and reference annotations
            record_path = os.path.join(
                DATA_FOLDER, record_name
            )

            record = wfdb.rdrecord(record_path)
            annotation = wfdb.rdann(record_path, "atr")

            fs = int(record.fs)

            # Select MLII whenever available
            if "MLII" in record.sig_name:
                lead_idx = record.sig_name.index("MLII")
            else:
                lead_idx = 0

            signal = record.p_signal[:, lead_idx].astype(float)

            # Extract valid heartbeat annotations
            samples = []
            symbols = []

            for sample, symbol in zip(
                annotation.sample, annotation.symbol
            ):

                if symbol in VALID_SYMBOLS:

                    label = convert_label(symbol)

                    if label is not None:
                        samples.append(sample)
                        symbols.append(symbol)

            samples = np.array(samples, dtype=int)

            # Extract heartbeat features
            record_count = 0

            for i in range(1, len(samples) - 1):

                r_index = samples[i]

                rr_before = samples[i] - samples[i - 1]
                rr_after = samples[i + 1] - samples[i]

                features = extract_beat_features(
                    signal,
                    r_index,
                    rr_before,
                    rr_after,
                    fs
                )

                if features is None:
                    continue

                features["Record"] = record_name
                features["Beat_Index"] = i
                features["Symbol"] = symbols[i]
                features["Class"] = convert_label(symbols[i])

                all_features.append(features)

                record_count += 1

            print("Extracted beats:", record_count)

        except Exception as e:

            print(f"ERROR in record {record_name}:", e)

    # Create DataFrame
    df = pd.DataFrame(all_features)

    # Added output section for the GitHub version
    if df.empty:
        raise RuntimeError("No heartbeat features were extracted.")

    os.makedirs("results", exist_ok=True)

    df.to_csv(
        "results/ecg_features.csv",
        index=False
    )

    print("\nFEATURE EXTRACTION SUMMARY")
    print("Total heartbeat samples:", len(df))

    print("\nClass distribution:")
    print(df["Class"].value_counts())

    print("\nFeatures saved to results/ecg_features.csv")


if __name__ == "__main__":
    main()
