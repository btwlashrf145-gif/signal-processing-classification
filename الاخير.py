import openpyxl
import numpy as np
import matplotlib.pyplot as plt
import scipy.integrate as integrate
from scipy.signal import find_peaks
from statsmodels.tsa.ar_model import AutoReg
import pandas as pd

# =========================
# 1️⃣ Read Horizontal Signals
# =========================

H_file_wb = openpyxl.load_workbook("C:\\Users\\Access\\Desktop\\New folder (3)\\2- Horizontal Signals.xlsx")
H_file_ws = H_file_wb['Sheet1']

cols = list(H_file_ws.columns)
num_cols = int(H_file_ws.max_column)

# لتخزين الميزات لكل signal
features_matrix = []

# =========================
# 2️⃣ Process Each Signal
# =========================
for i in range(num_cols):
    col_range = cols[i]
    signal = []

    # تحويل العمود لإشارة
    for a in col_range:
        if isinstance(a.value, (int, float)):
            signal.append(a.value)

    signal = np.array(signal, dtype=float)

    # -------- Preprocessing --------
    signal = signal - np.mean(signal)           # إزالة DC
    max_val = np.max(np.abs(signal))
    if max_val != 0:
        signal = signal / max_val               # Normalization

    # -------- Statistical Features --------
    mean_val = np.mean(signal)
    std_val = np.std(signal)

    # -------- Morphological Features --------
    peaks, _ = find_peaks(signal)
    if len(peaks) > 0:
        max_peak = np.max(signal[peaks])
    else:
        max_peak = np.max(signal)
    auc = integrate.simpson(signal, dx=1/176)  # dx = 1/sampling rate

    # -------- Auto-Regression Features --------
    model = AutoReg(signal, lags=3, old_names=False)
    model_fit = model.fit()
    ar1 = model_fit.params[1]
    ar2 = model_fit.params[2]
    ar3 = model_fit.params[3]

    # -------- Store Features --------
    features_matrix.append([mean_val, std_val, max_peak, auc, ar1, ar2, ar3])

    # -------- Optional: plot signal + peaks --------
    plt.figure(figsize=(10,4))
    plt.plot(signal, label="Signal")
    plt.plot(peaks, signal[peaks], "x", label="Peaks")
    plt.xlabel("Sample")
    plt.ylabel("Amplitude")
    plt.title(f"Signal {i+1}")
    plt.legend()
    plt.show()

# =========================
# 3️⃣ Save Feature Matrix
# =========================
columns = ["Mean", "STD", "MaxPeak", "AUC", "AR1", "AR2", "AR3"]
df = pd.DataFrame(features_matrix, columns=columns)
df.to_excel("Feature_Matrix.xlsx", index=False)
print("Feature Matrix saved")

# =========================
# 4️⃣ Read Test Signal
# =========================
test_signal = np.loadtxt("C:\\Users\\Access\\Desktop\\New folder (3)\\3- Test Signal.txt")
test_signal = test_signal - np.mean(test_signal)
max_val = np.max(np.abs(test_signal))
if max_val != 0:
    test_signal = test_signal / max_val

# -------- Statistical Features --------
mean_val = np.mean(test_signal)
std_val = np.std(test_signal)

# -------- Morphological Features --------
peaks, _ = find_peaks(test_signal)
if len(peaks) > 0:
    max_peak = np.max(test_signal[peaks])
else:
    max_peak = np.max(test_signal)
auc = integrate.simpson(test_signal, dx=1/176)

# -------- Auto-Regression Features --------
model = AutoReg(test_signal, lags=3, old_names=False)
model_fit = model.fit()
ar1 = model_fit.params[1]
ar2 = model_fit.params[2]
ar3 = model_fit.params[3]

test_features = np.array([mean_val, std_val, max_peak, auc, ar1, ar2, ar3])

# =========================
# 5️⃣ Classification using Euclidean Distance
# =========================
distances = []
for row in features_matrix:
    train_feature = np.array(row)
    dist = np.linalg.norm(train_feature - test_features)
    distances.append(dist)

min_index = np.argmin(distances)

print("Test Signal is closest to Signal Number:", min_index + 1)
print("Euclidean Distance =", distances[min_index])