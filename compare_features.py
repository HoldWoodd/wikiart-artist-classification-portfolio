"""
CSCC11 – Artist Classification
Per-Feature Hyperparameter Sweep
---------------------------------
For each of the 5 features in feature.py, sweeps HPs for
KNN, Random Forest, and Naïve Bayes — one feature at a time.
Produces individual tuning curves, combined plots, and a
summary table, mirroring the assignment structure.

Imports:
    feature.py        – load_dataset_artist, EXTRACTORS
    classic_models.py – reuses its get_knn_acc, get_rf_acc, get_nb_acc
                        and plot helpers
"""

import numpy as np
import matplotlib.pyplot as plt

from feature import load_dataset_artist, EXTRACTORS

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────
# 0. CONFIGURATION
# ─────────────────────────────────────────────

DATASET_DIR  = "/Users/euphony.z/Desktop/CS/CSCC11/lab1/WikiArt_sampled"
RANDOM_STATE = 42

# ─────────────────────────────────────────────
# 1. LOAD & SPLIT (on raw pixels before extraction)
# ─────────────────────────────────────────────

print("=" * 60)
print("Loading dataset …")
print("=" * 60)
X_raw, y, class_names = load_dataset_artist(DATASET_DIR)

X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
    X_raw, y, test_size=0.36, stratify=y, random_state=RANDOM_STATE
)
X_val_raw, X_test_raw, y_val, y_test = train_test_split(
    X_temp_raw, y_temp, test_size=(0.20 / 0.36), stratify=y_temp, random_state=RANDOM_STATE
)
X_trainval_raw = np.concatenate([X_train_raw, X_val_raw])
y_trainval     = np.concatenate([y_train, y_val])
print(f"\nTrain / Val / Test : {len(X_train_raw)} / {len(X_val_raw)} / {len(X_test_raw)}\n")

n      = len(X_train_raw)
sqrt_n = int(np.sqrt(n))


# ─────────────────────────────────────────────
# 2. HP SWEEP FUNCTIONS
# ─────────────────────────────────────────────

def get_knn_acc(X_train, X_val, y_train, y_val):
    """Sweep k for KNN. Scales internally."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xvl = scaler.transform(X_val)

    k_values = list(np.unique(np.concatenate([
        np.arange(1, sqrt_n, 2),
        np.logspace(np.log10(sqrt_n), np.log10(n // 2), 20)
    ]).astype(int)))

    train_accs, val_accs = [], []
    for k in k_values:
        m = KNeighborsClassifier(n_neighbors=k)
        m.fit(Xtr, y_train)
        train_accs.append(accuracy_score(y_train, m.predict(Xtr)))
        val_accs.append(accuracy_score(y_val,     m.predict(Xvl)))

    return k_values, train_accs, val_accs


def get_rf_acc(X_train, X_val, y_train, y_val):
    """Sweep min_samples_leaf for Random Forest. No scaling needed."""
    s_values = list(range(1, n // 2, 5))

    train_accs, val_accs = [], []
    for s in s_values:
        m = RandomForestClassifier(min_samples_leaf=s, random_state=RANDOM_STATE, n_jobs=-1)
        m.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, m.predict(X_train)))
        val_accs.append(accuracy_score(y_val,     m.predict(X_val)))

    return s_values, train_accs, val_accs


def get_nb_acc(X_train, X_val, y_train, y_val):
    """Sweep var_smoothing for Gaussian Naïve Bayes. Scales internally."""
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xvl = scaler.transform(X_val)

    vs_values = list(np.logspace(-11, -1, 30))

    train_accs, val_accs = [], []
    for vs in vs_values:
        m = GaussianNB(var_smoothing=vs)
        m.fit(Xtr, y_train)
        train_accs.append(accuracy_score(y_train, m.predict(Xtr)))
        val_accs.append(accuracy_score(y_val,     m.predict(Xvl)))

    return vs_values, train_accs, val_accs


# ─────────────────────────────────────────────
# 3. PLOTTING HELPERS
# ─────────────────────────────────────────────

def plot_single(x_vals, t_acc, v_acc, hyper_name, model_name, feat_name, is_log=False):
    """Individual tuning curve for one model × one feature."""
    plt.figure(figsize=(8, 5))
    plt.plot(x_vals, t_acc, '--', label="Train Accuracy")
    plt.plot(x_vals, v_acc, '-',  label="Val Accuracy", linewidth=2)
    best_idx = int(np.argmax(v_acc))
    plt.axvline(x_vals[best_idx], color='gray', linestyle=':',
                label=f"Best {hyper_name}={x_vals[best_idx]}")
    if is_log:
        plt.xscale('log')
    plt.xlabel(hyper_name)
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} – {feat_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{model_name}_{feat_name}_tuning.png".replace(" ", "_"), dpi=150)
    plt.show()


COLORS = {
    "raw_pixels": "r",
    "hog":        "g",
    "color_hist": "b",
    "gabor":      "orange",
    "lbp":        "purple",
}

def plot_combined(results_dict, hyper_name, model_name, is_log=False):
    """Combined tuning curves for one model across all features + prints table."""
    plt.figure(figsize=(10, 6))

    print(f"\n{'Feature':<14} | {'Model':<15} | {'Best ' + hyper_name:<20} | {'Train Acc':<12} | {'Val Acc'}")
    print("-" * 75)

    for feat_name, (x_vals, t_acc, v_acc) in results_dict.items():
        color    = COLORS.get(feat_name, "black")
        best_idx = int(np.argmax(v_acc))

        plt.plot(x_vals, t_acc, '--', color=color, label=f"{feat_name} Train")
        plt.plot(x_vals, v_acc, '-',  color=color, label=f"{feat_name} Val", linewidth=2)

        print(
            f"{feat_name:<14} | {model_name:<15} | "
            f"{str(x_vals[best_idx]):<20} | "
            f"{t_acc[best_idx]:<12.4f} | {v_acc[best_idx]:.4f}"
        )

    if is_log:
        plt.xscale('log')
    plt.xlabel(hyper_name)
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} – All Features")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{model_name}_combined_tuning.png".replace(" ", "_"), dpi=150)
    plt.show()


def plot_confusion_matrix(model, X_split, y_split, title: str):
    preds = model.predict(X_split)
    cm    = confusion_matrix(y_split, preds)
    disp  = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_')}.png", dpi=150)
    plt.show()


# ─────────────────────────────────────────────
# 4. EXTRACT FEATURES FOR ALL SPLITS
# ─────────────────────────────────────────────

print("=" * 60)
print("Extracting features …")
print("=" * 60)

# features_dict[feat_name] = (X_train, X_val, X_test, X_trainval)
features_dict = {}
for feat_name, fn in EXTRACTORS.items():
    print(f"  Extracting {feat_name} …")
    features_dict[feat_name] = (
        fn(X_train_raw),
        fn(X_val_raw),
        fn(X_test_raw),
        fn(X_trainval_raw),
    )

# ─────────────────────────────────────────────
# 5. SWEEP HPs PER FEATURE FOR EACH MODEL
# ─────────────────────────────────────────────

knn_res = {}   # feat_name → (k_vals, train_accs, val_accs)
rf_res  = {}
nb_res  = {}

for feat_name, (X_tr, X_vl, X_te, X_tv) in features_dict.items():

    print(f"\n{'='*60}")
    print(f"Feature: {feat_name}")
    print(f"{'='*60}")

    # KNN
    k_vals, k_t, k_v = get_knn_acc(X_tr, X_vl, y_train, y_val)
    knn_res[feat_name] = (k_vals, k_t, k_v)
    plot_single(k_vals, k_t, k_v, "k", "KNN", feat_name)

    # Random Forest
    s_vals, s_t, s_v = get_rf_acc(X_tr, X_vl, y_train, y_val)
    rf_res[feat_name] = (s_vals, s_t, s_v)
    plot_single(s_vals, s_t, s_v, "min_samples_leaf", "Random_Forest", feat_name)

    # Naïve Bayes
    vs_vals, nb_t, nb_v = get_nb_acc(X_tr, X_vl, y_train, y_val)
    nb_res[feat_name] = (vs_vals, nb_t, nb_v)
    plot_single(vs_vals, nb_t, nb_v, "var_smoothing", "Naive_Bayes", feat_name, is_log=True)


# ─────────────────────────────────────────────
# 6. COMBINED PLOTS + TABLES
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("COMBINED RESULTS")
print("=" * 60)

plot_combined(knn_res, "k",                "KNN")
plot_combined(rf_res,  "min_samples_leaf", "Random_Forest")
plot_combined(nb_res,  "var_smoothing",    "Naive_Bayes", is_log=True)


# ─────────────────────────────────────────────
# 7. RETRAIN BEST MODEL PER FEATURE ON TRAINVAL,
#    EVALUATE ON TEST, CONFUSION MATRIX
# ─────────────────────────────────────────────

print("\n" + "=" * 75)
print(f"{'Model':<16} {'Feature':<14} {'Best HP':<22} {'Train Acc':<12} {'Val Acc':<12} {'Test Acc'}")
print("-" * 75)

for feat_name, (X_tr, X_vl, X_te, X_tv) in features_dict.items():

    # ── KNN ──────────────────────────────────────────────
    k_vals, k_t, k_v = knn_res[feat_name]
    best_idx = int(np.argmax(k_v))
    best_k   = k_vals[best_idx]

    scaler = StandardScaler()
    scaler.fit(X_tv)
    best_knn = KNeighborsClassifier(n_neighbors=best_k)
    best_knn.fit(scaler.transform(X_tv), y_trainval)
    test_acc = accuracy_score(y_test, best_knn.predict(scaler.transform(X_te)))
    print(f"{'KNN':<16} {feat_name:<14} {'k=' + str(best_k):<22} {k_t[best_idx]:<12.4f} {k_v[best_idx]:<12.4f} {test_acc:.4f}")
    plot_confusion_matrix(best_knn, scaler.transform(X_te), y_test,
                          f"KNN {feat_name} Confusion Matrix")

    # ── Random Forest ─────────────────────────────────────
    s_vals, s_t, s_v = rf_res[feat_name]
    best_idx = int(np.argmax(s_v))
    best_s   = s_vals[best_idx]

    best_rf = RandomForestClassifier(min_samples_leaf=best_s, random_state=RANDOM_STATE, n_jobs=-1)
    best_rf.fit(X_tv, y_trainval)
    test_acc = accuracy_score(y_test, best_rf.predict(X_te))
    print(f"{'Random Forest':<16} {feat_name:<14} {'s=' + str(best_s):<22} {s_t[best_idx]:<12.4f} {s_v[best_idx]:<12.4f} {test_acc:.4f}")
    plot_confusion_matrix(best_rf, X_te, y_test,
                          f"Random_Forest {feat_name} Confusion Matrix")

    # ── Naïve Bayes ───────────────────────────────────────
    vs_vals, nb_t, nb_v = nb_res[feat_name]
    best_idx = int(np.argmax(nb_v))
    best_vs  = vs_vals[best_idx]

    scaler_nb = StandardScaler()
    scaler_nb.fit(X_tv)
    best_nb = GaussianNB(var_smoothing=best_vs)
    best_nb.fit(scaler_nb.transform(X_tv), y_trainval)
    test_acc = accuracy_score(y_test, best_nb.predict(scaler_nb.transform(X_te)))
    print(f"{'Naive Bayes':<16} {feat_name:<14} {'vs=' + f'{best_vs:.2e}':<22} {nb_t[best_idx]:<12.4f} {nb_v[best_idx]:<12.4f} {test_acc:.4f}")
    plot_confusion_matrix(best_nb, scaler_nb.transform(X_te), y_test,
                          f"Naive_Bayes {feat_name} Confusion Matrix")
