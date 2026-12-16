# -*- coding: utf-8 -*-
"""
Курсовая работа: Исследование устойчивости нейронных сетей к зашумленным данным ЭЭГ
для определения состояния глаз (EEG Eye State).

Скрипт построен на базе лабораторной работы №4 (Perceptron и MLPClassifier,
разбиение Train/Val/Test, StandardScaler, подбор гиперпараметров по валидации)
и расширен экспериментами по устойчивости к различным типам и уровням шума,
а также проверкой влияния шумовой аугментации при обучении.
"""

import os
from pathlib import Path
from contextlib import redirect_stdout
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import arff

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT = Path(__file__).resolve().parent
ARFF_FILE = ROOT / "EEG Eye State.arff"
EEG_CHANNELS = [
    "AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
    "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"
]


def load_eeg_eye_state(arff_path: str = ARFF_FILE):
    """Загружает датасет EEG Eye State из ARFF-файла и возвращает X, y, df, target_col."""
    if not os.path.exists(arff_path):
        raise FileNotFoundError(
            f"Файл '{arff_path}' не найден в текущей директории ({os.getcwd()})."
        )

    raw_data, _ = arff.loadarff(arff_path)
    df = pd.DataFrame(raw_data)

    target_col = df.columns[-1]
    # В ARFF метки классов (0 или 1) хранятся в байтовом виде b'0' / b'1'
    df[target_col] = df[target_col].apply(
        lambda val: int(val.decode("utf-8")) if isinstance(val, bytes) else int(val)
    )

    feature_cols = [c for c in df.columns if c != target_col]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy(dtype=int)
    return X, y, df, target_col


def manual_train_val_test_split(
    X_data: np.ndarray,
    y_data: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    """Разделяет выборку на Train / Val / Test (по умолчанию 70% / 15% / 15%)."""
    rng = np.random.default_rng(random_state)
    n_samples = len(X_data)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    test_count = int(n_samples * test_size)
    val_count = int(n_samples * val_size)

    test_idx = indices[:test_count]
    val_idx = indices[test_count : test_count + val_count]
    train_idx = indices[test_count + val_count :]

    return (
        X_data[train_idx], X_data[val_idx], X_data[test_idx],
        y_data[train_idx], y_data[val_idx], y_data[test_idx],
    )


def add_gaussian_noise(X_scaled: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Добавляет аддитивный белый гауссовский шум N(0, sigma^2) к стандартизированным признакам."""
    if sigma <= 0.0:
        return X_scaled.copy()
    rng = np.random.default_rng(seed)
    return X_scaled + rng.normal(loc=0.0, scale=sigma, size=X_scaled.shape)


def add_impulse_noise(
    X_scaled: np.ndarray, prob: float, spike_amp: float = 6.0, seed: int = 42
) -> np.ndarray:
    """Добавляет импульсный шум (резкие выбросы ±spike_amp) с вероятностью prob."""
    if prob <= 0.0:
        return X_scaled.copy()
    rng = np.random.default_rng(seed)
    X_noisy = X_scaled.copy()
    mask = rng.random(size=X_scaled.shape) < prob
    signs = rng.choice([-1.0, 1.0], size=X_scaled.shape)
    X_noisy[mask] += signs[mask] * spike_amp
    return X_noisy


def add_multiplicative_noise(
    X_scaled: np.ndarray, sigma: float, seed: int = 42
) -> np.ndarray:
    """Добавляет мультипликативный шум: X * (1 + N(0, sigma^2))."""
    if sigma <= 0.0:
        return X_scaled.copy()
    rng = np.random.default_rng(seed)
    factor = 1.0 + rng.normal(loc=0.0, scale=sigma, size=X_scaled.shape)
    return X_scaled * factor


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Считает основные метрики бинарной классификации."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def paired_trials(X_test, y_test, tuned, augmented):
    """Сравнение двух обученных сетей на одинаковых реализациях помех."""
    series = [
        ("Гауссов", add_gaussian_noise, [0.2, 0.5, 1, 2]),
        ("Импульсный", add_impulse_noise, [0.02, 0.05, 0.1, 0.2]),
        ("Мультипликативный", add_multiplicative_noise, [0.1, 0.25, 0.5, 1]),
    ]
    rows = []
    print("\n=== Парные испытания: средние точности (%), разность и СКО (п.п.), победы ===")
    for name, noise, levels in series:
        for level in levels:
            pairs = []
            for seed in range(5000, 5030):
                noisy = noise(X_test, level, seed=seed)
                a, b = [np.mean(model.predict(noisy) == y_test) for model in (tuned, augmented)]
                pairs.append((a, b))
                rows.append([name, level, seed, a * 100, b * 100, (b - a) * 100])
            x, t = np.array(pairs).T
            diff = t - x
            print(noise.__name__, level, *[round(j * 100, 3) for j in
                  (x.mean(), t.mean(), diff.mean(), diff.std(ddof=1))], int(sum(diff > 0)))
    pd.DataFrame(rows, columns=["Шум", "Уровень", "Seed", "Tuned (%)", "Aug (%)", "Разница (п.п.)"]).to_csv(
        ROOT / "trials.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.6f")


def chronological_test(X, y, train_count, test_count, tuned):
    """Обучение новой сети на начале записи с теми же гиперпараметрами."""
    indices = np.random.default_rng(42).permutation(len(y))
    train = set(indices[-train_count:])
    neighbors = sum(i - 1 in train or i + 1 in train for i in indices[:test_count])
    print("\nСоседей из обучения имеют", neighbors, "тестовых строк при перемешивании")
    scaler = StandardScaler()
    start = scaler.fit_transform(X[:train_count])
    end = scaler.transform(X[-test_count:])
    model = clone(tuned).fit(start, y[:train_count])
    pred = model.predict(end)
    print("Тест по времени", compute_metrics(y[-test_count:], pred))
    print(confusion_matrix(y[-test_count:], pred))


def main():
    # 1. Загрузка и первичный анализ датасета EEG Eye State
    X, y, df, target_col = load_eeg_eye_state(ARFF_FILE)
    print(f"Датасет '{ARFF_FILE}' загружен: строк = {len(df)}, столбцов = {df.shape[1]}")
    print("Распределение классов (0 — глаза открыты, 1 — глаза закрыты):")
    print(df[target_col].value_counts().sort_index())
    print(f"Доля класса 1: {y.mean():.4f} | Пропусков (NaN): {int(df.isna().sum().sum())}\n")

    # 2. Разделение на Train / Val / Test (70% / 15% / 15%) и масштабирование
    X_train, X_val, X_test, y_train, y_val, y_test = manual_train_val_test_split(
        X, y, val_size=0.15, test_size=0.15, random_state=42
    )
    print(f"Размеры выборок -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}\n")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    # 3. Базовые модели на чистых данных (Perceptron и MLPClassifier)
    perceptron = Perceptron(max_iter=1000, random_state=42)
    perceptron.fit(X_train_sc, y_train)

    mlp_base = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=600,
        random_state=42,
    )
    mlp_base.fit(X_train_sc, y_train)

    perc_clean_test = compute_metrics(y_test, perceptron.predict(X_test_sc))
    base_clean_test = compute_metrics(y_test, mlp_base.predict(X_test_sc))

    print("=== Базовые модели на чистых данных (Test) ===")
    print(
        f"Perceptron     | Acc: {perc_clean_test['accuracy']:.4f} | "
        f"Prec: {perc_clean_test['precision']:.4f} | Rec: {perc_clean_test['recall']:.4f} | "
        f"F1: {perc_clean_test['f1']:.4f}"
    )
    print(
        f"MLP (64, 32)   | Acc: {base_clean_test['accuracy']:.4f} | "
        f"Prec: {base_clean_test['precision']:.4f} | Rec: {base_clean_test['recall']:.4f} | "
        f"F1: {base_clean_test['f1']:.4f}\n"
    )

    # 4. Подбор гиперпараметров MLP по валидационной выборке (как в lab4.py)
    learning_rates = [0.0005, 0.001, 0.005, 0.01, 0.05]
    lr_train_scores, lr_val_scores = [], []
    for lr in learning_rates:
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            solver="adam",
            learning_rate_init=lr,
            alpha=0.001,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        clf.fit(X_train_sc, y_train)
        lr_train_scores.append(accuracy_score(y_train, clf.predict(X_train_sc)))
        lr_val_scores.append(accuracy_score(y_val, clf.predict(X_val_sc)))

    best_lr = learning_rates[int(np.argmax(lr_val_scores))]

    alphas = [0.0001, 0.001, 0.01, 0.1, 1.0, 5.0]
    alpha_train_scores, alpha_val_scores = [], []
    for a in alphas:
        clf = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            solver="adam",
            learning_rate_init=best_lr,
            alpha=a,
            max_iter=600,
            early_stopping=True,
            n_iter_no_change=15,
            random_state=42,
        )
        clf.fit(X_train_sc, y_train)
        alpha_train_scores.append(accuracy_score(y_train, clf.predict(X_train_sc)))
        alpha_val_scores.append(accuracy_score(y_val, clf.predict(X_val_sc)))

    best_alpha = alphas[int(np.argmax(alpha_val_scores))]

    # Настроенный MLP и вариант с усиленной регуляризацией (для сравнения устойчивости)
    mlp_tuned = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        solver="adam",
        learning_rate_init=best_lr,
        alpha=best_alpha,
        max_iter=600,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42,
    )
    mlp_tuned.fit(X_train_sc, y_train)

    mlp_reg = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        solver="adam",
        learning_rate_init=best_lr,
        alpha=max(best_alpha, 1.0),
        max_iter=600,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42,
    )
    mlp_reg.fit(X_train_sc, y_train)

    # Модель, обученная с шумовой аугментацией (Gaussian noise sigma=0.3 на Train)
    aug_sigma = 0.3
    X_train_aug = np.vstack([
        X_train_sc,
        add_gaussian_noise(X_train_sc, sigma=aug_sigma, seed=101),
        add_gaussian_noise(X_train_sc, sigma=aug_sigma, seed=202),
    ])
    y_train_aug = np.concatenate([y_train, y_train, y_train])
    mlp_aug = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        solver="adam",
        learning_rate_init=best_lr,
        alpha=best_alpha,
        max_iter=600,
        early_stopping=True,
        n_iter_no_change=15,
        random_state=42,
    )
    mlp_aug.fit(X_train_aug, y_train_aug)

    tuned_clean_test = compute_metrics(y_test, mlp_tuned.predict(X_test_sc))
    reg_clean_test = compute_metrics(y_test, mlp_reg.predict(X_test_sc))
    aug_clean_test = compute_metrics(y_test, mlp_aug.predict(X_test_sc))

    print("=== Подбор гиперпараметров и модели на чистых данных (Test) ===")
    print(f"Лучший learning_rate_init: {best_lr} | Лучший alpha: {best_alpha}")
    print(
        f"MLP Tuned (128,64,32)  | Acc: {tuned_clean_test['accuracy']:.4f} | "
        f"F1: {tuned_clean_test['f1']:.4f}"
    )
    print(
        f"MLP Strong L2 (a={max(best_alpha, 1.0)}) | Acc: {reg_clean_test['accuracy']:.4f} | "
        f"F1: {reg_clean_test['f1']:.4f}"
    )
    print(
        f"MLP Noise-Aug (s={aug_sigma})  | Acc: {aug_clean_test['accuracy']:.4f} | "
        f"F1: {aug_clean_test['f1']:.4f}\n"
    )
    print("Отчет по классификации лучшей модели MLP Tuned на чистом тесте:")
    print(classification_report(y_test, mlp_tuned.predict(X_test_sc), digits=4))
    print("Матрица ошибок MLP Tuned (чистый тест):")
    print(confusion_matrix(y_test, mlp_tuned.predict(X_test_sc)), "\n")

    models = {
        "Perceptron": perceptron,
        "MLP Base (64,32)": mlp_base,
        "MLP Tuned": mlp_tuned,
        "MLP Strong L2": mlp_reg,
        "MLP Noise-Aug": mlp_aug,
    }

    # 5. Эксперимент А: Гауссов шум (sigma от 0.0 до 2.0)
    sigmas = [0.0, 0.2, 0.5, 1.0, 1.5, 2.0]
    gauss_results = {name: {"acc": [], "f1": []} for name in models}

    print("=== Эксперимент 1: Устойчивость к гауссову шуму (Accuracy / F1 на Test) ===")
    for idx, s in enumerate(sigmas):
        X_noisy = add_gaussian_noise(X_test_sc, sigma=s, seed=1000 + idx)
        row_parts = [f"sigma={s:4.1f}"]
        for name, model in models.items():
            m = compute_metrics(y_test, model.predict(X_noisy))
            gauss_results[name]["acc"].append(m["accuracy"])
            gauss_results[name]["f1"].append(m["f1"])
            row_parts.append(f"{name}: {m['accuracy']:.4f} ({m['f1']:.4f})")
        print(" | ".join(row_parts))
    print()

    # 6. Эксперимент Б: Импульсный шум / выбросы (prob от 0.0 до 0.20, амплитуда ±6 СКО)
    impulse_probs = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
    impulse_results = {name: {"acc": [], "f1": []} for name in models}

    print("=== Эксперимент 2: Устойчивость к импульсному шуму (±6 СКО, Accuracy на Test) ===")
    for idx, p in enumerate(impulse_probs):
        X_noisy = add_impulse_noise(X_test_sc, prob=p, spike_amp=6.0, seed=2000 + idx)
        row_parts = [f"p={p:4.2f}"]
        for name, model in models.items():
            m = compute_metrics(y_test, model.predict(X_noisy))
            impulse_results[name]["acc"].append(m["accuracy"])
            impulse_results[name]["f1"].append(m["f1"])
            row_parts.append(f"{name}: {m['accuracy']:.4f}")
        print(" | ".join(row_parts))
    print()

    # 7. Эксперимент В: Мультипликативный шум (sigma от 0.0 до 1.0)
    mult_sigmas = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    mult_results = {name: {"acc": [], "f1": []} for name in models}

    print("=== Эксперимент 3: Устойчивость к мультипликативному шуму (Accuracy на Test) ===")
    for idx, ms in enumerate(mult_sigmas):
        X_noisy = add_multiplicative_noise(X_test_sc, sigma=ms, seed=3000 + idx)
        row_parts = [f"mult_s={ms:4.2f}"]
        for name, model in models.items():
            m = compute_metrics(y_test, model.predict(X_noisy))
            mult_results[name]["acc"].append(m["accuracy"])
            mult_results[name]["f1"].append(m["f1"])
            row_parts.append(f"{name}: {m['accuracy']:.4f}")
        print(" | ".join(row_parts))
    print()

    print("Смены состояния:", np.count_nonzero(np.diff(y)))
    for part in (y_train, y_val, y_test):
        print("Число строк по классам:", np.bincount(part))
    print("Матрица ошибок Noise-Aug:")
    print(confusion_matrix(y_test, mlp_aug.predict(X_test_sc)))
    paired_trials(X_test_sc, y_test, mlp_tuned, mlp_aug)
    chronological_test(X, y, len(y_train), len(y_test), mlp_tuned)

    # 8. Построение графиков для курсовой работы
    # График 1: Подбор гиперпараметров (lr, alpha) и сравнение на чистом тесте
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    axes[0].semilogx(learning_rates, lr_train_scores, marker="o", label="Train Accuracy")
    axes[0].semilogx(learning_rates, lr_val_scores, marker="s", label="Val Accuracy")
    axes[0].axvline(best_lr, color="red", linestyle="--", label=f"Best lr={best_lr}")
    axes[0].set_title("Влияние learning_rate_init")
    axes[0].set_xlabel("learning_rate_init (лог. шкала)")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    axes[1].semilogx(alphas, alpha_train_scores, marker="o", label="Train Accuracy")
    axes[1].semilogx(alphas, alpha_val_scores, marker="s", label="Val Accuracy")
    axes[1].axvline(best_alpha, color="red", linestyle="--", label=f"Best alpha={best_alpha}")
    axes[1].set_title("Влияние L2-регуляризации (alpha)")
    axes[1].set_xlabel("alpha (лог. шкала)")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend()

    model_names_clean = list(models.keys())
    clean_accs = [compute_metrics(y_test, models[m].predict(X_test_sc))["accuracy"] for m in model_names_clean]
    bars = axes[2].bar(range(len(model_names_clean)), clean_accs, width=0.55)
    axes[2].set_title("Точность моделей на чистом тесте")
    axes[2].set_ylabel("Test Accuracy")
    axes[2].set_xticks(range(len(model_names_clean)))
    axes[2].set_xticklabels(model_names_clean, rotation=20, ha="right")
    axes[2].set_ylim(0.45, 1.0)
    axes[2].grid(True, axis="y", linestyle="--", alpha=0.6)
    for bar, val in zip(bars, clean_accs):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(ROOT / "eeg_hyperparams_and_clean.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    # График 2: Устойчивость к трем типам шума
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5))

    for name in models:
        axes[0].plot(sigmas, gauss_results[name]["acc"], marker="o", label=name)
    axes[0].set_title("Гауссов шум (AWGN)")
    axes[0].set_xlabel("Стандартное отклонение шума sigma")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_ylim(0.4, 1.0)
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend(fontsize=8.5)

    for name in models:
        axes[1].plot(impulse_probs, impulse_results[name]["acc"], marker="s", label=name)
    axes[1].set_title("Импульсный шум (±6 СКО)")
    axes[1].set_xlabel("Вероятность выброса p")
    axes[1].set_ylabel("Test Accuracy")
    axes[1].set_ylim(0.4, 1.0)
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].legend(fontsize=8.5)

    for name in models:
        axes[2].plot(mult_sigmas, mult_results[name]["acc"], marker="^", label=name)
    axes[2].set_title("Мультипликативный шум")
    axes[2].set_xlabel("Уровень шума sigma")
    axes[2].set_ylabel("Test Accuracy")
    axes[2].set_ylim(0.4, 1.0)
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(ROOT / "eeg_noise_robustness_comparison.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    print("Графики сохранены: 'eeg_hyperparams_and_clean.png' и 'eeg_noise_robustness_comparison.png'")


if __name__ == "__main__":
    print("Выполняются обучение и испытания. Результаты будут сохранены рядом с kurs.py.")
    with threadpool_limits(limits=1), (ROOT / "results.txt").open("w", encoding="utf-8") as report:
        with redirect_stdout(report):
            main()
    print((ROOT / "results.txt").read_text(encoding="utf-8"))
    print("Расчёт завершён. Папка результатов:", ROOT)
