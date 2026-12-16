import os
import urllib.request
import zipfile
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.io import arff

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# загрузка набора данных
ARFF_FILE = "messidor_features.arff"

if not os.path.exists(ARFF_FILE):
    print("Файл messidor_features.arff не найден локально. Скачиваем из UCI Repository...")
    url = "https://archive.ics.uci.edu/static/public/329/diabetic+retinopathy+debrecen.zip"
    zip_path = "dr_debrecen.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(".")
    os.remove(zip_path)
    print("Загрузка завершена.\n")

raw_data, meta = arff.loadarff(ARFF_FILE)
df = pd.DataFrame(raw_data)

# целевой столбец Class в ARFF хранится в байтовом формате — переводим в int
target_col = df.columns[-1]
df[target_col] = df[target_col].apply(lambda val: int(val.decode("utf-8")) if isinstance(val, bytes) else int(val))

print(f"Загружено строк: {len(df)}, столбцов: {df.shape[1]}")
print("Распределение классов:\n", df[target_col].value_counts(), "\n")

X = df.drop(columns=[target_col]).to_numpy(dtype=float)
y = df[target_col].to_numpy(dtype=int)

# разделение на обучающую, валидационную и тестовую выборки
# делим в пропорции 70% / 15% / 15%
def manual_train_val_test_split(X_data, y_data, val_size=0.15, test_size=0.15, random_state=42):
    rng = np.random.default_rng(random_state)
    n_samples = len(X_data)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    test_count = int(n_samples * test_size)
    val_count = int(n_samples * val_size)

    test_idx = indices[:test_count]
    val_idx = indices[test_count:test_count + val_count]
    train_idx = indices[test_count + val_count:]

    return (
        X_data[train_idx], X_data[val_idx], X_data[test_idx],
        y_data[train_idx], y_data[val_idx], y_data[test_idx]
    )


X_train, X_val, X_test, y_train, y_val, y_test = manual_train_val_test_split(
    X, y, val_size=0.15, test_size=0.15, random_state=42
)
print(f"Размеры выборок -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}\n")

# масштабирование признаков (scaling)
# обучаем StandardScaler на обучающей выборке
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# обучение базовых моделей (Perceptron и MLPClassifier) и проверка на тесте
perceptron = Perceptron(max_iter=1000, random_state=42)
perceptron.fit(X_train_scaled, y_train)

perc_train_acc = accuracy_score(y_train, perceptron.predict(X_train_scaled))
perc_test_acc = accuracy_score(y_test, perceptron.predict(X_test_scaled))

mlp_base = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)
mlp_base.fit(X_train_scaled, y_train)

mlp_train_acc = accuracy_score(y_train, mlp_base.predict(X_train_scaled))
mlp_test_acc = accuracy_score(y_test, mlp_base.predict(X_test_scaled))

print("=== Базовые модели (до подбора гиперпараметров) ===")
print(f"Perceptron    | Train Accuracy: {perc_train_acc:.4f} | Test Accuracy: {perc_test_acc:.4f}")
print(f"MLPClassifier | Train Accuracy: {mlp_train_acc:.4f} | Test Accuracy: {mlp_test_acc:.4f}\n")

# эксперименты: подбор гиперпараметров по валидационной выборке ---
# эксперимент 1: коэффициент обучения (learning_rate_init)
learning_rates = [0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1]
lr_train_scores, lr_val_scores = [], []

for lr in learning_rates:
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        solver="adam",
        learning_rate_init=lr,
        alpha=0.0001,
        max_iter=1000,
        random_state=42
    )
    clf.fit(X_train_scaled, y_train)
    lr_train_scores.append(accuracy_score(y_train, clf.predict(X_train_scaled)))
    lr_val_scores.append(accuracy_score(y_val, clf.predict(X_val_scaled)))

best_lr = learning_rates[int(np.argmax(lr_val_scores))]

# эксперимент 2: параметр L2-регуляризации (alpha)
alphas = [0.0001, 0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 20.0]
alpha_train_scores, alpha_val_scores = [], []

for a in alphas:
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        solver="adam",
        learning_rate_init=best_lr,
        alpha=a,
        max_iter=1000,
        random_state=42
    )
    clf.fit(X_train_scaled, y_train)
    alpha_train_scores.append(accuracy_score(y_train, clf.predict(X_train_scaled)))
    alpha_val_scores.append(accuracy_score(y_val, clf.predict(X_val_scaled)))

best_alpha = alphas[int(np.argmax(alpha_val_scores))]

# эксперимент 3: функция оптимизации (solver: adam, sgd, lbfgs)
solvers = ["adam", "sgd", "lbfgs"]
solver_train_scores, solver_val_scores = [], []

for s in solvers:
    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        solver=s,
        learning_rate_init=best_lr,
        alpha=best_alpha,
        max_iter=1000,
        random_state=42
    )
    clf.fit(X_train_scaled, y_train)
    solver_train_scores.append(accuracy_score(y_train, clf.predict(X_train_scaled)))
    solver_val_scores.append(accuracy_score(y_val, clf.predict(X_val_scaled)))

best_solver = solvers[int(np.argmax(solver_val_scores))]

# итоговая модель с лучшими параметрами и финальная проверка на тестовой выборке
best_mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    solver=best_solver,
    learning_rate_init=best_lr,
    alpha=best_alpha,
    max_iter=1000,
    random_state=42
)
best_mlp.fit(X_train_scaled, y_train)
final_test_pred = best_mlp.predict(X_test_scaled)
final_test_acc = accuracy_score(y_test, final_test_pred)

print("=== Результаты экспериментов (по валидационной выборке) ===")
print(f"Лучший коэффициент обучения (learning_rate_init): {best_lr}")
print(f"Лучший параметр регуляризации (alpha):            {best_alpha}")
print(f"Лучший оптимизатор (solver):                      {best_solver}")
print(f"Точность лучшей модели на Validation:             {max(solver_val_scores):.4f}")
print(f"Итоговая точность лучшей модели на Test:          {final_test_acc:.4f}\n")
print("Отчёт по классификации лучшей модели (Test):")
print(classification_report(y_test, final_test_pred))

# построение графиков
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# график 1: коэффициент обучения
axes[0].semilogx(learning_rates, lr_train_scores, marker="o", label="Train Accuracy")
axes[0].semilogx(learning_rates, lr_val_scores, marker="s", label="Val Accuracy")
axes[0].axvline(best_lr, color="red", linestyle="--", label=f"Best lr = {best_lr}")
axes[0].set_title("Влияние коэффициента обучения")
axes[0].set_xlabel("learning_rate_init (лог. шкала)")
axes[0].set_ylabel("Accuracy")
axes[0].grid(True, linestyle="--", alpha=0.6)
axes[0].legend()

# график 2: регуляризация alpha
axes[1].semilogx(alphas, alpha_train_scores, marker="o", label="Train Accuracy")
axes[1].semilogx(alphas, alpha_val_scores, marker="s", label="Val Accuracy")
axes[1].axvline(best_alpha, color="red", linestyle="--", label=f"Best alpha = {best_alpha}")
axes[1].set_title("Влияние регуляризации (alpha)")
axes[1].set_xlabel("alpha (лог. шкала)")
axes[1].set_ylabel("Accuracy")
axes[1].grid(True, linestyle="--", alpha=0.6)
axes[1].legend()

# график 3: функция оптимизации
x_pos = np.arange(len(solvers))
width = 0.35
axes[2].bar(x_pos - width / 2, solver_train_scores, width, label="Train Accuracy")
axes[2].bar(x_pos + width / 2, solver_val_scores, width, label="Val Accuracy")
axes[2].set_title("Сравнение функций оптимизации (solver)")
axes[2].set_xlabel("Оптимизатор")
axes[2].set_ylabel("Accuracy")
axes[2].set_xticks(x_pos)
axes[2].set_xticklabels(solvers)
axes[2].set_ylim(0.5, 1.05)
axes[2].grid(True, axis="y", linestyle="--", alpha=0.6)
axes[2].legend()

plt.tight_layout()
plt.savefig("lab4_clustering.png", dpi=300, bbox_inches="tight")
plt.show()