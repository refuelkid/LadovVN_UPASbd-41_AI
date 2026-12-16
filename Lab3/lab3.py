import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error

# загрузка данных
CSV_FILE = "CASP.csv"

if not os.path.exists(CSV_FILE):
    print("Файл CASP.csv не найден. Скачиваем из UCI Repository...")
    url = "https://archive.ics.uci.edu/static/public/265/physicochemical+properties+of+protein+tertiary+structure.zip"
    zip_path = "casp.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(".")
    os.remove(zip_path)
    print("Загрузка завершена.\n")

df = pd.read_csv(CSV_FILE)
print(f"Загружено строк: {len(df)}, столбцов: {df.shape[1]}")
print("Столбцы:", list(df.columns))

# целевая переменная — RMSD (нулевой столбец), признаки — F1..F9
X = df.drop(columns=["RMSD"]).to_numpy(dtype=float)
y = df["RMSD"].to_numpy(dtype=float)

# разделение на обучающую и тестовую выборки
def manual_train_test_split(X_data, y_data, test_size=0.2, random_state=42):
    rng = np.random.default_rng(random_state)
    n_samples = len(X_data)
    indices = np.arange(n_samples)
    rng.shuffle(indices)

    test_count = int(n_samples * test_size)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return X_data[train_idx], X_data[test_idx], y_data[train_idx], y_data[test_idx]


X_train, X_test, y_train, y_test = manual_train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nРазмер обучающей выборки: {len(X_train)}")
print(f"Размер тестовой выборки:  {len(X_test)}\n")

# обучение линейной регрессии и проверка точности
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_train_pred = lin_reg.predict(X_train)
y_test_pred = lin_reg.predict(X_test)

train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)
test_mse = mean_squared_error(y_test, y_test_pred)

print("=== Базовая линейная регрессия ===")
print(f"Точность R^2 на обучающей выборке: {train_r2:.4f}")
print(f"Точность R^2 на тестовой выборке:  {test_r2:.4f}")
print(f"MSE на тестовой выборке:           {test_mse:.4f}\n")

# полиноминальная регрессия
degrees = [1, 2, 3, 4, 5]
poly_train_scores = []
poly_test_scores = []

print("=== Полиномиальная регрессия ===")
for d in degrees:
    poly_model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=d, include_bias=False),
        LinearRegression()
    )
    poly_model.fit(X_train, y_train)

    r2_tr = r2_score(y_train, poly_model.predict(X_train))
    r2_te = r2_score(y_test, poly_model.predict(X_test))

    poly_train_scores.append(r2_tr)
    poly_test_scores.append(r2_te)
    print(f"Степень {d}: R^2 train = {r2_tr:.4f}, R^2 test = {r2_te:.4f}")
print()

# регуляризация: подбор alpha
# берем полином 3-й степени, где уже проявляется сложность модели, и регулируем её через Ridge (L2)
best_degree = 3
alphas = np.logspace(-4, 5, 20)  # от 0.0001 до 100000
ridge_train_scores = []
ridge_test_scores = []

for alpha in alphas:
    ridge_model = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=best_degree, include_bias=False),
        Ridge(alpha=alpha)
    )
    ridge_model.fit(X_train, y_train)

    ridge_train_scores.append(r2_score(y_train, ridge_model.predict(X_train)))
    ridge_test_scores.append(r2_score(y_test, ridge_model.predict(X_test)))

best_idx = int(np.argmax(ridge_test_scores))
best_alpha = alphas[best_idx]

print("=== Регуляризация (Ridge, полином степени 3) ===")
print(f"Оптимальный коэффициент alpha: {best_alpha:.4f}")
print(f"Точность R^2 на обучающей выборке: {ridge_train_scores[best_idx]:.4f}")
print(f"Точность R^2 на тестовой выборке:  {ridge_test_scores[best_idx]:.4f}")

# построение графиков
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# график 1: Зависимость точности от степени полинома
ax1.plot(degrees, poly_train_scores, marker="o", label="Обучающая выборка (Train R²)")
ax1.plot(degrees, poly_test_scores, marker="s", label="Тестовая выборка (Test R²)")
ax1.set_title("Зависимость точности (R²) от степени полинома")
ax1.set_xlabel("Степень полинома")
ax1.set_ylabel("Коэффициент детерминации R²")
ax1.set_xticks(degrees)
# ограничение нижней границы Y на случай резкого провала R² при переобучении на 5-й степени
min_visible_r2 = max(min(poly_test_scores), -0.5)
ax1.set_ylim(min_visible_r2 - 0.05, max(poly_train_scores) + 0.05)
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend()

# график 2: Зависимость точности от коэффициента регуляризации alpha
ax2.semilogx(alphas, ridge_train_scores, marker="o", label="Обучающая выборка (Train R²)")
ax2.semilogx(alphas, ridge_test_scores, marker="s", label="Тестовая выборка (Test R²)")
ax2.axvline(best_alpha, color="red", linestyle="--", label=f"Лучший alpha = {best_alpha:.2g}")
ax2.set_title(f"Зависимость точности (R²) от alpha (Ridge, степень {best_degree})")
ax2.set_xlabel("Коэффициент регуляризации alpha (лог. шкала)")
ax2.set_ylabel("Коэффициент детерминации R²")
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend()

plt.tight_layout()
plt.show()