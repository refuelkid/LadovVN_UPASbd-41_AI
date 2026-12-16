import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (необходимо для активации 3D-проекции)

# 1. Генерация данных (> 400 строк) с использованием np.linspace и сохранение в CSV
# Берём сетку 25x25 = 625 точек (> 400 строк) на диапазоне [-5, 5] для x1 и x2
x1_grid, x2_grid = np.meshgrid(
    np.linspace(-5, 5, 25),
    np.linspace(-5, 5, 25)
)

x1_vals = x1_grid.ravel()
x2_vals = x2_grid.ravel()
y_vals = np.cos(x1_vals) / (1.0 + np.exp(-2.0 * x2_vals))

df_generated = pd.DataFrame({
    "x1": x1_vals,
    "x2": x2_vals,
    "y": y_vals
})

input_csv = "variant_17_data.csv"
df_generated.to_csv(input_csv, index=False)
print(f"Файл '{input_csv}' успешно создан. Количество строк: {len(df_generated)}\n")

# 2. Открытие файла через pandas и построение графиков y(x1) и y(x2) с точками
df = pd.read_csv(input_csv)

# Выбираем ближайшие к 0 значения x1 и x2 для наглядных срезов (констант)
x2_const = df["x2"].iloc[(df["x2"] - 0.0).abs().argsort().iloc[0]]
x1_const = df["x1"].iloc[(df["x1"] - 0.0).abs().argsort().iloc[0]]

slice_x1 = df[np.isclose(df["x2"], x2_const)].sort_values("x1")
slice_x2 = df[np.isclose(df["x1"], x1_const)].sort_values("x2")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

# График y(x1) при x2 = const
ax1.plot(
    slice_x1["x1"],
    slice_x1["y"],
    marker="o",
    linestyle="-",
    markersize=5,
    color="tab:blue",
    label=f"x2 = {x2_const:.2f}"
)
ax1.set_title("Зависимость y(x1) при x2 = const")
ax1.set_xlabel("x1")
ax1.set_ylabel("y")
ax1.grid(True, linestyle="--", alpha=0.6)
ax1.legend()

# График y(x2) при x1 = const
ax2.plot(
    slice_x2["x2"],
    slice_x2["y"],
    marker="o",
    linestyle="-",
    markersize=5,
    color="tab:orange",
    label=f"x1 = {x1_const:.2f}"
)
ax2.set_title("Зависимость y(x2) при x1 = const")
ax2.set_xlabel("x2")
ax2.set_ylabel("y")
ax2.grid(True, linestyle="--", alpha=0.6)
ax2.legend()

plt.tight_layout()
# Открываем первое окно без блокировки выполнения, чтобы 3D-график открылся в отдельном окне
plt.show(block=False)

# 3. Вывод среднего, минимального и максимального значений для каждого столбца
mean_x1 = df["x1"].mean()
mean_x2 = df["x2"].mean()

print("Статистика по столбцам:")
for col in ["x1", "x2", "y"]:
    print(
        f"Столбец {col:2s} | "
        f"Среднее: {df[col].mean():10.4f} | "
        f"Мин: {df[col].min():10.4f} | "
        f"Макс: {df[col].max():10.4f}"
    )
print()

# 4. Фильтрация строк: (x1 < среднее x1) ИЛИ (x2 < среднее x2) и сохранение в новый CSV
filtered_df = df[(df["x1"] < mean_x1) | (df["x2"] < mean_x2)]
filtered_csv = "variant_17_filtered.csv"
filtered_df.to_csv(filtered_csv, index=False)
print(
    f"Отфильтрованные строки сохранены в '{filtered_csv}'. "
    f"Отобрано строк: {len(filtered_df)} из {len(df)}"
)

# 5. Построение 3D-графика y(x1, x2) в отдельном окне с использованием mplot3d
fig_3d = plt.figure("3D график функции y(x1, x2) — Вариант 17", figsize=(9, 7))
ax_3d = fig_3d.add_subplot(111, projection="3d")

# Восстанавливаем матрицу значений y для построения поверхности
unique_x1 = np.sort(df["x1"].unique())
unique_x2 = np.sort(df["x2"].unique())
X1_plot, X2_plot = np.meshgrid(unique_x1, unique_x2)
Y_plot = (
    df.pivot(index="x2", columns="x1", values="y")
    .reindex(index=unique_x2, columns=unique_x1)
    .to_numpy()
)

surf = ax_3d.plot_surface(X1_plot, X2_plot, Y_plot, cmap="viridis", edgecolor="none", alpha=0.9)
ax_3d.set_title("3D график y(x1, x2) = cos(x1) / (1 + exp(-2*x2))")
ax_3d.set_xlabel("x1")
ax_3d.set_ylabel("x2")
ax_3d.set_zlabel("y")
fig_3d.colorbar(surf, ax=ax_3d, shrink=0.6, aspect=12, label="y")

plt.show()