import glob
import os
import urllib.request
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

# загрузка данных
csv_files = sorted(
    f for f in glob.glob("*.csv")
    if not f.startswith("variant_") and not f.endswith("_filtered.csv")
)

if not csv_files:
    print("CSV-файлы не найдены. Скачиваем архив с UCI Repository...")
    url = "https://archive.ics.uci.edu/static/public/302/gesture+phase+segmentation.zip"
    zip_path = "gesture_phase.zip"
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(".")
    os.remove(zip_path)
    csv_files = sorted(
        f for f in glob.glob("*.csv")
        if not f.startswith("variant_") and not f.endswith("_filtered.csv")
    )

if not csv_files:
    raise FileNotFoundError(
        "Не удалось найти CSV-файлы Gesture Phase Segmentation. Положите их в папку проекта."
    )

dfs = []
for path in csv_files:
    temp_df = pd.read_csv(path)
    temp_df["source_file"] = os.path.basename(path)
    dfs.append(temp_df)

df = pd.concat(dfs, ignore_index=True)
print(f"Загружено файлов: {len(csv_files)} -> {csv_files}")
print(f"Всего строк: {len(df)}, столбцов: {df.shape[1]}")

# ищем столбец с метками фаз жеста:
# 1) сначала пробуем 'phase', если в нём есть непустые значения
# 2) иначе ищем нечисловой столбец с небольшим числом уникальных меток (например, D, P, S, H, R)
phase_col = None
candidate_cols = ["phase"] + [c for c in df.columns if c not in ("phase", "source_file")]

for col in candidate_cols:
    non_null = df[col].dropna()
    if len(non_null) == 0:
        continue
    # пропускаем очевидные числовые столбцы координат/скоростей (где десятки/сотни уникальных чисел)
    if pd.api.types.is_numeric_dtype(non_null):
        uniq_count = non_null.nunique()
        if uniq_count <= 15:
            phase_col = col
            break
    else:
        vals = non_null.astype(str).str.strip()
        vals = vals[vals != ""]
        if 1 < vals.nunique() <= 20:
            phase_col = col
            break

if phase_col is None:
    raise ValueError(
        f"Не удалось определить столбец с метками фаз. Столбцы: {list(df.columns)}"
    )

# оставляем только строки с заполненной меткой фазы
df = df[df[phase_col].notna()].copy()
df[phase_col] = df[phase_col].astype(str).str.strip()
df = df[df[phase_col] != ""].copy()

# берем числовые признаки (исключаем метку фазы и служебные столбцы)
drop_cols = {phase_col, "source_file", "timestamp", "time"}
feature_cols = [c for c in df.columns if c not in drop_cols]

numeric_df = pd.DataFrame(index=df.index)
for col in feature_cols:
    converted = pd.to_numeric(df[col], errors="coerce")
    if converted.notna().sum() > 0:
        numeric_df[col] = converted

# удаляем столбцы, которые целиком пустые, и заполняем оставшиеся единичные NaN медианой
numeric_df = numeric_df.dropna(axis=1, how="all")
numeric_df = numeric_df.fillna(numeric_df.median(numeric_only=True))
numeric_df = numeric_df.dropna(axis=0, how="any")

df = df.loc[numeric_df.index].copy()
aligned_labels = df[phase_col].to_numpy(dtype=str)
X = numeric_df.to_numpy(dtype=float)

print(f"Столбец фаз: '{phase_col}', уникальные фазы: {np.unique(aligned_labels)}")
print(f"Признаков для кластеризации: {X.shape[1]}, валидных строк: {len(X)}")

if len(X) == 0:
    raise ValueError("После очистки осталось 0 строк. Проверьте содержимое CSV-файлов.")

# ограничиваем выборку до 4000 строк для ускорения экспериментов
max_samples = 4000
if len(X) > max_samples:
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X), size=max_samples, replace=False)
    X_work = X[sample_idx]
    labels_work = aligned_labels[sample_idx]
    print(f"Для экспериментов взята подвыборка из {max_samples} строк из {len(X)}.\n")
else:
    X_work = X
    labels_work = aligned_labels
    print(f"Используются все {len(X)} строк.\n")

# масштабирование признаков (SCALING)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_work)

# подготовка 2D-проекции PCA исключительно для визуализации кластеров
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

# эксперименты с тремя алгоритмами кластеризации
k_values = [2, 3, 4, 5, 6, 7]

kmeans_sil = []
kmeans_ari = []
for k in k_values:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    pred = km.fit_predict(X_scaled)
    kmeans_sil.append(silhouette_score(X_scaled, pred))
    kmeans_ari.append(adjusted_rand_score(labels_work, pred))

best_k_km = k_values[int(np.argmax(kmeans_sil))]
best_kmeans = KMeans(n_clusters=best_k_km, n_init=10, random_state=42)
best_km_labels = best_kmeans.fit_predict(X_scaled)

agg_sil = []
agg_ari = []
for k in k_values:
    agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
    pred = agg.fit_predict(X_scaled)
    agg_sil.append(silhouette_score(X_scaled, pred))
    agg_ari.append(adjusted_rand_score(labels_work, pred))

best_k_agg = k_values[int(np.argmax(agg_sil))]
best_agg = AgglomerativeClustering(n_clusters=best_k_agg, linkage="ward")
best_agg_labels = best_agg.fit_predict(X_scaled)

# эксперимент с DBSCAN (подбираем eps при min_samples=10)
eps_values = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
dbscan_results = []

print("=== Результаты экспериментов с DBSCAN (min_samples=10) ===")
for eps in eps_values:
    db = DBSCAN(eps=eps, min_samples=10)
    pred = db.fit_predict(X_scaled)
    unique_clusters = set(pred)
    n_clusters = len(unique_clusters - {-1})
    noise_ratio = np.mean(pred == -1)

    if n_clusters >= 2 and len(unique_clusters) > 1:
        sil = silhouette_score(X_scaled, pred)
        ari = adjusted_rand_score(labels_work, pred)
    else:
        sil = np.nan
        ari = adjusted_rand_score(labels_work, pred)

    dbscan_results.append((eps, n_clusters, noise_ratio, sil, ari, pred))
    print(
        f"eps={eps:4.1f} | кластеров={n_clusters:2d} | "
        f"шум (-1)={noise_ratio:6.2%} | Silhouette={sil:7.4f} | ARI={ari:7.4f}"
    )

valid_db = [r for r in dbscan_results if not np.isnan(r[3])]
best_db = max(valid_db, key=lambda r: r[3]) if valid_db else dbscan_results[0]
best_eps, best_db_clusters, best_db_noise, best_db_sil, best_db_ari, best_db_labels = best_db

print("\n=== Сводка лучших конфигураций по алгоритмам ===")
print(
    f"1. KMeans (k={best_k_km})                 | "
    f"Silhouette: {max(kmeans_sil):.4f} | ARI: {max(kmeans_ari):.4f}"
)
print(
    f"2. Agglomerative (k={best_k_agg}, ward)    | "
    f"Silhouette: {max(agg_sil):.4f} | ARI: {max(agg_ari):.4f}"
)
print(
    f"3. DBSCAN (eps={best_eps}, min_samples=10) | "
    f"Кластеров: {best_db_clusters} | Silhouette: {best_db_sil:.4f} | ARI: {best_db_ari:.4f}"
)

candidates = [
    ("KMeans", f"n_clusters={best_k_km}", max(kmeans_sil), best_km_labels),
    ("AgglomerativeClustering", f"n_clusters={best_k_agg}, linkage='ward'", max(agg_sil), best_agg_labels),
]
if not np.isnan(best_db_sil):
    candidates.append(
        ("DBSCAN", f"eps={best_eps}, min_samples=10", best_db_sil, best_db_labels)
    )

winner_name, winner_params, winner_sil, winner_labels = max(candidates, key=lambda item: item[2])
print(f"\nНаилучший алгоритм по Silhouette: {winner_name} ({winner_params}, score={winner_sil:.4f})")

# графики для отчета
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(k_values, kmeans_sil, marker="o", label="KMeans (Silhouette)")
axes[0].plot(k_values, agg_sil, marker="s", label="Agglomerative Ward (Silhouette)")
axes[0].set_title("Коэффициент силуэта от числа кластеров k")
axes[0].set_xlabel("Число кластеров k")
axes[0].set_ylabel("Silhouette Score")
axes[0].set_xticks(k_values)
axes[0].grid(True, linestyle="--", alpha=0.6)
axes[0].legend()

axes[1].plot(k_values, kmeans_ari, marker="o", label="KMeans (ARI)")
axes[1].plot(k_values, agg_ari, marker="s", label="Agglomerative Ward (ARI)")
axes[1].set_title("Сходство с фазами жестов (ARI) от k")
axes[1].set_xlabel("Число кластеров k")
axes[1].set_ylabel("Adjusted Rand Index (ARI)")
axes[1].set_xticks(k_values)
axes[1].grid(True, linestyle="--", alpha=0.6)
axes[1].legend()

scatter = axes[2].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=winner_labels,
    cmap="tab10",
    s=10,
    alpha=0.7
)
axes[2].set_title(f"Лучшая модель: {winner_name} ({winner_params})")
axes[2].set_xlabel("PC1")
axes[2].set_ylabel("PC2")
axes[2].grid(True, linestyle="--", alpha=0.4)
plt.colorbar(scatter, ax=axes[2], label="Кластер")

plt.tight_layout()
plt.savefig("lab5_clustering.png", dpi=300, bbox_inches="tight")
plt.show()