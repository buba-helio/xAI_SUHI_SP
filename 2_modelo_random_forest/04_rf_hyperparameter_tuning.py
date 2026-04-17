# -*- coding: utf-8 -*-
"""
04_rf_hyperparameter_tuning.py — TCC UHI São Paulo
====================================================
Busca pelos melhores hiperparâmetros da Random Forest usando o conjunto
de controle completo (Control_14) e validação cruzada espacial.

Os hiperparâmetros encontrados aqui serão fixados e reutilizados nos
scripts seguintes (05, 06), garantindo que qualquer diferença de
desempenho entre modelos seja atribuível à seleção de variáveis —
não à calibração.

Pré-requisito:
    outputs/2_modelo_random_forest/checkpoint_step3.pkl
    (gerado por 03_CVblocks_TrainTestSplit.py)

Saídas → outputs/2_modelo_random_forest/
    tuning_results.csv          — RMSE médio de CV para cada combinação
    tuning_heatmap.png          — heatmap de RMSE por par de hiperparâmetros
    best_hyperparams.pkl        — dict com os melhores hiperparâmetros
                                  (consumido pelos scripts 05 e 06)

Author : Helio
Project: Detecção e Tipologia de Ilhas de Calor Urbanas — São Paulo
"""

import sys
import gc
import pickle
import time
from pathlib import Path
from itertools import product

# ── Permite importar config.py a partir da raiz do projeto ───────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from config import OUTPUT_DIR, SEED

np.random.seed(SEED)

print("\n" + "="*65)
print("04 — TUNING DE HIPERPARÂMETROS — TCC UHI São Paulo")
print("="*65)


#%% 1) CARREGAR CHECKPOINT DO SCRIPT 03

OUT_DIR    = OUTPUT_DIR / "2_modelo_random_forest"
CHECKPOINT = OUT_DIR / "checkpoint_step3.pkl"

if not CHECKPOINT.exists():
    raise FileNotFoundError(
        f"\n  Checkpoint não encontrado: {CHECKPOINT}\n"
        "  Execute primeiro 03_CVblocks_TrainTestSplit.py"
    )

print(f"\nCarregando checkpoint: {CHECKPOINT.name} ...")
t0 = time.time()
with open(CHECKPOINT, "rb") as f:
    ck = pickle.load(f)
print(f"  Carregado em {time.time() - t0:.1f}s")

rasters          = ck["rasters"]
nodata_map       = ck["nodata_map"]
sp_mask          = ck["sp_mask"]
meta             = ck["meta"]
block_size_px    = ck["block_size_px"]
buffer_px        = ck["buffer_px"]
train_blocks_set = ck["train_blocks_set"]
fold_data        = ck["fold_data"]
BLOCK_SIZE_M     = ck["BLOCK_SIZE_M"]
BUFFER_SIZE_M    = ck["BUFFER_SIZE_M"]
n_folds          = len(fold_data)   # fonte única de verdade — definido no script 03

print(f"  Folds de CV  : {n_folds}  (definidos no script 03)")
print(f"  Blocos       : {BLOCK_SIZE_M} m | Buffer: {BUFFER_SIZE_M} m")
print(f"  Pixels SP    : {sp_mask.sum():,}")


#%% 2) DEFINIR O CONJUNTO DE CONTROLE

# O Control_14 é o conjunto mais completo disponível.
# Usamos ele para o tuning porque queremos calibrar os hiperparâmetros
# no cenário de maior informação possível — sem restrição de variáveis.
# Os hiperparâmetros encontrados aqui serão aplicados a todos os modelos
# seguintes, isolando o efeito da seleção de features.

CONTROL_FEATURES = [
    "DEM", "Slope", "CosAspect",
    "NDVI", "NDBI", "MNDWI", "NDMI",
    "Albedo", "Emissivity",
    "LST_Range", "NDVI_spatial_std",
    "GHSL_population", "GHSL_BuiltUpVolume", "Imperviousness",
]

TARGET = "LST"

print(f"\nConjunto de controle: {len(CONTROL_FEATURES)} features")
print("  " + ", ".join(CONTROL_FEATURES))


#%% 3) EXTRAIR PIXELS DE TREINO PARA O CONJUNTO DE CONTROLE

# Máscara de dados válidos: pixels sem NaN e sem nodata em TODAS as variáveis
# do conjunto de controle + target.
print("\nConstruindo máscara de dados válidos ...")

def _is_nodata(arr, nd):
    if nd is None:
        return np.zeros_like(arr, dtype=bool)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isclose(arr, nd, equal_nan=False)
    return arr == nd

valid_mask = ~np.isnan(rasters[TARGET])
valid_mask &= ~_is_nodata(rasters[TARGET], nodata_map.get(TARGET))
for name in CONTROL_FEATURES:
    valid_mask &= ~np.isnan(rasters[name])
    valid_mask &= ~_is_nodata(rasters[name], nodata_map.get(name))

# Pixels dentro de SP, com dados válidos, e dentro dos blocos de treino
master = sp_mask & valid_mask
rows_all, cols_all = np.where(master)
br_all = rows_all // block_size_px
bc_all = cols_all // block_size_px

in_train = np.array(
    [(int(r), int(c)) in train_blocks_set for r, c in zip(br_all, bc_all)],
    dtype=bool
)
rows_tr = rows_all[in_train]
cols_tr = cols_all[in_train]

X_train = np.column_stack(
    [rasters[n][rows_tr, cols_tr] for n in CONTROL_FEATURES]
).astype("float32")
y_train = rasters[TARGET][rows_tr, cols_tr].astype("float32")
coords_train = np.column_stack([rows_tr, cols_tr]).astype("int32")

print(f"  Pixels de treino: {len(y_train):,}")
print(f"  X_train shape   : {X_train.shape}")

del rows_all, cols_all, br_all, bc_all, in_train, rows_tr, cols_tr
gc.collect()


#%% 4) TRADUZIR FOLD_DATA EM ÍNDICES DE PIXEL

# fold_data vem do checkpoint e define exatamente quais blocos são treino
# e validação em cada fold. Traduzimos isso para índices dentro de X_train.
# Não recriamos os folds aqui — apenas consumimos o que o script 03 definiu.

print("\nAtribuindo índices de pixel aos folds do checkpoint ...")

br_tr = coords_train[:, 0] // block_size_px
bc_tr = coords_train[:, 1] // block_size_px

folds = []
for fold_idx, fd in enumerate(fold_data.values(), start=1):
    val_mask = np.array(
        [(int(r), int(c)) in fd["val_blocks_set"]
         for r, c in zip(br_tr, bc_tr)], dtype=bool
    )
    train_mask = np.array(
        [(int(r), int(c)) in fd["train_blocks_used"]
         for r, c in zip(br_tr, bc_tr)], dtype=bool
    )
    folds.append({
        "fold":      fold_idx,
        "train_idx": np.where(train_mask)[0],
        "val_idx":   np.where(val_mask)[0],
        "n_train":   int(train_mask.sum()),
        "n_val":     int(val_mask.sum()),
        "n_buffer":  fd["n_buffer"],
    })
    print(f"  Fold {fold_idx} | treino={folds[-1]['n_train']:>8,} | "
          f"buffer={folds[-1]['n_buffer']:>7,} | "
          f"val={folds[-1]['n_val']:>7,}")


#%% 5) DEFINIR GRADE DE HIPERPARÂMETROS

# Hiperparâmetros mais relevantes para Random Forest em dados de pixel densos:
#
#   n_estimators    — número de árvores. Mais árvores = menos variância,
#                     mas retorno marginal diminui após ~200 (ver stability plot).
#                     Fixamos em 200 durante o tuning; o modelo final
#                     será treinado com 500 (script 05).
#
#   max_features    — número de features testadas em cada split.
#                     "sqrt" é o padrão; frações menores aumentam diversidade
#                     entre árvores (menos correlação entre elas).
#
#   min_samples_leaf — tamanho mínimo de folha. Controla overfitting:
#                      valores maiores suavizam a superfície predita,
#                      importante para dados espacialmente autocorrelacionados.

PARAM_GRID = {
    "max_features":     ["sqrt", 0.33, 0.5],
    "min_samples_leaf": [1, 5, 25, 50, 100],
}

N_ESTIMATORS_GRID = 200   # fixo durante o tuning — estável e computacionalmente viável
                           # (modelo final será treinado com 500, no script 05)

all_combinations = list(product(
    PARAM_GRID["max_features"],
    PARAM_GRID["min_samples_leaf"]
))
n_combinations = len(all_combinations)
n_fits         = n_combinations * n_folds

print(f"\nGrade de hiperparâmetros:")
print(f"  max_features     : {PARAM_GRID['max_features']}")
print(f"  min_samples_leaf : {PARAM_GRID['min_samples_leaf']}")
print(f"  Combinações      : {n_combinations}")
print(f"  Fits totais      : {n_fits}  ({n_combinations} × {n_folds} folds)")
print(f"  n_estimators     : {N_ESTIMATORS_GRID} (fixo durante o tuning)")


#%% 6) GRID SEARCH COM VALIDAÇÃO CRUZADA ESPACIAL

# Para cada combinação de hiperparâmetros, treinamos o modelo nos pixels
# de treino de cada fold e avaliamos nos pixels de validação.
# Critério de seleção: RMSE médio de CV (penaliza erros grandes —
# relevante porque queremos acertar nos hotspots de temperatura extrema).
# Reportamos também MAE e R² para completude.

print(f"\nIniciando grid search — {n_fits} fits no total ...")
print("-" * 65)

tuning_results = []
t_total = time.time()

for combo_idx, (max_feat, min_leaf) in enumerate(all_combinations, start=1):

    rmse_folds = []
    mae_folds  = []
    r2_folds   = []

    print(f"\n  [{combo_idx:>2}/{n_combinations}]  "
          f"max_features={str(max_feat):<5}  "
          f"min_samples_leaf={min_leaf:<3}")

    t_combo = time.time()

    for fd in folds:
        t_fold = time.time()
        print(f"    Fold {fd['fold']}/{n_folds}  "
              f"treino={fd['n_train']:,} px ... ", end="", flush=True)

        rf = RandomForestRegressor(
            n_estimators     = N_ESTIMATORS_GRID,
            max_features     = max_feat,
            min_samples_leaf = min_leaf,
            n_jobs           = -1,
            random_state     = SEED,
        )
        rf.fit(X_train[fd["train_idx"]], y_train[fd["train_idx"]])
        y_pred = rf.predict(X_train[fd["val_idx"]])
        y_true = y_train[fd["val_idx"]]

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae  = float(np.mean(np.abs(y_true - y_pred)))
        r2   = float(1 - np.sum((y_true - y_pred)**2)
                           / np.sum((y_true - y_true.mean())**2))

        rmse_folds.append(rmse)
        mae_folds.append(mae)
        r2_folds.append(r2)

        print(f"RMSE={rmse:.4f}  MAE={mae:.4f}  R²={r2:.4f}  "
              f"({time.time() - t_fold:.0f}s)")

        del rf, y_pred, y_true
        gc.collect()

    rmse_mean = float(np.mean(rmse_folds))
    rmse_std  = float(np.std(rmse_folds))

    print(f"  → média: RMSE={rmse_mean:.4f} ± {rmse_std:.4f}  "
          f"({time.time() - t_combo:.0f}s total)")

    tuning_results.append({
        "max_features":     max_feat,
        "min_samples_leaf": min_leaf,
        "RMSE_mean":        round(rmse_mean, 4),
        "RMSE_std":         round(rmse_std,  4),
        "MAE_mean":         round(float(np.mean(mae_folds)),  4),
        "MAE_std":          round(float(np.std(mae_folds)),   4),
        "R2_mean":          round(float(np.mean(r2_folds)),   4),
        "R2_std":           round(float(np.std(r2_folds)),    4),
    })

print("-" * 65)
print(f"Grid search concluído em {(time.time() - t_total)/60:.1f} min")


#%% 7) IDENTIFICAR OS MELHORES HIPERPARÂMETROS

tuning_df = pd.DataFrame(tuning_results)
tuning_df = tuning_df.sort_values("RMSE_mean").reset_index(drop=True)

best = tuning_df.iloc[0]
print(f"\nMelhor combinação (menor RMSE médio de CV):")
print(f"  max_features     = {best['max_features']}")
print(f"  min_samples_leaf = {best['min_samples_leaf']:.0f}")
print(f"  RMSE_mean        = {best['RMSE_mean']:.4f} ± {best['RMSE_std']:.4f} °C")
print(f"  MAE_mean         = {best['MAE_mean']:.4f} ± {best['MAE_std']:.4f} °C")
print(f"  R²_mean          = {best['R2_mean']:.4f} ± {best['R2_std']:.4f}")

print(f"\nTop 5 combinações:")
print(tuning_df[["max_features","min_samples_leaf",
                  "RMSE_mean","RMSE_std","MAE_mean","R2_mean"]].head(5).to_string(index=True))


#%% 8) SALVAR RESULTADOS E HIPERPARÂMETROS

tuning_df.to_csv(OUT_DIR / "tuning_results.csv", index=False)
print(f"\n  Salvo: tuning_results.csv")

# n_estimators do modelo final = 500 (maior que o usado no tuning,
# mas a ordenação entre combinações não muda — ver stability plot)

# Melhor combinação por RMSE: max_features=0.33, min_samples_leaf=1
# Escolha adotada:            max_features=0.33, min_samples_leaf=5
# Justificativa: diferença de RMSE negligenciável (0.002°C, < 1σ de variação
# entre folds). min_samples_leaf=5 produz modelo mais generalizado e menos
# dependente de pixels individuais, adequado a dados com autocorrelação espacial.


best_hyperparams = {
    "n_estimators":     500,
    "max_features":     0.33,#best["max_features"],
    "min_samples_leaf": 5,#int(best["min_samples_leaf"]),
    "n_jobs":           -1,
    "random_state":     SEED,
    "oob_score":        True,
}

with open(OUT_DIR / "best_hyperparams.pkl", "wb") as f:
    pickle.dump(best_hyperparams, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"  Salvo: best_hyperparams.pkl")
print(f"  Conteúdo: {best_hyperparams}")


#%% 9) HEATMAP DE RMSE POR PAR DE HIPERPARÂMETROS

pivot_rmse = tuning_df.pivot(
    index="min_samples_leaf",
    columns="max_features",
    values="RMSE_mean"
)
pivot_std = tuning_df.pivot(
    index="min_samples_leaf",
    columns="max_features",
    values="RMSE_std"
)

fig, ax = plt.subplots(figsize=(5.5, 3.5))

im = ax.imshow(pivot_rmse.values, cmap="YlOrRd", aspect="auto")

for i in range(pivot_rmse.shape[0]):
    for j in range(pivot_rmse.shape[1]):
        rmse_val   = pivot_rmse.values[i, j]
        std_val    = pivot_std.values[i, j]
        brightness = ((rmse_val - pivot_rmse.values.min()) /
                      (pivot_rmse.values.max() - pivot_rmse.values.min()))
        txt_color  = "white" if brightness > 0.55 else "black"
        ax.text(j, i,
                f"{rmse_val:.4f}\n±{std_val:.4f}",
                ha="center", va="center",
                fontsize=8.5, color=txt_color, fontweight="bold")

ax.set_xticks(range(len(pivot_rmse.columns)))
ax.set_xticklabels([str(c) for c in pivot_rmse.columns], fontsize=9)
ax.set_yticks(range(len(pivot_rmse.index)))
ax.set_yticklabels([str(i) for i in pivot_rmse.index], fontsize=9)
ax.set_xlabel("max_features", fontsize=10)
ax.set_ylabel("min_samples_leaf", fontsize=10)
ax.set_title(
    f"RMSE médio de CV (°C) — Grid Search | Control_14\n"
    f"Melhor: max_features={best['max_features']}, "
    f"min_samples_leaf={best['min_samples_leaf']:.0f}  "
    f"→  RMSE={best['RMSE_mean']:.4f} °C",
    fontsize=9, fontweight="bold"
)

cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
cbar.set_label("RMSE médio (°C)", fontsize=8)
cbar.ax.tick_params(labelsize=7)

plt.tight_layout()
plt.savefig(OUT_DIR / "tuning_heatmap.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
print(f"\n  Salvo: tuning_heatmap.png")


#%% 10) RESUMO FINAL

print("\n" + "="*65)
print("RESUMO — 04_rf_hyperparameter_tuning.py")
print("="*65)
print(f"\nConjunto usado    : Control_14 ({len(CONTROL_FEATURES)} features)")
print(f"Pixels de treino  : {len(y_train):,}")
print(f"Folds de CV       : {n_folds}")
print(f"Combinações       : {n_combinations}")
print(f"n_estimators grid : {N_ESTIMATORS_GRID}  →  modelo final: 500")
print(f"\nMelhores hiperparâmetros (modelo final):")
for k, v in best_hyperparams.items():
    print(f"  {k:<20} = {v}")
print(f"\nArtefatos salvos em: {OUT_DIR}")
print(f"  tuning_results.csv")
print(f"  tuning_heatmap.png")
print(f"  best_hyperparams.pkl   ← consumido pelos scripts 05 e 06")
print(f"\nPróximo passo → 05_rf_control_vs_actionable.py")
print("="*65 + "\n")
