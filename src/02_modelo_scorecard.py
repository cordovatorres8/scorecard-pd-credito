"""
Paso 2: construir un modelo de PD (probabilidad de default) y una scorecard.

Flujo:
  1. Leer y limpiar la base.
  2. Separar entrenamiento (70%) y prueba (30%).
  3. Agrupar cada variable en tramos (binning) y calcular WoE e IV.
  4. Entrenar una regresión logística sobre las variables transformadas a WoE.
  5. Medir el modelo: AUC, Gini y KS.
  6. Convertir el modelo en puntos (scorecard) y guardar tablas y gráficos.

Uso:
    python src/02_modelo_scorecard.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "data" / "clientes.csv"
IMG = RAIZ / "img"
OUT = RAIZ / "outputs"

OBJETIVO = "default_12m"
NUMERICAS = [
    "edad",
    "ingreso_mensual",
    "antiguedad_laboral",
    "ratio_deuda_ingreso",
    "num_atrasos_12m",
    "uso_linea_pct",
]
CATEGORICAS = ["tipo_vivienda"]
N_TRAMOS = 5
IV_MINIMO = 0.02  # variables con IV menor se descartan

# Parámetros de la scorecard: 600 puntos = odds 50:1 (buenos:malos), y cada
# 20 puntos (PDO, "points to double the odds") las odds se duplican.
PUNTAJE_BASE, ODDS_BASE, PDO = 600, 50, 20


# ---------------------------------------------------------------- 1. limpieza
def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    mediana = df["ingreso_mensual"].median()
    df["ingreso_mensual"] = df["ingreso_mensual"].fillna(mediana)
    return df


# ------------------------------------------------------- 3. binning, WoE e IV
def crear_tramos(train: pd.DataFrame) -> dict:
    """Define los cortes con los datos de ENTRENAMIENTO (nunca con prueba)."""
    cortes = {}
    for var in NUMERICAS:
        _, bordes = pd.qcut(train[var], q=N_TRAMOS, retbins=True, duplicates="drop")
        bordes[0], bordes[-1] = -np.inf, np.inf
        cortes[var] = bordes
    return cortes


def aplicar_tramos(df: pd.DataFrame, cortes: dict) -> pd.DataFrame:
    tramos = pd.DataFrame(index=df.index)
    for var, bordes in cortes.items():
        tramos[var] = pd.cut(df[var], bins=bordes).astype(str)
    for var in CATEGORICAS:
        tramos[var] = df[var].astype(str)
    return tramos


def tabla_woe(tramo: pd.Series, y: pd.Series) -> pd.DataFrame:
    """WoE = ln(%buenos / %malos). IV = suma((%buenos - %malos) * WoE)."""
    t = pd.DataFrame({"tramo": tramo, "y": y}).groupby("tramo")["y"].agg(["count", "sum"])
    t.columns = ["clientes", "malos"]
    t["buenos"] = t["clientes"] - t["malos"]
    # +0.5 evita divisiones entre cero en tramos sin malos o sin buenos
    pct_buenos = (t["buenos"] + 0.5) / (t["buenos"].sum() + 0.5)
    pct_malos = (t["malos"] + 0.5) / (t["malos"].sum() + 0.5)
    t["tasa_default"] = t["malos"] / t["clientes"]
    t["woe"] = np.log(pct_buenos / pct_malos)
    t["iv"] = (pct_buenos - pct_malos) * t["woe"]
    return t


def fuerza_iv(iv: float) -> str:
    if iv < 0.02:
        return "sin poder"
    if iv < 0.1:
        return "débil"
    if iv < 0.3:
        return "media"
    return "fuerte"


# ----------------------------------------------------------- 5. métricas
def ks(y, pd_pred) -> float:
    fpr, tpr, _ = roc_curve(y, pd_pred)
    return float(np.max(tpr - fpr))


# ----------------------------------------------------------- 6. gráficos
def grafico_roc(y, pd_pred, auc, ruta):
    fpr, tpr, _ = roc_curve(y, pd_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="#1f6feb", lw=2, label=f"Modelo (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", label="Azar (AUC = 0.5)")
    ax.set_xlabel("Tasa de falsos positivos (buenos marcados como malos)")
    ax.set_ylabel("Tasa de verdaderos positivos (malos detectados)")
    ax.set_title("Curva ROC en la muestra de prueba")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def grafico_distribucion(score, y, ruta):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(score.min(), score.max(), 40)
    ax.hist(score[y == 0], bins=bins, alpha=0.6, color="#2da44e", label="Buenos (pagaron)")
    ax.hist(score[y == 1], bins=bins, alpha=0.7, color="#cf222e", label="Malos (default)")
    ax.set_xlabel("Puntaje de la scorecard")
    ax.set_ylabel("Clientes")
    ax.set_title("Distribución del puntaje: buenos vs malos")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def grafico_bandas(bandas: pd.DataFrame, ruta):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(bandas.index.astype(str), bandas["tasa_default"] * 100, color="#8250df")
    for i, v in enumerate(bandas["tasa_default"] * 100):
        ax.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xlabel("Banda de puntaje (de menor a mayor)")
    ax.set_ylabel("Tasa de default observada (%)")
    ax.set_title("A mayor puntaje, menor riesgo")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def grafico_iv(resumen_iv: pd.DataFrame, ruta):
    r = resumen_iv.sort_values("iv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(r["variable"], r["iv"], color="#0969da")
    ax.axvline(IV_MINIMO, color="#cf222e", ls="--", label=f"Mínimo ({IV_MINIMO})")
    ax.set_xlabel("Information Value (IV)")
    ax.set_title("Poder predictivo de cada variable")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    IMG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)

    df = limpiar(pd.read_csv(DATOS))

    # 2. partición
    train, test = train_test_split(df, test_size=0.3, random_state=42, stratify=df[OBJETIVO])

    # 3. tramos, WoE e IV
    cortes = crear_tramos(train)
    tramos_train = aplicar_tramos(train, cortes)
    tramos_test = aplicar_tramos(test, cortes)

    tablas, filas_iv = {}, []
    for var in NUMERICAS + CATEGORICAS:
        t = tabla_woe(tramos_train[var], train[OBJETIVO])
        tablas[var] = t
        iv = t["iv"].sum()
        filas_iv.append({"variable": var, "iv": round(iv, 4), "fuerza": fuerza_iv(iv)})
    resumen_iv = pd.DataFrame(filas_iv).sort_values("iv", ascending=False)
    resumen_iv.to_csv(OUT / "information_value.csv", index=False)

    seleccionadas = resumen_iv.loc[resumen_iv["iv"] >= IV_MINIMO, "variable"].tolist()

    def a_woe(tramos: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {v: tramos[v].map(tablas[v]["woe"]).fillna(0.0) for v in seleccionadas},
            index=tramos.index,
        )

    X_train, X_test = a_woe(tramos_train), a_woe(tramos_test)
    y_train, y_test = train[OBJETIVO], test[OBJETIVO]

    # 4. regresión logística (modelo de PD)
    modelo = LogisticRegression(max_iter=1000)
    modelo.fit(X_train, y_train)
    pd_test = modelo.predict_proba(X_test)[:, 1]
    pd_train = modelo.predict_proba(X_train)[:, 1]

    # 5. métricas
    auc_tr, auc_te = roc_auc_score(y_train, pd_train), roc_auc_score(y_test, pd_test)
    metricas = {
        "AUC entrenamiento": auc_tr,
        "AUC prueba": auc_te,
        "Gini prueba": 2 * auc_te - 1,
        "KS prueba": ks(y_test, pd_test),
        "Tasa de default (prueba)": y_test.mean(),
        "PD promedio estimada (prueba)": pd_test.mean(),
    }

    # 6. scorecard: puntos por tramo
    factor = PDO / np.log(2)
    offset = PUNTAJE_BASE - factor * np.log(ODDS_BASE)
    n = len(seleccionadas)
    intercepto = modelo.intercept_[0]
    filas_sc = []
    for var, beta in zip(seleccionadas, modelo.coef_[0]):
        for tramo, fila in tablas[var].iterrows():
            # Puntos = -(beta*WoE + intercepto/n) * factor + offset/n
            puntos = -(beta * fila["woe"] + intercepto / n) * factor + offset / n
            filas_sc.append(
                {
                    "variable": var,
                    "tramo": tramo,
                    "clientes": int(fila["clientes"]),
                    "tasa_default": round(fila["tasa_default"], 4),
                    "woe": round(fila["woe"], 4),
                    "puntos": int(round(puntos)),
                }
            )
    scorecard = pd.DataFrame(filas_sc)
    scorecard.to_csv(OUT / "scorecard.csv", index=False)

    # Puntaje de cada cliente de prueba = suma de sus puntos por variable
    puntos_por_var = {
        v: tramos_test[v].map(scorecard[scorecard["variable"] == v].set_index("tramo")["puntos"]).fillna(0)
        for v in seleccionadas
    }
    score_test = pd.DataFrame(puntos_por_var).sum(axis=1).to_numpy()

    resultado = test[["id_cliente", OBJETIVO]].copy()
    resultado["pd_estimada"] = pd_test.round(4)
    resultado["puntaje"] = score_test.astype(int)
    resultado.to_csv(OUT / "puntajes_prueba.csv", index=False)

    bandas = (
        resultado.assign(banda=pd.qcut(resultado["puntaje"], q=8, duplicates="drop"))
        .groupby("banda", observed=True)[OBJETIVO]
        .agg(clientes="count", tasa_default="mean")
    )
    bandas.to_csv(OUT / "bandas_puntaje.csv")

    grafico_iv(resumen_iv, IMG / "information_value.png")
    grafico_roc(y_test, pd_test, auc_te, IMG / "curva_roc.png")
    grafico_distribucion(score_test, y_test.to_numpy(), IMG / "distribucion_puntaje.png")
    grafico_bandas(bandas, IMG / "default_por_banda.png")

    with open(OUT / "metricas.txt", "w", encoding="utf-8") as f:
        for k, v in metricas.items():
            f.write(f"{k}: {v:.4f}\n")

    print("Variables seleccionadas por IV:", ", ".join(seleccionadas))
    for k, v in metricas.items():
        print(f"  {k}: {v:.4f}")
    print("Listo. Revisa las carpetas outputs/ e img/.")


if __name__ == "__main__":
    main()
