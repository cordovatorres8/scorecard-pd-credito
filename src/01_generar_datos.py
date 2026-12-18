"""
Paso 1: generar una base de datos SINTÉTICA de clientes.

Ningún dato es real. Creamos 10,000 clientes con variables típicas de una
solicitud de crédito y una variable objetivo `default_12m` (1 = el cliente
cayó en incumplimiento en los 12 meses siguientes, 0 = pagó bien).

La probabilidad de default se construye con una fórmula logística conocida,
así sabemos que las variables SÍ tienen relación con el riesgo y el modelo
tiene algo que aprender.

Uso:
    python src/01_generar_datos.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEMILLA = 42
N_CLIENTES = 10_000
RAIZ = Path(__file__).resolve().parent.parent
SALIDA = RAIZ / "data" / "clientes.csv"


def generar(n: int = N_CLIENTES, semilla: int = SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)

    edad = rng.integers(21, 70, n)
    ingreso_mensual = np.round(rng.lognormal(mean=8.0, sigma=0.55, size=n), 0)  # en soles
    antiguedad_laboral = np.clip(rng.gamma(2.0, 2.5, n), 0, 40).round(1)  # años
    deuda_total = np.round(ingreso_mensual * rng.gamma(2.0, 1.8, n), 0)
    ratio_deuda_ingreso = np.round(deuda_total / (ingreso_mensual * 12), 3)
    num_atrasos_12m = rng.poisson(0.6, n)
    uso_linea_pct = np.clip(rng.beta(2, 3, n) * 100, 0, 100).round(1)
    tipo_vivienda = rng.choice(["propia", "alquilada", "familiar"], n, p=[0.45, 0.35, 0.20])

    # Puntaje latente: cuanto más alto, más riesgo.
    logit = (
        -3.2
        - 0.025 * (edad - 40)
        - 0.45 * np.log(ingreso_mensual / 3000)
        - 0.08 * antiguedad_laboral
        + 1.6 * ratio_deuda_ingreso
        + 0.55 * num_atrasos_12m
        + 0.018 * uso_linea_pct
        + np.select([tipo_vivienda == "alquilada", tipo_vivienda == "familiar"], [0.35, 0.20], 0.0)
    )
    pd_real = 1 / (1 + np.exp(-logit))
    default_12m = rng.binomial(1, pd_real)

    datos = pd.DataFrame(
        {
            "id_cliente": np.arange(1, n + 1),
            "edad": edad,
            "ingreso_mensual": ingreso_mensual,
            "antiguedad_laboral": antiguedad_laboral,
            "deuda_total": deuda_total,
            "ratio_deuda_ingreso": ratio_deuda_ingreso,
            "num_atrasos_12m": num_atrasos_12m,
            "uso_linea_pct": uso_linea_pct,
            "tipo_vivienda": tipo_vivienda,
            "default_12m": default_12m,
        }
    )

    # Un poco de "realidad": 2% de ingresos faltantes para practicar limpieza.
    faltantes = rng.choice(n, size=int(0.02 * n), replace=False)
    datos.loc[faltantes, "ingreso_mensual"] = np.nan
    return datos


if __name__ == "__main__":
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    df = generar()
    df.to_csv(SALIDA, index=False)
    print(f"Base creada: {SALIDA.relative_to(RAIZ)}")
    print(f"Clientes: {len(df):,} | Tasa de default: {df['default_12m'].mean():.2%}")
