# Motor Python v2 — investigación SIN broker

El prototipo implementa parcialmente señales ORB + barrido + FVG + VWAP y una política monetaria nueva para patrimonio inicial $5,000 con **capital por orden $70, NO riesgo de $70**. Riesgo stop previsto máximo `$35`; cobertura de margen únicamente si se dispone de ficha contractual verificada; precio saltando el stop puede causar pérdidas mayores.

## Ejecutar

```bash
python -m pip install -r CODIGO_PYTHON/requirements.txt
python -m unittest discover -s CODIGO_PYTHON/tests -v
python CODIGO_PYTHON/run_backtest.py \
  --data /ruta/a/intraday_5m_ohlcv.csv \
  --config CODIGO_PYTHON/config_example.json \
  --out resultados_5k
```

CSV exige columnas `timestamp,open,high,low,close,volume`, `timestamp` ISO con zona (`2026-01-05T14:30:00Z`) que representa **INICIO de barra**, intervalos de 5 minutos completos 09:30–16:00 ET. No imputar barras o volúmenes. Precios, `point_value`, `commission_per_side`, `quantity_step` y `venue` deben corresponder al instrumento exacto. El config de ejemplo **NO valida ninguna ficha de broker**.

Modo `NOTIONAL` (por defecto) limita exposición nominal a $70 iniciales, y en XAUUSD se pueden necesitar fracciones muy pequeñas NO admitidas por un broker. Modo `VERIFIED_COLLATERAL` sólo acepta parámetros de margen verificados; `allow_live=true` siempre falla. No asignar contrato MNQ/MGC al presupuesto de $70 si su garantía mínima real es superior.

En resultados se guardan `report.json`, `trades.csv` (incluye capital asignado, pérdida prevista y `STOP_GAP`), `rejections.csv` y `daily_pnl.csv`. Si hay **0 trades**, eso es un resultado válido; jamás modificar filtros mirando OOS para forzar operaciones. `report.json` declara `independent_oos_validation=false`.

Este motor sigue siendo demostrativo: OHLC no modela libro de órdenes, cola, fills parciales ni ejecución real; el indicador de VWAP depende de la fiabilidad del volumen del proveedor. Le falta walk-forward y un benchmark independiente. Se añadió test adversarial de gap, rechazo de sesiones con huecos y sizing bajo dos modos.

## V3 (2026-11-15)

- `run_backtest.py`: rechaza entradas cuya apertura ya cruzó el stop; usa la columna `spread` (bid/ask observado) si existe; `cost_pct_notional_per_side` para costes proporcionales (FX); etiqueta `SESSION_END`; features vectorizadas (idénticas a V2, ~50× más rápidas).
- `data_import.py`: Dukascopy `.bi5`, CSV bid/ask, CSV Yahoo → barras canónicas con QA.
- `walk_forward.py`: walk-forward rodante sin fuga (`--until` deja fuera el HOLDOUT).
- `run_real_pipeline.py`: descarga + QA + backtest + splits + walk-forward en un comando (en tu PC).
- Pruebas: `python -I -m unittest discover -s tests -v` → 41/41.

## V3.2.2 (2026-11-15) — cómo ejecutarlo en tu PC (Windows, PowerShell)

```powershell
cd CODIGO_PYTHON
python -m pip install -r requirements.txt
python -I -m unittest discover -s tests          # 103 pruebas, todas sintéticas
python run_real_pipeline.py --work ..\datos_reales
```

El último comando hace todo: descarga 2 años de ticks bid/ask de XAUUSD y Nasdaq-100 (Dukascopy `USATECHIDXUSD`),
documenta huecos sin rellenarlos, sella el HOLDOUT y corre backtest, walk-forward, las hipótesis A–E y la búsqueda de
parámetros. Si se corta, vuelve a lanzar el mismo comando: reanuda desde la caché y reintenta solo las horas fallidas.

| Script | Qué hace |
|---|---|
| `market_data_pipeline.py` | Descarga reanudable, caché con SHA256, UTC, duplicados, huecos y silencios documentados, ticks en Parquet o CSV.gz, `DATA_QUALITY_REPORT.md` |
| `research_runner.py` | Hipótesis pre-registradas A, B, C, D, E y `NO_TRADE` en VALIDATION |
| `param_search.py` | Búsqueda de parámetros solo en TRAIN, cada combinación cuenta como intento, PBO (CSCV), una sola mirada a VALIDATION y prueba de estrés de stops |
| `viability.py` | Comprueba si el tamaño mínimo del contrato cabe en US$70 nominal y US$35 de pérdida; si no, se abstiene y lista alternativas |
| `governance.py`, `research_registry.py`, `mt5_readonly.py` | Comité con veto de D03, registro encadenado, MT5 solo lectura (apagado) |

Los parámetros de riesgo y de costes no se pueden optimizar: `param_search.py` lanza `PermissionError` si alguien lo intenta.
