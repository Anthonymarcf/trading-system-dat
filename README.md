# trading-system-data (privado)

Descarga de ticks bid/ask de Dukascopy (XAUUSD y Nasdaq-100 `USATECHIDXUSD`), control de calidad y backtest
oficial del sistema V3.2.2, todo en GitHub Actions. Nada se descarga en las PCs del propietario.
**Investigación: apoyo de análisis, no señales de trading.** `allow_live=false` siempre.

## Cómo se usa
1. **Actions → "1 - Descarga Dukascopy" → Run workflow** (por defecto 2024-11-01 a 2026-11-13, 13–20 UTC).
   Si Dukascopy rechaza peticiones (503), lo ya bajado se guarda y la descarga sigue sola cada noche (02:17 Lima).
2. Cuando un símbolo está completo se publica la Release `datos-<SIMBOLO>-<inicio>_<fin>` y sus huellas quedan en `ledger/`.
3. Con los dos símbolos sellados corre solo **"2 - Backtest oficial"** y publica `resultados-...` con huellas en `ledger/`.

## Garantías contra alteración
- **SHA-256 de todo**: cada hora descargada (`<SIM>_raw_manifest.json`), cada archivo sellado (`SHA256SUMS`).
- **Doble registro**: las huellas viven en la Release y también en `ledger/` (historial de git). El backtest
  compara ambas y verifica cada byte; si algo difiere, se detiene.
- **Procedencia**: `PROCEDENCIA.json` indica run, commit exacto del código, imagen del runner y dependencias.
- **Entorno fijo**: `requirements.lock` con hash por wheel (`--require-hashes`), sin acciones de terceros en los workflows.
- **Política fija**: `ci/check_policy.py` detiene todo si cambian $70 nominal, $35 de pérdida máxima con costes,
  RR neto ≥ 1.5, modo investigación o el holdout pre-registrado (TRAIN ≤ 2025-10-31, VALIDACIÓN ≤ 2026-04-30).
  Cambiarla requiere autorización explícita del propietario.
- **Holdout sellado**: el backtest nunca lee datos posteriores al 2026-04-30.
- **Sin datos inventados**: huecos y horas fallidas se documentan en `<SIM>_gaps.json`; nunca se rellenan.

Las Releases `progreso-*` son solo caché de reanudación; el backtest no las usa.
