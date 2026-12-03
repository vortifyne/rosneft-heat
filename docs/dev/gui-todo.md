# GUI доработки после изменения движка

- В `desktop/inverse_pipeline.py` добавить `regularization` в `INVERSE_PARAMETERS`. Значение по умолчанию приходит из `--print-defaults` решателя и равно `0`.
- В `validate_options` принимать конечные числа ≥ 0. Ноль отключает штраф.
- В `tests/tools/test_inverse_desktop.py` проверить приём `0` и `0.25`, отказ для `-1`, `nan` и `inf`.
- Перейти на `min-cell-height`, `flux-csv`, `optim-maxiter` и `optim-maxfev`. Обновить ключи настроек из `--print-defaults`.
- Добавить `flux-min/max` и выбор старта: `flux-init-csv` либо `flux-init-aver/diff`. Для линейного старта брать середину и 40% ширины заданных границ, проверять оба края.
- Передавать `flux-init-guess1d` флагом и показывать `guess1d-x-coord` и `guess1d-well` только при его включении. В инверсии `snapshots` относится к `save-forward`.
- Сверить линейные опции с движком (`--pc ilu|gamg`, без `--linear-method`) и принимать штатный статус инверсии `limit_reached`.
- Перевести конвейер GUI на `internal/` и две папки XLSX для инверсии. Метрики и историю читать из `progress.csv`, `flux_history.csv` и `well_history.csv` по номеру вычисления.
- Добавить поля `temperature-error-percent` и `vitrinite-error-percent` в процентах. Дефолты брать из `--print-defaults`.
