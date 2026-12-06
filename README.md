# rosneft-heat

Расчёт температуры и зрелости витринита в осадочном бассейне.

- [Запуск и просмотр результатов](docs/user/README.md).
- [Параметры расчёта](docs/reference/drafts/algorithm-options.md).

## Карта проекта

- [src/apps/](src/apps/) — точки входа консольных решателей прямой и обратной задач.
- [src/basin/](src/basin/) — двумерная модель: геометрия, сетки, теплофизика и расчёт.
- [src/basin_1d/](src/basin_1d/) — одномерный расчёт и подбор начального базального потока.
- [src/numerics/](src/numerics/) — интегрирование по времени, линейные и нелинейные решатели, оптимизация.
- [desktop/](desktop/) — графический интерфейс и просмотр результатов.
- [tools/](tools/) — подготовка входных данных, запуск решателей и экспорт результатов.
- [tests/](tests/) — тесты расчётного ядра и инструментов Python.
- [CMakePresets.json](CMakePresets.json) и [packaging/linux/](packaging/linux/) — настройки сборки и упаковка приложения.
- [docs/reference/](docs/reference/) и [docs/report_final/](docs/report_final/) — материалы по постановке и алгоритмам, итоговый отчёт.
