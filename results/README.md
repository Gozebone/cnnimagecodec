# Результаты оценки

Все таблицы строятся скриптом `make_tables.py` из `results_final.json`:

```bash
# Linux / macOS
.venv/bin/python results/make_tables.py

# Windows
.venv\Scripts\python.exe results\make_tables.py
```

## Файлы

### Сырые измерения

- `measurements.csv` — 80 строк: 20 изображений × `b=1..4`.
  - `image` — номер изображения `1..20`;
  - `b` — число бит на коэффициент;
  - `bpp_baseline`, `ssim_baseline` — baseline AE;
  - `bpp_final`, `ssim_final` — финальный кодек;
  - `jpeg_bpp`, `jpeg_ssim`, `jpeg_q` — JPEG, подобранный под bpp.

- `table_b1.csv` … `table_b4.csv` — те же измерения по каждому `b`
  отдельно, плюс строка `average`.
- `table_all_b.csv` — все измерения в одной таблице с колонкой `b`.

### Сводка

- `summary_by_b.csv` — средние по 20 изображениям для каждого `b`:
  `bpp_baseline`, `ssim_baseline`, `bpp_final`, `ssim_final`,
  `bpp_gain_pct`, `dssim`, `jpeg_bpp`, `jpeg_ssim`.

### BD-Rate

- `bd_rate_curve.csv` — средние RD-точки и оценка baseline bpp при SSIM
  финального кодека. В колонке `method` явно указано `PCHIP`.
- `bd_rate_steps.csv` — пошаговый расчёт BD-Rate:
  - общий диапазон SSIM;
  - средние логарифмы bpp;
  - средняя разница логарифмов;
  - BD-Rate по общему диапазону SSIM — 12.12%;
  - BD-Rate в диапазоне bpp 0.2–0.9 — 13.02%.
- `bd_rate_integral.csv` — 101 точка интегрирования:
  `ssim`, `bpp_base_pchip`, `bpp_final_pchip`, `log_ratio`.

`results_final.json` — исходные сохранённые результаты прогона; таблицы
не используют промежуточные JSON-файлы, кроме него.
