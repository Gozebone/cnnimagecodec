r"""Build all result tables from results/results_final.json.

Works on Windows and Linux:
    .venv/bin/python results/make_tables.py
    .venv\Scripts\python.exe results\make_tables.py

Raw tables use only measured values.  BD-Rate tables explicitly use PCHIP
interpolation of the mean baseline/final RD curves.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

BASE = Path(__file__).resolve().parent
JSON_PATH = BASE / "results_final.json"
B_VALUES = [1, 2, 3, 4]


def write_csv(name: str, header, rows) -> None:
    path = BASE / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", path)


def main() -> int:
    if not JSON_PATH.exists():
        print(f"error: {JSON_PATH} not found", file=sys.stderr)
        return 1
    data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    by_b = data["b"]

    # ------------------------------------------------------------------
    # 1. Raw long-format measurements: one row per image and b.
    # ------------------------------------------------------------------
    meas_header = ["image", "b", "bpp_baseline", "ssim_baseline",
                   "bpp_final", "ssim_final", "jpeg_bpp", "jpeg_ssim", "jpeg_q"]
    measurements = []
    for b in B_VALUES:
        d = by_b[str(b)]
        for i in range(20):
            j = d["jpeg"][i]
            measurements.append([
                i + 1, b,
                f"{d['bpp_baseline'][i]:.4f}", f"{d['ssim_baseline'][i]:.4f}",
                f"{d['bpp_final'][i]:.4f}", f"{d['ssim_final'][i]:.4f}",
                f"{j['bpp']:.4f}", f"{j['ssim']:.4f}", j["quality"],
            ])
    write_csv("measurements.csv", meas_header, measurements)

    # ------------------------------------------------------------------
    # 2. Means by b.
    # ------------------------------------------------------------------
    summary = []
    curve_b_base, curve_s_base, curve_b_final, curve_s_final = [], [], [], []
    for b in B_VALUES:
        d = by_b[str(b)]
        b0 = float(np.mean(d["bpp_baseline"]))
        s0 = float(np.mean(d["ssim_baseline"]))
        b1 = float(np.mean(d["bpp_final"]))
        s1 = float(np.mean(d["ssim_final"]))
        j0 = float(np.mean([x["bpp"] for x in d["jpeg"]]))
        j1 = float(np.mean([x["ssim"] for x in d["jpeg"]]))
        summary.append([b, f"{b0:.4f}", f"{s0:.4f}", f"{b1:.4f}", f"{s1:.4f}",
                        f"{100 * (1 - b1 / b0):.2f}", f"{s1 - s0:+.4f}",
                        f"{j0:.4f}", f"{j1:.4f}"])
        curve_b_base.append(b0); curve_s_base.append(s0)
        curve_b_final.append(b1); curve_s_final.append(s1)
    write_csv("summary_by_b.csv",
              ["b", "bpp_baseline", "ssim_baseline", "bpp_final", "ssim_final",
               "bpp_gain_pct", "dssim", "jpeg_bpp", "jpeg_ssim"], summary)

    # ------------------------------------------------------------------
    # 3. Per-b raw tables for all 20 images (measured values only).
    # ------------------------------------------------------------------
    per_b_header = ["image", "bpp_base", "bpp_final", "gain_pct",
                    "ssim_base", "ssim_final", "dssim",
                    "jpeg_bpp", "jpeg_ssim", "jpeg_q"]
    all_b_header = ["b"] + per_b_header
    all_b_rows = []
    for b in B_VALUES:
        d = by_b[str(b)]
        rows = []
        for i in range(20):
            j = d["jpeg"][i]
            b0 = float(d["bpp_baseline"][i]); b1 = float(d["bpp_final"][i])
            s0 = float(d["ssim_baseline"][i]); s1 = float(d["ssim_final"][i])
            rows.append([i + 1, f"{b0:.4f}", f"{b1:.4f}", f"{100 * (1 - b1 / b0):.2f}",
                         f"{s0:.4f}", f"{s1:.4f}", f"{s1 - s0:+.4f}",
                         f"{j['bpp']:.4f}", f"{j['ssim']:.4f}", j["quality"]])
            all_b_rows.append([b] + rows[-1])
        b0m = float(np.mean(d["bpp_baseline"])); b1m = float(np.mean(d["bpp_final"]))
        s0m = float(np.mean(d["ssim_baseline"])); s1m = float(np.mean(d["ssim_final"]))
        j0m = float(np.mean([x["bpp"] for x in d["jpeg"]]))
        j1m = float(np.mean([x["ssim"] for x in d["jpeg"]]))
        avg = ["average", f"{b0m:.4f}", f"{b1m:.4f}", f"{100 * (1 - b1m / b0m):.2f}",
               f"{s0m:.4f}", f"{s1m:.4f}", f"{s1m - s0m:+.4f}",
               f"{j0m:.4f}", f"{j1m:.4f}", "0"]
        rows.append(avg)
        all_b_rows.append([b] + avg)
        write_csv(f"table_b{b}.csv", per_b_header, rows)
    write_csv("table_all_b.csv", all_b_header, all_b_rows)

    # ------------------------------------------------------------------
    # 4. Mean RD curves and matched-SSIM rates (PCHIP, explicitly derived).
    # ------------------------------------------------------------------
    P0 = np.array(curve_s_base, dtype=float)
    R0 = np.array(curve_b_base, dtype=float)
    P1 = np.array(curve_s_final, dtype=float)
    R1 = np.array(curve_b_final, dtype=float)
    logR0 = PchipInterpolator(P0, np.log(R0))
    logR1 = PchipInterpolator(P1, np.log(R1))

    curve_rows = []
    for b, r0, s0, r1, s1 in zip(B_VALUES, R0, P0, R1, P1):
        if P0.min() <= s1 <= P0.max():
            rb = float(np.exp(logR0(s1)))
            saving = 100 * (1 - r1 / rb)
            curve_rows.append([b, f"{r0:.4f}", f"{s0:.4f}", f"{r1:.4f}",
                               f"{s1:.4f}", f"{rb:.4f}", f"{saving:.2f}", "PCHIP"])
        else:
            curve_rows.append([b, f"{r0:.4f}", f"{s0:.4f}", f"{r1:.4f}",
                               f"{s1:.4f}", "N/A", "N/A",
                               "N/A: final SSIM above baseline max"])
    write_csv("bd_rate_curve.csv",
              ["b", "bpp_base", "ssim_base", "bpp_final", "ssim_final",
               "baseline_bpp_at_final_ssim", "saving_pct", "method"], curve_rows)

    # Common SSIM interval and PCHIP integration.
    lo = max(float(P0.min()), float(P1.min()))
    hi = min(float(P0.max()), float(P1.max()))
    x = np.linspace(lo, hi, 20001)
    l0 = logR0(x)
    l1 = logR1(x)
    avg_log0 = float(np.mean(l0))
    avg_log1 = float(np.mean(l1))
    avg_diff = float(np.mean(l1 - l0))
    bd_common = 100 * (1 - np.exp(avg_diff))

    R0g = np.exp(l0)
    R1g = np.exp(l1)
    mask = (R0g >= 0.2) & (R0g <= 0.9) & (R1g >= 0.2) & (R1g <= 0.9)
    avg_diff_range = float(np.mean(np.log(R1g[mask]) - np.log(R0g[mask])))
    bd_range = 100 * (1 - np.exp(avg_diff_range))

    steps = [
        [1, "SSIM common min", f"{lo:.6f}"],
        [2, "SSIM common max", f"{hi:.6f}"],
        [3, "mean log(bpp) baseline common SSIM", f"{avg_log0:.8f}"],
        [4, "mean log(bpp) final common SSIM", f"{avg_log1:.8f}"],
        [5, "mean log ratio (final - baseline)", f"{avg_diff:.8f}"],
        [6, "BD-Rate common SSIM range PCHIP percent", f"{bd_common:.2f}"],
        [7, "bpp range lower bound", "0.2"],
        [8, "bpp range upper bound", "0.9"],
        [9, "mean log ratio in bpp range", f"{avg_diff_range:.8f}"],
        [10, "BD-Rate bpp 0.2-0.9 PCHIP percent", f"{bd_range:.2f}"],
    ]
    write_csv("bd_rate_steps.csv", ["step", "description", "value"], steps)

    # Dense integration artifact (101 rows).
    xd = np.linspace(lo, hi, 101)
    ld0 = logR0(xd)
    ld1 = logR1(xd)
    integral_rows = [
        [f"{s:.6f}", f"{np.exp(a):.6f}", f"{np.exp(b):.6f}", f"{b - a:+.8f}"]
        for s, a, b in zip(xd, ld0, ld1)
    ]
    write_csv("bd_rate_integral.csv",
              ["ssim", "bpp_base_pchip", "bpp_final_pchip", "log_ratio"], integral_rows)

    # Cross-check against the source JSON (if the fields are present).
    expected_common = data.get("summary", {}).get("bd_rate_pchip")
    expected_range = data.get("summary", {}).get("bd_rate_pchip_range")
    print(f"computed BD-Rate: common={bd_common:.2f}%, bpp 0.2-0.9={bd_range:.2f}%")
    if expected_common is not None:
        print(f"JSON BD-Rate common: {expected_common:.2f}%")
    if expected_range is not None:
        print(f"JSON BD-Rate range:  {expected_range:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
