"""Write calculated T, Ro and inverse basal flux on the original XLSX geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from openpyxl import Workbook
import pandas as pd

from basin_data import _layer_sort_key


def export_solution(geometry, forward: Path, directory: Path, flux: Path | None) -> None:
    layer_ids = {name: i + 1 for i, name in enumerate(sorted(geometry, key=_layer_sort_key))}
    fields = pd.read_csv(forward / "fields.csv", float_precision="round_trip")
    fields = fields.set_index(["age_ma", "layer_id", "x"])
    outputs = [("Temperature.xlsx", "temperature", "Celsius"),
               ("Sweeney_Burnham_1990_EASY_Ro.xlsx", "reflectance", "%Ro")]
    if flux is not None:
        parameters = pd.read_csv(flux).iloc[::-1]
        outputs.append(("Heat_Flow_Basal.xlsx", "flux", "mW/m^2"))
    directory.mkdir(parents=True, exist_ok=True)
    for filename, quantity, unit in outputs:
        workbook = Workbook(write_only=True)
        for name, source in geometry.items():
            frame = source.iloc[:, :5]
            if quantity == "flux":
                q = np.interp(frame.iloc[:, 1], parameters.age_ma, parameters.basal_heat_flux_mw_m2)
                values = np.column_stack((q, q, q))
            else:
                index = pd.MultiIndex.from_arrays(
                    [frame.iloc[:, 1], np.full(len(frame), layer_ids[name]), frame.iloc[:, 0]])
                columns = [f"{quantity}_{part}" for part in ("top", "bottom", "average")]
                values = fields.loc[index, columns].to_numpy()
            sheet = workbook.create_sheet(name)
            sheet.append([*frame.columns, *(f"{part} [{unit}]" for part in ("Top", "Bot", "Aver"))])
            for coordinates, calculated in zip(frame.itertuples(index=False, name=None), values, strict=True):
                sheet.append((*coordinates, *calculated))
        workbook.save(directory / filename)
        print(directory / filename)


def export_results(data_dir: Path, directory: Path, inverse: bool = False, *,
                   organized: bool = False, read_layers=None) -> None:
    path = data_dir / "Depth.xlsx"
    geometry = read_layers(path) if read_layers else pd.read_excel(path, sheet_name=None)
    internal = directory / "internal" if organized else directory
    if inverse:
        if organized:
            export_solution(geometry, internal / "initial_forward", directory / "initial_solution",
                            internal / "initial_parameters.csv")
        final = directory / "final_solution" if organized else directory
        export_solution(geometry, internal / "forward", final, internal / "parameters.csv")
    else:
        export_solution(geometry, internal, directory, None)

    if organized:
        entries = [line.split("=", 1) for line in (internal / "summary.txt").read_text().splitlines()]
        marker = "termination" if inverse else "timesteps"
        split = next(i for i, (key, _) in enumerate(entries) if key == marker)
        settings, results = dict(entries[:split]), dict(entries[split:])
        results["status"] = "error" if results.get("termination") == "optimizer_failed" else "success"
        (internal / "configuration.json").write_text(json.dumps(settings, indent=2) + "\n")
        (internal / "status.json").write_text(json.dumps(results, indent=2) + "\n")
        directories = (internal, internal / "initial_forward", internal / "forward") if inverse else (internal,)
        for folder in directories:
            for name in ("summary.txt", "epochs.csv", "timesteps.csv"):
                (folder / name).unlink(missing_ok=True)
        if inverse:
            (internal / "observations.csv").unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Original XLSX input directory")
    parser.add_argument("directory", type=Path, help="Calculation output directory")
    parser.add_argument("--inverse", action="store_true", help="Export forward/ fields and fitted q")
    parser.add_argument("--organized", action="store_true", help="Read solver files from internal/")
    args = parser.parse_args()
    export_results(args.data_dir, args.directory, args.inverse, organized=args.organized)


if __name__ == "__main__":
    main()
