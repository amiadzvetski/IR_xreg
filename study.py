"""Run the X-ray shift and gantry-tilt study using the workflow registration code."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import SimpleITK as sitk

from registration import (Backend, Case, Projection, Reference, apply, backend_arguments, field, fit_batch,
                          numbers, prepare_backend, reference_hu, rigid, tracking_start)

METHODS = {"xreg": "xReg", "guided": "xReg + OptiTrack", "optitrack": "OptiTrack"}
REAL_XRAY = (1.0, 0.30, 0.18)
CBCT_REF = (0.05, 0.70, 0.94)
POINT_COUNT = 629


def reference_grid(image: sitk.Image) -> np.ndarray:
    # Sample the central reference anatomy in physical coordinates. This grid is only for evaluation.
    axes = [np.linspace(0.25 * (size - 1), 0.75 * (size - 1), 21) for size in image.GetSize()]
    indices = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    x, y, z = np.rint(indices).astype(int).T
    support = sitk.GetArrayViewFromImage(image)[z, y, x] > -500
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    return np.asarray(image.GetOrigin()) + (indices[support] * image.GetSpacing()) @ direction.T


def comparator_points(grid: np.ndarray, comparison: np.ndarray, target_cbct: Path) -> np.ndarray:
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(target_cbct))
    reader.ReadImageInformation()
    direction = np.asarray(reader.GetDirection()).reshape(3, 3)
    indices = (apply(comparison, grid) - reader.GetOrigin()) @ direction / reader.GetSpacing()
    valid = grid[((indices >= 0) & (indices <= np.asarray(reader.GetSize()) - 1)).all(axis=1)]
    if len(valid) < POINT_COUNT:
        raise ValueError(f"Only {len(valid)} shared comparison points for {target_cbct}")
    return valid[np.random.default_rng(131).choice(len(valid), POINT_COUNT, replace=False)]


def measure_tracker(reference: Reference, case: Case, repeats=31):
    """Time two cached ORA XML reads plus pose computation, with the reference already loaded."""
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        refreshed = Case(tuple(Projection.load(p.image) for p in case.projections), case.imaging_to_pcs)
        result = tracking_start(reference, refreshed)
        elapsed.append(1000 * (perf_counter() - start))
    return result, median(elapsed)


def score_fit(row: dict, matrix: np.ndarray, points, target) -> None:
    row["reference_to_case"] = json.dumps(matrix.tolist(), separators=(",", ":"))
    if points is not None:
        errors = np.linalg.norm(apply(matrix, points) - target, axis=1)
        row["mean_3d_error_mm"] = float(errors.mean())
        row["p95_3d_error_mm"] = float(np.percentile(errors, 95))


def render_scores(backend: Backend, work: Path, case_count: int, poses: list[dict], save_images: bool):
    output = work / "projections"
    output.mkdir()
    manifest = []
    for case_index, methods in enumerate(poses):
        for view in (2 * case_index, 2 * case_index + 1):
            manifest.extend(f"{method}-{view} {view} {numbers(pose)}" for method, pose in methods.items())
    if not manifest:
        return output, {}
    (output / "qc_views.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
    backend.run(work, 2 * case_count, output, "--render-batch-score" if save_images else "--score-batch")
    scores = {}
    for entry in (output / "pgncc.tsv").read_text(encoding="ascii").splitlines():
        key, cost = entry.split()
        value = 1 - float(cost)  # xReg's cost is 1 minus patch gradient correlation.
        scores[key] = value if np.isfinite(value) else None
    if len(scores) != len(manifest):
        raise RuntimeError("The xReg backend returned an incomplete set of projection scores.")
    return output, scores


def projection_pixels(folder: Path, key: str) -> np.ndarray:
    image = sitk.ReadImage(str(folder / (key + ".mha")))
    return sitk.GetArrayFromImage(image)


def blend(measured: np.ndarray, drr: np.ndarray, measured_window, drr_window) -> np.ndarray:
    def scale(pixels, window):
        low, high = window
        return np.clip((pixels - low) / max(high - low, 1e-8), 0, 1)[..., None]
    return np.clip(0.07 + 0.82 * (scale(measured, measured_window) * REAL_XRAY
                                 + scale(drr, drr_window) * CBCT_REF), 0, 1)


def overlays(output: Path, projections: Path, rows: list[dict], poses: list[dict], dataset: str) -> None:
    for group in dict.fromkeys(row["group"] for row in rows):
        members = [i for i, row in enumerate(rows) if row["group"] == group]
        for angle_index, angle in enumerate((0, 90)):
            height = 1.4 + 2.3 * len(members)
            fig, axes = plt.subplots(len(members), 3, squeeze=False, figsize=(10.5, height), facecolor="#f5f7fa")
            fig.subplots_adjust(left=0.16, right=0.965, top=1 - 0.9 / height, bottom=0.55 / height, wspace=0.10, hspace=0.12)
            heading = {"shifts": "Translation cases", "tilts": "Gantry tilt"}.get(group, group)
            fig.text(0.045, 1 - 0.21 / height, f"{dataset} · {heading} · {angle}°", fontsize=18, va="top", weight="bold")
            for plot_row, case_index in enumerate(members):
                view = 2 * case_index + angle_index
                measured = projection_pixels(projections, f"measured-{view}")
                drrs = {method: projection_pixels(projections, f"{method}-{view}") for method in poses[case_index]}
                measured_window = np.percentile(measured, [1, 99.7])
                drr_window = np.percentile(np.concatenate([image.ravel() for image in drrs.values()]), [1, 99.7]) if drrs else None
                for axis, method in zip(axes[plot_row], METHODS):
                    axis.set_axis_off()
                    if method in drrs:
                        axis.imshow(blend(measured, drrs[method], measured_window, drr_window), interpolation="antialiased")
                    else:
                        axis.text(0.5, 0.5, "Unavailable", transform=axis.transAxes, ha="center", va="center")
                axis = axes[plot_row, 0]
                axis.text(-0.06, 0.5, rows[case_index]["label"], transform=axis.transAxes, ha="right", va="center", weight="bold")
            for axis, name in zip(axes[0], METHODS.values()):
                axis.set_title(name, fontsize=11, weight="bold")
            fig.legend(handles=[Line2D([0], [0], color=REAL_XRAY, lw=3, label="real xray"),
                                Line2D([0], [0], color=CBCT_REF, lw=3, label="CBCT ref")],
                       loc="lower center", bbox_to_anchor=(0.5, 0.18 / height), frameon=False, ncols=2, fontsize=9)
            fig.savefig(output / f"{group}_overlay_{angle:02d}deg.png", dpi=145)
            plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_study(config: dict, cases: list[dict], root: Path, output: Path, backend: Backend,
              repeats: int, save_images: bool) -> None:
    root = root / config["folder"]
    reference = Reference.load(root / config["reference"])
    prepared = [Case.load([root / path for path in row["projections"]], reference, root / row["case_geometry"]) for row in cases]
    image = reference_hu(reference)
    grid = reference_grid(image)
    center = np.asarray(image.TransformContinuousIndexToPhysicalPoint([size / 2 for size in image.GetSize()]))
    tracker, tracking_times, tracker_errors = {}, {}, {}
    for i, (row, case) in enumerate(zip(cases, prepared)):
        try:
            tracker[i], tracking_times[i] = measure_tracker(reference, case)
        except ValueError as error:
            tracker_errors[i] = str(error)
        print(f"{config['id']} / {row['name']}: {case.projections[0].angle_deg:.2f}°, {case.projections[1].angle_deg:.2f}°", flush=True)

    requests = {}
    for trial in range(1, repeats + 1):
        indices = range(len(cases)) if trial % 2 else range(len(cases) - 1, -1, -1)
        for i in indices:
            methods = [("xreg", np.eye(4))]
            if i in tracker:
                methods.append(("guided", tracker[i].reference_to_case))
            if (i + trial) % 2:
                methods.reverse()
            requests.update({f"case{i}-{name}-r{trial}": (i, start) for name, start in methods})

    with TemporaryDirectory(prefix="xreg-study-") as temporary:
        work = Path(temporary)
        prepare_backend(reference, prepared, work, volume=image)
        del image
        fits = fit_batch(backend, work, len(cases), requests)
        summaries, runs, display_poses = [], [], []
        for i, (info, case) in enumerate(zip(cases, prepared)):
            comparison = info.get("comparison_reference_to_case")
            points, target = None, None
            row = {"case": info["name"], "label": info["label"], "group": info["group"], "needle": info["needle"],
                   "actual_angle_view1_deg": case.projections[0].angle_deg, "actual_angle_view2_deg": case.projections[1].angle_deg,
                   "gantry_tilt_deg": float(field(case.projections[0].xml, ".//tilt_deg")),
                   "comparison_points": 0, "xreg_trials": repeats}
            if comparison is not None:
                comparison = rigid(comparison, info["name"])
                points = comparator_points(grid, comparison, root / info["case_geometry"])
                target = apply(comparison, points)
                row["comparison_points"] = len(points)
                row.update({f"comparison_center_shift_{axis}_mm": float(value)
                            for axis, value in zip("xyz", apply(comparison, center) - center)})

            base = {"case": info["name"], "group": info["group"]}
            representative, poses = {}, {}
            for method in METHODS:
                successes = []
                for trial in (range(1, repeats + 1) if method != "optitrack" else (1,)):
                    detail = {**base, "method": METHODS[method], "run": trial}
                    status = "failed"
                    if method == "optitrack":
                        error = tracker_errors.get(i)
                        fit = tracker[i].reference_to_case if i in tracker else None
                        detail["optitrack_ms"] = tracking_times.get(i)
                    elif (key := f"case{i}-{method}-r{trial}") in fits:
                        estimate = fits[key]
                        fit, error = estimate.reference_to_case, estimate.error
                        detail["xreg_seconds"] = estimate.seconds
                    else:
                        fit, error = None, tracker_errors[i]
                        status = "skipped"
                    detail["status"] = "ok" if fit is not None else status
                    detail["error"] = error
                    if fit is not None:
                        score_fit(detail, fit, points, target)
                        successes.append((detail, fit))
                    runs.append(detail)

                row[f"{method}_successful_runs"] = len(successes)
                if not successes:
                    continue
                details = [entry for entry, _ in successes]
                runtime_key = "optitrack_ms" if method == "optitrack" else "xreg_seconds"
                units = "ms" if method == "optitrack" else "seconds"
                row[f"{method}_median_{units}"] = median(entry[runtime_key] for entry in details)
                if points is not None:
                    errors = [entry["mean_3d_error_mm"] for entry in details]
                    row[f"{method}_median_error_mm"] = median(errors)
                    row[f"{method}_max_error_mm"] = max(errors)
                if method == "xreg":
                    selected = max(successes, key=lambda item: item[0].get("mean_3d_error_mm", 0))
                else:
                    selected = next((item for item in successes if item[0]["run"] == representative.get("xreg")), successes[0])
                representative[method] = row[f"{method}_overlay_run"] = selected[0]["run"]
                poses[method] = selected[1]
            if i in tracker:
                row.update(optitrack_body_id=tracker[i].body_id, optitrack_pair_motion_mm=tracker[i].pair_motion_mm,
                           optitrack_pair_rotation_deg=tracker[i].pair_rotation_deg)
            summaries.append(row)
            display_poses.append(poses)

        projections, scores = render_scores(backend, work, len(cases), display_poses, save_images)
        for i, row in enumerate(summaries):
            for method in METHODS:
                for view in (0, 1):
                    row[f"{method}_overlay_pgncc_view{view + 1}"] = scores.get(f"{method}-{2 * i + view}")
        write_csv(output / "results.csv", summaries)
        write_csv(output / "runs.csv", runs)
        if save_images and scores:
            overlays(output, projections, summaries, display_poses, config["folder"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Parent directory of the study datasets")
    parser.add_argument("--output", type=Path, required=True, help="Write each selected dataset into a new subdirectory")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("study_cases.json"))
    parser.add_argument("--dataset", action="append", help="Dataset ID from the manifest, repeatable (default: all)")
    parser.add_argument("--group", action="append", help="Case group from the manifest, repeatable (default: all)")
    parser.add_argument("--case", action="append", help="Exact case name from the manifest, repeatable (default: all)")
    parser.add_argument("--repeats", type=int, default=3, help="xReg runs per case and initialization")
    parser.add_argument("--no-overlays", action="store_true", help="Keep scores and CSVs, skip PNG overlays")
    backend_arguments(parser)
    args = parser.parse_args()
    if args.repeats < 1 or not args.backend:
        parser.error("Provide a positive number of repeats and --backend or XREG_BACKEND.")
    try:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
        selected = [(ds, [case for case in ds["cases"] if (not args.group or case["group"] in args.group)
                          and (not args.case or case["name"] in args.case)])
                    for ds in manifest["datasets"] if not args.dataset or ds["id"] in args.dataset]
        selected = [(config, cases) for config, cases in selected if cases]
        if not selected:
            raise ValueError("No cases match the filters.")
        args.output.mkdir(parents=True, exist_ok=True)
        backend = Backend(args.backend, tuple(args.runtime_dir), args.timeout, show_progress=True)
        for config, cases in selected:
            destination = args.output / config["id"]
            if destination.exists():
                raise FileExistsError(f"Study output already exists: {destination}")
            with TemporaryDirectory(prefix="study-", dir=args.output) as temporary:
                staging = Path(temporary) / config["id"]
                staging.mkdir()
                run_study(config, cases, args.data_root, staging, backend, args.repeats, not args.no_overlays)
                staging.rename(destination)
            print(f"Results written to {destination}", flush=True)
    except (OSError, RuntimeError, ValueError, ET.ParseError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Study failed: {error}\n")


if __name__ == "__main__":
    main()
