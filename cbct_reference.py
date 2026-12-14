
"""Estimate an independent rigid reference pose from two CT or ORA CBCT volumes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import binary_dilation, map_coordinates
import SimpleITK as sitk


def load_volume(path: Path):
    image = sitk.ReadImage(str(path), sitk.sitkFloat32)
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a scalar 3D CT image: {path}")
    metadata = path.with_suffix(".ora.xml")
    tilt = None
    if metadata.is_file():
        xml = ET.parse(metadata).getroot()
        slope, intercept = xml.findtext(".//Rescale_Slope"), xml.findtext(".//Rescale_Intercept")
        if slope is None or intercept is None:
            raise ValueError(f"Missing intensity scale in {metadata}")
        image = image * float(slope) + float(intercept)
        tilt_value = xml.findtext(".//tilt_deg")
        tilt = float(tilt_value) if tilt_value else None
    # Use physical coordinates and comparable sampling without changing either source scan.
    factors = [max(1, round(1.2 / step)) for step in image.GetSpacing()]
    if min(image.GetSize()) < 4:
        raise ValueError(f"Insufficient 3D coverage: {path}")
    image = sitk.Shrink(sitk.SmoothingRecursiveGaussian(image, 0.55), factors)
    return sitk.Clamp(image, lowerBound=-450, upperBound=1400), tilt


def center_of(image):
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(
        [(size - 1) / 2 for size in image.GetSize()]
    ))


def foreground(image, min_hu):
    values = sitk.GetArrayViewFromImage(image)
    mask_array = binary_dilation(values > min_hu, iterations=3)
    # Keep interpolation away from reconstruction boundaries.
    for axis in range(3):
        border = np.moveaxis(mask_array, axis, 0)
        border[:3] = border[-3:] = False
    if mask_array.sum() < 500:
        raise ValueError("Too little foreground in the current CT for rigid registration.")
    mask = sitk.GetImageFromArray(mask_array.astype(np.uint8))
    mask.CopyInformation(image)
    zyx = np.argwhere(mask_array)
    sample = np.random.default_rng(131).choice(len(zyx), min(6000, len(zyx)), replace=False)
    z, y, x = zyx[sample].T
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    points = (np.stack((x, y, z), axis=1) * image.GetSpacing()) @ direction.T + image.GetOrigin()
    return mask, points, values[z, y, x].astype(float)


def translation_grid(radii, step):
    axes = [np.arange(-radius, radius + 1e-8, step) for radius in radii]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def score_translations(moving, points, fixed_values, shifts):
    direction = np.asarray(moving.GetDirection()).reshape(3, 3)
    spacing = np.asarray(moving.GetSpacing())
    indices = ((points - moving.GetOrigin()) @ direction / spacing)[:, ::-1].T
    offsets = (shifts @ direction / spacing)[:, ::-1].T
    voxels = sitk.GetArrayViewFromImage(moving)
    scores = []
    for batch in np.array_split(offsets, (offsets.shape[1] + 47) // 48, axis=1):
        values = map_coordinates(voxels, indices[:, None, :] + batch[:, :, None],
                                 order=1, mode="constant", cval=np.nan, prefilter=False)
        valid = np.isfinite(values)
        counts = valid.sum(axis=1)
        coverage = counts / len(fixed_values)
        moving_values = np.nan_to_num(values).astype(float)
        fixed = fixed_values * valid
        fixed -= (fixed.sum(axis=1) / counts.clip(min=1))[:, None] * valid
        moving_values -= (moving_values.sum(axis=1) / counts.clip(min=1))[:, None] * valid
        cross = np.einsum("ij,ij->i", fixed, moving_values)
        norm = np.linalg.norm(fixed, axis=1) * np.linalg.norm(moving_values, axis=1)
        correlation = np.divide(cross, norm, out=np.full_like(cross, -np.inf),
                                where=(coverage >= 0.40) & (norm > 0))
        scores.extend(correlation - 0.15 * (1 - coverage))
    return np.asarray(scores)


def starting_poses(fixed, moving, points, values, tilt):
    center = center_of(fixed)
    centers_offset = center_of(moving) - center
    angles = (0, -tilt, tilt) if abs(tilt) > 1 else (0,)
    shifts = translation_grid((135, 120 if len(angles) > 1 else 60, 180), 15)
    shifts = np.unique(np.vstack((shifts, centers_offset)), axis=0)
    nearby = translation_grid((10, 10, 10), 5)
    starts = []
    for angle in angles:
        transform = sitk.Euler3DTransform(center.tolist(), np.deg2rad(angle), 0.0, 0.0)
        rotation = np.asarray(transform.GetMatrix()).reshape(3, 3)
        rotated = (points - center) @ rotation.T + center
        coarse = score_translations(moving, rotated, values, shifts)
        chosen = []
        for index in np.argsort(coarse)[::-1]:
            if not np.isfinite(coarse[index]):
                break
            shift = shifts[index]
            if any(np.linalg.norm(shift - prior) < 22 for prior in chosen):
                continue
            chosen.append(shift)
            local = shift + nearby
            scores = score_translations(moving, rotated, values, local)
            best = int(np.argmax(scores))
            starts.append((float(scores[best]), angle, local[best]))
            if len(chosen) == 2:
                break
    return sorted(starts, key=lambda row: row[0], reverse=True)[:3]


def optimize(fixed, moving, mask, angle, shift):
    transform = sitk.Euler3DTransform(center_of(fixed).tolist(), np.deg2rad(angle), 0.0, 0.0, shift.tolist())
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsCorrelation()
    method.SetMetricFixedMask(mask)
    method.SetMetricSamplingStrategy(method.REGULAR)
    method.SetMetricSamplingPercentage(0.35, 131)
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=3, minStep=0.01, numberOfIterations=150,
        relaxationFactor=0.5, gradientMagnitudeTolerance=1e-6,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([3, 2, 1])
    method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)
    return transform


def overlap_score(fixed, moving, mask, transform):
    # The moving volume was clamped to at least -450 HU. -1000 is outside its FOV.
    warped = sitk.Resample(moving, fixed, transform, sitk.sitkLinear, -1000)
    actual = sitk.GetArrayViewFromImage(fixed)
    mapped = sitk.GetArrayViewFromImage(warped)
    region = sitk.GetArrayViewFromImage(mask) > 0
    overlap = region & (mapped > -999)
    fraction = float(overlap.sum() / region.sum())
    if overlap.sum() < 2:
        return float("nan"), fraction
    a, b = actual[overlap], mapped[overlap]
    if not (a.std() > 0 and b.std() > 0):
        return float("nan"), fraction
    return float(np.corrcoef(a, b)[0, 1]), fraction


def matrix_from(transform):
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(transform.GetMatrix()).reshape(3, 3)
    matrix[:3, 3] = transform.TransformPoint((0.0, 0.0, 0.0))
    return matrix


def register_cbct_reference(reference: Path, current: Path, *, foreground_hu: float = -220):
    """Output a candidate reference-to-case pose in physical millimeters."""
    moving, ref_tilt = load_volume(reference)
    fixed, case_tilt = load_volume(current)
    tilt = case_tilt - ref_tilt if case_tilt is not None and ref_tilt is not None else 0
    mask, points, values = foreground(fixed, foreground_hu)
    starts = starting_poses(fixed, moving, points, values, tilt)
    results, failed_starts = [], []
    for _, angle, shift in starts:
        try:
            fit = optimize(fixed, moving, mask, angle, shift)
            ncc, overlap = overlap_score(fixed, moving, mask, fit)
        except RuntimeError as error:
            failed_starts.append(str(error).splitlines()[-1])
            continue
        if np.isfinite(ncc) and overlap >= 0.40:
            inverse = matrix_from(fit)
            results.append((ncc - 0.15 * (1 - overlap), ncc, overlap, inverse))
    if not results:
        raise RuntimeError(f"No usable rigid pose after {len(starts)} initialization attempts.")
    _, ncc, overlap, inverse = max(results, key=lambda result: result[0])
    # SimpleITK's fixed-to-moving transform maps case to reference here.
    matrix = np.linalg.inv(inverse)
    return {
        "reference_cbct": str(reference), "current_cbct": str(current),
        "reference_to_case": matrix.tolist(), "case_to_reference": inverse.tolist(),
        "qc_status": "passed_screening" if ncc >= 0.78 and overlap >= 0.65 else "review_required",
        "overlap_foreground_fraction": overlap, "overlap_ncc": ncc,
        "valid_starts": len(results), "attempted_starts": len(starts), "optimization_errors": failed_starts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Original CT or CBCT")
    parser.add_argument("--current", type=Path, required=True, help="Current volume of the same rigid anatomy")
    parser.add_argument("--foreground-hu", type=float, default=-220, help="Lower threshold for the automatic current-CT ROI")
    parser.add_argument("--output", type=Path, help="Write the result JSON to this file (default: stdout)")
    args = parser.parse_args()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
    try:
        result = register_cbct_reference(args.reference, args.current, foreground_hu=args.foreground_hu)
    except (OSError, ValueError, RuntimeError, ET.ParseError) as error:
        parser.exit(1, f"CBCT registration failed: {error}\n")
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

