"""Reusable ORA CBCT-to-X-ray registration and OptiTrack initialization."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np
import SimpleITK as sitk
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Reference:
    image: Path
    xml: ET.Element
    imaging_to_pcs: np.ndarray

    @classmethod
    def load(cls, image: Path) -> Reference:
        image = resolve_reference(image)
        xml = read_xml(image)
        return cls(image, xml, imaging_to_pcs(xml))


@dataclass(frozen=True)
class Projection:
    image: Path
    xml: ET.Element
    angle_deg: float

    @classmethod
    def load(cls, image: Path) -> Projection:
        image = Path(image)
        xml = read_xml(image)
        if field(xml, ".//xrayhaspuls") != "1":
            raise ValueError(f"Projection was not exposed: {image}")
        return cls(image, xml, float(field(xml, ".//sourceposition_physical_deg")) % 360)


@dataclass(frozen=True)
class Case:
    projections: tuple[Projection, Projection]
    imaging_to_pcs: np.ndarray

    @classmethod
    def load(cls, projections, reference: Reference, geometry: Path | None = None) -> Case:
        if isinstance(projections, (str, Path)):
            frames = select_views(Path(projections))
        else:
            frames = tuple(p if isinstance(p, Projection) else Projection.load(p) for p in projections)
        if len(frames) != 2 or frames[0].image.resolve() == frames[1].image.resolve():
            raise ValueError("Two distinct projections are required.")
        # A workflow with planars only can use the reference scanner's PCS axis convention.
        basis = imaging_to_pcs(read_xml(geometry)) if geometry is not None else reference.imaging_to_pcs
        return cls(frames, basis)


@dataclass(frozen=True)
class TrackingStart:
    reference_to_case: np.ndarray
    body_id: int
    seconds: float
    pair_motion_mm: float
    pair_rotation_deg: float


@dataclass(frozen=True)
class Fit:
    seconds: float
    reference_to_case: np.ndarray | None = None
    error: str | None = None


@dataclass(frozen=True)
class RegistrationResult:
    method: str
    reference_to_case: np.ndarray
    initial_reference_to_case: np.ndarray
    xreg_seconds: float | None
    tracking: TrackingStart | None
    wall_seconds: float

    @property
    def case_to_reference(self) -> np.ndarray:
        return np.linalg.inv(self.reference_to_case)


@dataclass(frozen=True)
class Backend:
    executable: Path
    runtime_dirs: tuple[Path, ...] = ()
    timeout: float = 1800
    show_progress: bool = False

    def run(self, work: Path, view_count: int, output: Path, mode: str) -> None:
        env = os.environ.copy()
        if self.runtime_dirs:
            env["PATH"] = os.pathsep.join([*(str(Path(p).resolve()) for p in self.runtime_dirs), env.get("PATH", "")])
        executable = Path(self.executable).resolve(strict=True)
        command = [str(executable), str(work / "reference_hu.mha"), str(work / "views"),
                   str(view_count), str(output), mode]
        result = subprocess.run(command, env=env, stdout=None if self.show_progress else subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, errors="replace", timeout=self.timeout)
        if result.returncode:
            raise RuntimeError(f"xReg exited with code {result.returncode}:\n{result.stdout or ''}{result.stderr}")


def read_xml(image: Path) -> ET.Element:
    path = Path(image)
    sidecar = path if path.name.lower().endswith(".ora.xml") else path.with_suffix(".ora.xml")
    return ET.parse(sidecar).getroot()


def field(xml: ET.Element, xpath: str) -> str:
    value = xml.findtext(xpath)
    if not value or not value.strip():
        raise ValueError(f"Missing ORA XML field {xpath}")
    return value.strip()


def vector(xml: ET.Element, xpath: str, count: int) -> np.ndarray:
    values = np.asarray([float(value) for value in field(xml, xpath).split(",")])
    if values.size != count or not np.isfinite(values).all():
        raise ValueError(f"Expected {count} finite values in ORA XML field {xpath}")
    return values


def rigid(matrix, label: str, atol=1e-5) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=atol, rtol=0)):
        raise ValueError(f"Invalid rigid transform: {label}")
    basis = matrix[:3, :3]
    if not (np.allclose(basis.T @ basis, np.eye(3), atol=atol, rtol=0)
            and np.isclose(np.linalg.det(basis), 1, atol=atol, rtol=0)):
        raise ValueError(f"Invalid rotation in {label}")
    return matrix


def imaging_to_pcs(xml: ET.Element) -> np.ndarray:
    return rigid(vector(xml, ".//ttcs_to_pcs_transform", 16).reshape(4, 4), "TTCS to PCS")


def resolve_reference(path: Path) -> Path:
    """Resolve a file or a folder containing a single ORA CBCT reconstruction."""
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Reference file or folder does not exist: {path}")
    direct = path / "CBCT.mhd"
    if direct.is_file():
        return direct
    # ORA may place alternate reconstructions below recon/Original or recon/no3DInpainting.
    reconstructions = sorted(path.rglob("recon/CBCT.mhd")) or sorted(path.rglob("CBCT.mhd"))
    if len(reconstructions) != 1:
        raise ValueError(f"Expected one CBCT.mhd under {path}, found {len(reconstructions)}. "
                         "Pass the exact reconstruction file to --reference.")
    return reconstructions[0]


def select_views(series: Path, angles=(0.0, 90.0), tolerance_deg=5.0) -> tuple[Projection, Projection]:
    """Find the nearest exposed, distinct frames by physical gantry rotation angle."""
    series = Path(series)
    if not series.is_dir():
        raise FileNotFoundError(f"Projection series folder does not exist: {series}")
    paths = sorted(series.glob("*.mhd"))
    if not paths:
        subseries = [sorted(folder.glob("*.mhd")) for folder in sorted(series.glob("Series*")) if folder.is_dir()]
        subseries = [frames for frames in subseries if frames]
        if len(subseries) > 1:
            raise ValueError(f"Multiple projection series in {series}. Pass the intended Series folder.")
        if subseries:
            paths = subseries[0]
    candidates = []
    for path in paths:
        xml = read_xml(path)
        if field(xml, ".//xrayhaspuls") == "1":
            candidates.append(Projection(path, xml, float(field(xml, ".//sourceposition_physical_deg")) % 360))
    if len(candidates) < 2:
        raise ValueError(f"Fewer than two exposed projections in {series}")

    def angle_distance(frame, target):
        return abs((frame.angle_deg - target + 180) % 360 - 180)

    if len(angles) != 2 or not (np.isfinite(angles).all() and 0 <= tolerance_deg < 180):
        raise ValueError("Provide two finite target angles and a valid angle tolerance.")
    first, second = (min(candidates, key=lambda frame: angle_distance(frame, angle)) for angle in angles)
    if first.image == second.image or any(angle_distance(frame, angle) > tolerance_deg
                                           for frame, angle in zip((first, second), angles)):
        raise ValueError(f"No distinct exposed pair within {tolerance_deg:g} degrees of {angles} in {series}")
    return first, second


def apply(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform points in millimeters, with coordinates in the last dimension."""
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def body_pose(position_mm: np.ndarray, quaternion_wxyz: np.ndarray) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_quat(quaternion_wxyz, scalar_first=True).as_matrix()
    pose[:3, 3] = position_mm
    return pose


def marker_sample(xml: ET.Element, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    base = ".//tracking/metadata/optitrack_"
    ids = [int(value) for value in field(xml, base + "object_ids").split(",")]
    if ids.count(body_id) != 1:
        raise ValueError(f"Missing or ambiguous OptiTrack body {body_id}")
    index = ids.index(body_id)
    position = vector(xml, base + "positions", 3 * len(ids)).reshape(-1, 3)[index]
    quaternion = vector(xml, base + "rotations", 4 * len(ids)).reshape(-1, 4)[index]
    norm = np.linalg.norm(quaternion)
    if norm < 1e-6:
        raise ValueError(f"Invalid quaternion for OptiTrack body {body_id}")
    return 10 * position, quaternion / norm  # ORA positions are in centimeters.


def tracking_start(reference: Reference, case: Case) -> TrackingStart:
    """Use the shared object rigid body to map reference PCS into current case PCS."""
    start = perf_counter()
    marker = int(field(reference.xml, ".//optitrackobjectid"))
    anchor = body_pose(10 * vector(reference.xml, ".//optitrackstartendpositiontranslation", 3),
                       vector(reference.xml, ".//optitrackstartendpositionrotation", 4))
    positions, quaternions = map(np.stack, zip(*(marker_sample(frame.xml, marker) for frame in case.projections)))
    # Eigenvector averaging treats q and -q as the same orientation.
    _, axes = np.linalg.eigh(quaternions.T @ quaternions)
    current = body_pose(np.median(positions, axis=0), axes[:, -1])
    reference_to_marker = np.linalg.inv(reference.imaging_to_pcs @ anchor)
    result = rigid(case.imaging_to_pcs @ current @ reference_to_marker, "OptiTrack initialization")
    first, second = Rotation.from_quat(quaternions, scalar_first=True)
    return TrackingStart(result, marker, perf_counter() - start, float(np.linalg.norm(positions[0] - positions[1])),
                         float(np.degrees((first.inv() * second).magnitude())))


def reference_hu(reference: Reference) -> sitk.Image:
    """Convert stored intensities to HU while preserving the original CBCT grid."""
    image = sitk.ReadImage(str(reference.image), sitk.sitkFloat32)
    return image * float(field(reference.xml, ".//Rescale_Slope")) + float(field(reference.xml, ".//Rescale_Intercept"))


def projection_for_backend(frame: Projection, case_pcs: np.ndarray) -> tuple[sitk.Image, np.ndarray]:
    base = "./volume_meta_info/basic/"
    axes = vector(frame.xml, base + "direction", 9).reshape(3, 3).T
    origin = vector(frame.xml, base + "origin", 3)
    spacing = vector(frame.xml, base + "spacing", 3)[:2]
    width, height, depth = vector(frame.xml, base + "size", 3).astype(int)
    source = vector(frame.xml, base + "sourceposition", 3)
    image = sitk.ReadImage(str(frame.image))
    pixels = sitk.GetArrayFromImage(image)
    if (depth != 1 or pixels.shape != (1, height, width) or np.any(spacing <= 0)
            or not np.allclose(image.GetSpacing()[:2], spacing)
            or not np.allclose(np.array(image.GetDirection()).reshape(3, 3), axes)
            or not np.allclose(image.GetOrigin(), origin, atol=0.001, rtol=0)):
        raise ValueError(f"Detector and ORA geometry disagree for {frame.image}")

    col, row = axes[:, 0], axes[:, 1]
    normal = np.cross(col, row)
    imaging_to_camera = np.eye(4)
    imaging_to_camera[:3, :3] = np.stack((col, row, normal))
    imaging_to_camera[:3, 3] = -imaging_to_camera[:3, :3] @ source
    case_to_camera = rigid(imaging_to_camera @ np.linalg.inv(case_pcs), str(frame.image), atol=2e-5)
    focal = float(normal @ (source - origin))
    if focal <= 0:
        raise ValueError(f"Invalid focal distance for {frame.image}")
    ic, ir = ((source - focal * normal - origin) @ imaging_to_camera[:2, :3].T) / spacing
    intrinsics = np.array([[-focal / spacing[0], 0, ic], [0, -focal / spacing[1], ir], [0, 0, 1]])

    # The detector origin and its next diagonal pixel must project to (0,0) and (1,1).
    test = np.stack((origin, origin + spacing[0] * col + spacing[1] * row))
    homogeneous = apply(case_to_camera, apply(case_pcs, test)) @ intrinsics.T
    if not np.allclose(homogeneous[:, :2] / homogeneous[:, 2:], [[0, 0], [1, 1]], atol=1e-5, rtol=0):
        raise ValueError(f"Detector pixel convention check failed for {frame.image}")

    intensity = "./volume_meta_info/image_intensity/rescale_"
    transmission = pixels[0].astype(np.float32)
    transmission *= float(field(frame.xml, intensity + "slope"))
    transmission += float(field(frame.xml, intensity + "intercept"))
    measured = sitk.GetImageFromArray(-np.log(np.clip(transmission, 1e-4, 1.0)))
    measured.SetSpacing(tuple(spacing))
    return measured, np.r_[height, width, spacing[::-1], intrinsics.ravel(), case_to_camera.ravel()]


def numbers(values) -> str:
    return " ".join(f"{value:.17g}" for value in np.asarray(values).ravel())


def prepare_backend(reference: Reference, cases: list[Case], work: Path, *, volume: sitk.Image | None = None) -> None:
    views = work / "views"
    views.mkdir()
    sitk.WriteImage(reference_hu(reference) if volume is None else volume, str(work / "reference_hu.mha"), True)
    for case_number, case in enumerate(cases):
        for view, frame in enumerate(case.projections, start=2 * case_number):
            measured, header = projection_for_backend(frame, case.imaging_to_pcs)
            sitk.WriteImage(measured, str(views / f"{view}.mha"), True)
            (views / f"{view}.txt").write_text(numbers(header) + "\n", encoding="ascii")


def fit_batch(backend: Backend, work: Path, case_count: int, requests: dict) -> dict[str, Fit]:
    """Run ordered fits as one GPU session. Requests contain a case index and a forward start."""
    output = work / "fits"
    output.mkdir()
    manifest = []
    for key, (case_index, start) in requests.items():
        # xReg's optimizer takes case-to-volume. The workflow API returns volume-to-case.
        inverse = np.linalg.inv(rigid(start, key))
        manifest.append(f"{key} {2 * case_index} {2 * case_index + 1} {numbers(inverse)}")
    (output / "timed_fits.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
    backend.run(work, 2 * case_count, output, "--timed-fits-diagnostics")
    fits = {}
    for key in requests:
        failure = output / f"{key}-failure.txt"
        path = output / f"{key}.txt"
        if failure.exists():
            elapsed, error = failure.read_text(encoding="utf-8", errors="replace").split("\n", 1)
            fits[key] = Fit(float(elapsed), error=error.strip())
        elif path.exists():
            values = np.fromstring(path.read_text(encoding="ascii"), sep=" ")
            if values.size != 17 or not np.isfinite(values[0]) or values[0] < 0:
                raise RuntimeError(f"Invalid xReg result for {key}")
            fits[key] = Fit(float(values[0]), rigid(values[1:].reshape(4, 4), key, atol=2e-5))
        else:
            raise RuntimeError(f"xReg produced no result for {key}")
    return fits


def register_2d3d(reference_cbct: Path, projections, *, method: str = "guided", backend: Backend | None = None,
                  case_geometry: Path | None = None) -> RegistrationResult:
    """Register a CBCT file or folder to a projection pair or series folder."""
    if method not in ("xreg", "guided", "optitrack"):
        raise ValueError(f"Unknown method: {method}")
    if method != "optitrack" and backend is None:
        raise ValueError("An xReg backend is required for xreg and guided registration.")
    started = perf_counter()
    reference = Reference.load(reference_cbct)
    case = Case.load(projections, reference, case_geometry)
    tracking = tracking_start(reference, case) if method in ("guided", "optitrack") else None
    initial = tracking.reference_to_case if tracking else np.eye(4)
    result, xreg_seconds = initial, None
    if method != "optitrack":
        with TemporaryDirectory(prefix="xreg-") as temporary:
            work = Path(temporary)
            prepare_backend(reference, [case], work)
            fit = fit_batch(backend, work, 1, {"registration": (0, initial)})["registration"]
        if fit.error is not None:
            raise RuntimeError(f"xReg registration failed: {fit.error}")
        result, xreg_seconds = fit.reference_to_case, fit.seconds
    return RegistrationResult(method, result, initial, xreg_seconds, tracking, perf_counter() - started)


def backend_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", type=Path, default=os.environ.get("XREG_BACKEND"), help="Path to xreg_multiview")
    parser.add_argument("--runtime-dir", type=Path, action="append", default=[], help="Add a DLL directory to backend PATH")
    parser.add_argument("--timeout", type=float, default=1800, help="Backend timeout in seconds for each invocation")


def local_backend() -> Path | None:
    build = Path(__file__).resolve().parent / "build"
    executable = "xreg_multiview.exe" if os.name == "nt" else "xreg_multiview"
    return next((folder / executable for folder in (build / "Release", build)
                 if (folder / executable).is_file()), None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, metavar="PATH",
                        help="Reference folder followed by the projection series folder (defaults to plain xReg)")
    parser.add_argument("--reference", type=Path, help="Reference CBCT folder or reconstructed .mhd")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--projections", nargs=2, type=Path, metavar="MHD")
    inputs.add_argument("--series", type=Path, help="Select exposed frames nearest 0 and 90 degrees from this directory")
    parser.add_argument("--case-geometry", type=Path, help="Optional current CBCT .mhd or its ORA XML sidecar")
    parser.add_argument("--method", choices=("xreg", "guided", "optitrack"),
                        help="Registration mode (default: xreg with two paths, guided with named inputs)")
    parser.add_argument("--output", type=Path, help="Write the result JSON to this file (default: stdout)")
    backend_arguments(parser)
    args = parser.parse_args()
    if args.paths:
        if len(args.paths) != 2 or any((args.reference, args.projections, args.series)):
            parser.error("Pass exactly two paths or use --reference with --series or --projections.")
        reference_path, series = args.paths
    else:
        if not args.reference or not (args.series or args.projections):
            parser.error("Pass a reference and series folder or use --reference with --series or --projections.")
        reference_path, series = args.reference, args.series

    method = args.method or ("xreg" if args.paths else "guided")
    backend_path = args.backend or local_backend()
    if method != "optitrack" and backend_path is None:
        parser.error("Build xreg_multiview in build/, set XREG_BACKEND, or pass --backend.")
    try:
        reference = resolve_reference(reference_path)
        frames = tuple(Projection.load(path) for path in args.projections) if args.projections else select_views(series)
        backend = Backend(backend_path, tuple(args.runtime_dir), args.timeout) if backend_path else None
        result = register_2d3d(reference, frames, method=method, backend=backend, case_geometry=args.case_geometry)
        tracking = result.tracking
        payload = {"method": result.method, "reference": str(reference),
                   "projections": [str(frame.image) for frame in frames],
                   "projection_angles_deg": [frame.angle_deg for frame in frames],
                   "reference_to_case": result.reference_to_case.tolist(), "case_to_reference": result.case_to_reference.tolist(),
                   "initial_reference_to_case": result.initial_reference_to_case.tolist(), "xreg_seconds": result.xreg_seconds,
                   "wall_seconds": result.wall_seconds,
                   "optitrack": {"body_id": tracking.body_id, "seconds": tracking.seconds,
                                 "pair_motion_mm": tracking.pair_motion_mm, "pair_rotation_deg": tracking.pair_rotation_deg}
                   if tracking else None}
        text = json.dumps(payload, indent=2) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text, end="")
    except (OSError, RuntimeError, ValueError, ET.ParseError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Registration failed: {error}\n")


if __name__ == "__main__":
    main()
