# ORA 2D–3D registration

Register a reference CBCT to two planar X-rays from a later acquisition. Use `registration.py` as a workflow step and `study.py` to reproduce the X-ray shift experiments. The original CBCT and detector arrays are read as acquired. Intermediate files are created in a temporary directory.

## Student quick start

1. Keep each ORA export together, including its `.mhd`, image payload, and `.ora.xml` files. Use the reference acquisition folder containing its main `recon/CBCT.mhd` and the target projection series folder, usually `Series1`.
2. Follow [Setup](#setup) once. Then run the command below from this folder, replacing the two example paths.

```powershell
python registration.py "D:/scans/CBCT Zero" "D:/scans/Target/Series1"
```

The command runs plain xReg and selects the nearest exposed views within 5° of 0° and 90°. It writes JSON to the console with the selected files and angles, both transform directions, and runtime. `reference_to_case` maps points from the reference CBCT into the target frame in millimeters.

Use `--output result.json` to save the JSON. Add `--method guided` to initialize xReg from the same tracked object marker in the reference and both target views. For a comparison on specific frames, pass their paths with `--reference REFERENCE --projections VIEW1.mhd VIEW2.mhd --method xreg`.

| File | Purpose |
| --- | --- |
| `registration.py` | Python API and command-line entry point for one registration |
| `study.py` | Batch comparison, timing, 3D error measurement, and intensity overlays |
| `cbct_reference.py` | Automatic rigid alignment of two CT volumes for a provisional reference pose |
| `study_cases.json` | Relative input paths and independent 3D comparison poses for the two recorded datasets |
| `xreg_multiview.cpp` and `CMakeLists.txt` | OpenCL xReg backend and its build configuration |

## Setup

Use Python 3.10 or later and install the Python dependencies.

```powershell
python -m pip install -r requirements.txt
```

For xReg, use an OpenCL-capable GPU and an installed xReg CMake package that exports `xreg::xreg`. The backend also needs the dependencies used to build that xReg installation, including Boost, OpenCL, ITK, VTK, OpenCV, and TBB. From a developer shell configured for the compiler that built xReg, configure and build the backend.

```powershell
cmake -S . -B build -DCMAKE_PREFIX_PATH="C:/path/to/xreg/install;C:/path/to/dependencies"
cmake --build build --config Release
```

The CLI looks for the backend in `build/Release/` and `build/` next to `registration.py`. For a single-configuration build such as Ninja, add `-DCMAKE_BUILD_TYPE=Release` to the configure command. Put required Windows DLL directories on `PATH` or pass repeatable `--runtime-dir` options. For a backend built elsewhere, set `XREG_BACKEND` or pass `--backend`. The `optitrack` method runs without a native executable or a GPU.

## One registration in a workflow

Use the named options for scripted runs. `--reference` accepts a folder or a specific reconstruction file. Give both projection paths explicitly for a reproducible pair, or use `--series` to select the closest exposed pair automatically. A case folder with one projection subfolder named `Series*` is also accepted. Use `--method` to record the intended initialization in the command. Named inputs default to `guided`.

```powershell
python registration.py --reference reference/Series1/recon/CBCT.mhd --series current/Series1 --method guided --output registration.json
```

| `--method` | Starting pose | Result |
| --- | --- | --- |
| `xreg` | Identity | Rigid pose fitted by xReg |
| `guided` | Shared OptiTrack object marker pose | Rigid pose refined by xReg |
| `optitrack` | Shared OptiTrack object marker pose | Tracker estimate before image refinement |

For guided and tracker-only use, the body ID comes from the reference CBCT XML. The same rigid body must be present in both current projection XML files. Mount it rigidly to the object. The initial pose uses the mean orientation and the median translation of that body across the two views. The result reports the measured motion and rotation between the two marker observations, since the two-view fit assumes one object pose. A missing marker fails the guided workflow call explicitly. The study still runs plain xReg for those cases.

### Python integration

Import `registration.py` in the workflow and pass the two folders or the image paths. Use `reference_to_case` for points from the reference CBCT and `case_to_reference` for points from the current case. Coordinates are physical millimeters. The JSON CLI returns both 4×4 matrices, the initial transform, the registration time, and the total wall time.

```python
from pathlib import Path
from registration import Backend, apply, register_2d3d

result = register_2d3d(
    Path("reference/Series1/recon/CBCT.mhd"),
    (Path("current/view_0.mhd"), Path("current/view_90.mhd")),
    method="guided",
    backend=Backend(Path("build/Release/xreg_multiview.exe")),
)
point_in_case_mm = apply(result.reference_to_case, [10, 20, 30])
```

### Coordinate conventions

For each scan, its ORA XML describes detector geometry and OptiTrack poses in that scan's own imaging frame. The CBCT reconstruction XML supplies `ttcs_to_pcs_transform`, which maps that local imaging frame to physical CBCT axes. The workflow can operate from a reference CBCT and two planars. With no current reconstruction metadata, it uses the reference scanner's TTCS-to-PCS convention to define the output case axes. If the current case has a different TTCS-to-PCS mapping, provide its `CBCT.ora.xml` or `.mhd` with `--case-geometry` or `case_geometry=`.

Let `S_ref` and `S_case` map each scan's imaging frame to its own physical axes. Let `B_ref` and `B_case` be the saved and current poses of the **object** marker, each mapping points from the marker frame to the scan's imaging frame. The tracker initialization is:

```text
reference_to_case = S_case @ B_case @ inv(B_ref) @ inv(S_ref)
```

The marker frame provides the common link when the gantry tilts or the object moves rigidly between scans. Use the camera calibration and tracker observations from the current acquisition together. No additional gantry-tilt formula is applied in this pipeline. A changed registration between the optical tracker and scanner requires an updated calibration. Needle-marker poses are outside the registration step, including when a needle is visible in the current X-rays.

The backend uses both calibrated projections with one rigid six-degree-of-freedom fit. It uses full detector coverage, patch gradient correlation as its similarity metric, and three image resolutions. Loss of visible anatomy, motion between the two views, deformation, and weak overlap can make a rigid fit unreliable. A returned matrix is an estimate. Use an overlay or independent verification for the intended application.

## Automatic CBCT reference alignment

Use the separate reference step to obtain a provisional reference pose from two volumes of the same rigid anatomy. It searches translations, refines a rigid pose in 3D, and carries the nominal tilt as an optional starting hypothesis when available in both ORA sidecars. The calculation uses image intensities in an automatically selected foreground region.

```powershell
python cbct_reference.py --reference reference/Series1/recon/CBCT.mhd --current current/Series1/recon/CBCT.mhd --output reference_pose.json
```

Use the saved reference_to_case matrix to place the original CT in the current case coordinates, then render DRRs with the current calibrated camera geometry. Inputs without ORA sidecars should already be in HU. The optional --foreground-hu setting changes the automatic foreground threshold.

QC fields report overlap and normalized intensity correlation. The default screening cutoffs come from the phantom study. A screening pass supports review of the candidate pose. Independent annotations or a calibrated phantom are needed to establish reference accuracy for another anatomy or scan protocol.

## Repeat the X-ray study

Set `--data-root` to the directory containing `Xreg check#1` and `Xreg #2`. The manifest identifies the exact exposed frames used in the original comparison. The first dataset compares shifts with and without a needle. The second includes lateral shifts and a separate T0, T10, and T15 group. Case labels are acquisition labels. The measured 3D displacements are reported separately in millimeters.

```powershell
python study.py --data-root "D:/PhD/2D-3D Reg/Data" --output study_results --backend build/Release/xreg_multiview.exe --repeats 3
```

Use `--dataset check2 --group shifts` for just the translation cases, or `--dataset check2 --group tilts` for T0, T10, and T15. Use `--case "Needle T15"` for a single-case check. The dataset, group, and case filters can be repeated. `--manifest` accepts another manifest with the same structure. Use a new output directory for each comparison. `--no-overlays` retains the CSVs and similarity scores and omits the PNGs.

Each dataset produces the following files.

- **`results.csv`** contains per-case median runtime, median and worst 3D error, actual view angles, marker motion between views, and the image similarity scores for the shown overlays. xReg times are in seconds, with input frames loaded and the GPU process warmed. The guided column times xReg after initialization. Tracker times are in milliseconds and include two cached projection XML reads plus pose calculation, with the reference metadata already loaded.
- **`runs.csv`** records each fit, its status and error, and its reference-to-case transform. xReg has a stochastic search stage, so repeat runs can converge to different poses. Keep the worst error and the per-run values when assessing failures.
- **`*_overlay_00deg.png` and `*_overlay_90deg.png`** show full-field intensity blends using `real xray` and `CBCT ref`. Each method uses the same display windows within a case and view. The xReg panel shows its worst measured run, with the matching guided trial when available. Run IDs and image scores are in `results.csv`.

The study measures 3D error against independent CBCT-to-CBCT comparison poses. It samples 629 physical points within the shared CBCT coverage and reports distances in millimeters. The supplied poses come from image-based volume alignments performed previously for the two datasets. They are used only for scoring. A manifest can omit `comparison_reference_to_case` for cases without a 3D comparator. Similarity scores remain available for those cases.
