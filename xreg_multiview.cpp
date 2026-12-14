// Native xReg backend for the Python workflow and study. Camera extrinsics share
// the current case frame. The volume is always the original reference CBCT.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(XREG_BOOST_COMPUTE_SHA1_COMPAT)
// Match the Boost.Compute interface when Boost.UUID returns a byte-array digest.
#define BOOST_COMPUTE_DETAIL_SHA1_HPP
#include <boost/static_assert.hpp>
#include <boost/uuid/detail/sha1.hpp>
#include <sstream>
namespace boost::compute::detail {
class sha1 {
 public:
  explicit sha1(const std::string& value = "") { process(value); }
  sha1& process(const std::string& value) {
    hash_.process_bytes(value.data(), value.size());
    return *this;
  }
  operator std::string() {
    uuids::detail::sha1::digest_type digest{};
    hash_.get_digest(digest);
    std::ostringstream result;
    result << std::hex << std::setfill('0');
    for (unsigned char byte : digest) result << std::setw(2) << static_cast<unsigned int>(byte);
    return result.str();
  }
 private:
  uuids::detail::sha1 hash_;
};
}  // namespace boost::compute::detail
#endif

#include <boost/compute/system.hpp>
#include "xregHUToLinAtt.h"
#include "xregITKBasicImageUtils.h"
#include "xregITKIOUtils.h"
#include "xregImgSimMetric2DPatchGradNCCOCL.h"
#include "xregIntensity2D3DRegiBOBYQA.h"
#include "xregIntensity2D3DRegiCMAES.h"
#include "xregMultiObjMultiLevel2D3DRegi.h"
#include "xregProjData.h"
#include "xregRayCastLineIntOCL.h"
#include "xregSE3OptVars.h"

namespace fs = std::filesystem;
using namespace xreg;

namespace {
constexpr CoordScalar kDegrees = 3.14159265358979323846 / 180;
constexpr double kOverlayScale = 0.25;

boost::compute::device SelectDevice() {
  const auto devices = boost::compute::system::devices();
  for (const auto& device : devices) {
    if ((device.type() & CL_DEVICE_TYPE_GPU) && device.name().find("NVIDIA") != std::string::npos) {
      return device;
    }
  }
  for (const auto& device : devices) {
    if (device.type() & CL_DEVICE_TYPE_GPU) return device;
  }
  throw std::runtime_error("No OpenCL GPU available for xReg.");
}

bool ValidKey(const std::string& key) {
  return key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") ==
         std::string::npos;
}

template <class Matrix>
void ReadMatrix(std::istream& stream, Matrix& matrix) {
  for (int row = 0; row < matrix.rows(); ++row) {
    for (int col = 0; col < matrix.cols(); ++col) stream >> matrix(row, col);
  }
}

ProjDataF32 ReadView(const fs::path& directory, size_type index) {
  const auto stem = std::to_string(index);
  std::ifstream input(directory / (stem + ".txt"));
  size_type rows = 0, cols = 0;
  double row_spacing = 0, col_spacing = 0;
  Mat3x3 intrinsics;
  Mat4x4 case_to_camera;
  input >> rows >> cols >> row_spacing >> col_spacing;
  ReadMatrix(input, intrinsics);
  ReadMatrix(input, case_to_camera);
  if (!input || !rows || !cols || row_spacing <= 0 || col_spacing <= 0) {
    throw std::runtime_error("Invalid camera file for view " + stem);
  }
  ProjDataF32 view;
  view.cam.coord_frame_type = CameraModel::kORIGIN_AT_FOCAL_PT_DET_NEG_Z;
  view.cam.setup(intrinsics, case_to_camera, rows, cols, row_spacing, col_spacing);
  view.img = ReadITKImageFromDisk<RayCaster::Proj>((directory / (stem + ".mha")).string());
  return view;
}

auto MakeCost(const boost::compute::context& context, const boost::compute::command_queue& queue,
              double scale, size_type stride) {
  auto cost = std::make_shared<ImgSimMetric2DPatchGradNCCOCL>(context, queue);
  cost->set_smooth_img_before_sobel_kernel_radius(5);
  cost->set_patch_radius(std::max<size_type>(3, std::lround(scale * 41)));
  cost->set_patch_stride(stride);
  return cost;
}

FrameTransform Register(const RayCaster::VolPtr& volume, const ProjDataF32List& views,
                        const boost::compute::context& context, const boost::compute::command_queue& queue,
                        const FrameTransform& case_to_volume) {
  MultiLevelMultiObjRegi pipeline;
  pipeline.vols = {volume};
  pipeline.fixed_proj_data = views;
  pipeline.init_cam_to_vols = {case_to_volume};

  auto pivot = std::make_shared<MultiLevelMultiObjRegi::CamAlignRefFrameWithCurPose>();
  pivot->vol_idx = 0;
  pivot->center_of_rot_wrt_vol = ITKVol3DCenterAsPhysPt(volume.GetPointer());
  pivot->cam_extrins = FrameTransform::Identity();
  pipeline.ref_frames = {pivot};

  // Fit six rigid degrees of freedom. Downsample the full detector at each level.
  // Keep the search and objective used in the original comparison experiment.
  const auto se3 = std::make_shared<SE3OptVarsLieAlg>();
  pipeline.levels.resize(3);
  using PreviousPose = MultiLevelMultiObjRegi::Level::SingleRegi::InitPosePrevPoseEst;
  for (size_type i = 0; i < pipeline.levels.size(); ++i) {
    auto& level = pipeline.levels[i];
    level.ds_factor = i == 0 ? 0.0625 : (i == 1 ? 0.125 : 0.25);
    level.fixed_imgs_to_use.resize(views.size());
    std::iota(level.fixed_imgs_to_use.begin(), level.fixed_imgs_to_use.end(), 0);
    level.ray_caster = std::make_shared<RayCasterLineIntOCL>(context, queue);
    for (size_type view = 0; view < views.size(); ++view) {
      level.sim_metrics.push_back(MakeCost(context, queue, level.ds_factor, 2 + i));
    }
    level.regis.resize(1);
    auto& registration = level.regis[0];
    registration.mov_vols = {0};
    registration.ref_frames = {0};
    auto previous = std::make_shared<PreviousPose>();
    previous->vol_idx = 0;
    registration.init_mov_vol_poses = {previous};
    if (i == 0) {
      auto solver = std::make_shared<Intensity2D3DRegiCMAES>();
      solver->set_opt_vars(se3);
      solver->set_pop_size(24);
      solver->set_max_num_iters(80);
      solver->set_sigma({5*kDegrees, 5*kDegrees, 5*kDegrees, 12, 12, 12});
      solver->set_opt_x_tol(0.01);
      solver->set_opt_obj_fn_tol(0.0002);
      registration.regi = solver;
    } else {
      auto solver = std::make_shared<Intensity2D3DRegiBOBYQA>();
      const CoordScalar angle = (i == 1 ? 4 : 1.5) * kDegrees;
      const CoordScalar shift_mm = i == 1 ? 8 : 3;
      solver->set_opt_vars(se3);
      solver->set_max_num_iters(i == 1 ? 120 : 100);
      solver->set_bounds({angle, angle, angle, shift_mm, shift_mm, shift_mm});
      solver->set_opt_x_tol(0.0001);
      solver->set_opt_obj_fn_tol(0.00001);
      registration.regi = solver;
    }
  }
  pipeline.run();
  return pipeline.cur_cam_to_vols.at(0);
}

void RunFits(const RayCaster::VolPtr& volume, const fs::path& view_dir, const fs::path& output,
             size_type count, const boost::compute::context& context, boost::compute::command_queue queue) {
  ProjDataF32List views;
  for (size_type i = 0; i < count; ++i) views.push_back(ReadView(view_dir, i));
  std::ifstream manifest(output / "timed_fits.txt");
  if (!manifest) throw std::runtime_error("Missing fit manifest.");

  bool warmed = false;
  size_type processed = 0;
  std::string key;
  while (manifest >> key) {
    size_type first, second;
    Mat4x4 start_matrix;
    manifest >> first >> second;
    ReadMatrix(manifest, start_matrix);
    if (!manifest || !ValidKey(key) || first >= count || second >= count || first == second) {
      throw std::runtime_error("Invalid fit manifest entry: " + key);
    }
    const ProjDataF32List pair{views[first], views[second]};
    const FrameTransform initial(start_matrix);
    if (!warmed) {
      try {
        Register(volume, pair, context, queue, initial);
        queue.finish();
      } catch (const std::exception& error) {
        std::cerr << "Warm-up failed: " << error.what() << '\n';
      }
      warmed = true;
    }

    const auto start = std::chrono::steady_clock::now();
    const auto seconds = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
    FrameTransform result;
    try {
      result = Register(volume, pair, context, queue, initial);
      queue.finish();
    } catch (const std::exception& error) {
      std::ofstream failure(output / (key + "-failure.txt"));
      failure << std::setprecision(17) << seconds() << '\n' << error.what() << '\n';
      failure.close();
      if (!failure) throw std::runtime_error("Could not save fit failure: " + key);
      continue;
    }
    const double elapsed = seconds();
    std::ofstream stream(output / (key + ".txt"));
    // Export reference-to-case so the same matrix can be applied to 3D points.
    stream << std::setprecision(17) << elapsed << '\n' << result.inverse().matrix() << '\n';
    stream.close();
    if (!stream) throw std::runtime_error("Could not save fit: " + key);
    if (++processed % 12 == 0) std::cout << "Fits completed: " << processed << std::endl;
  }
  if (!manifest.eof()) throw std::runtime_error("Could not read the fit manifest.");
}

void RenderQC(const RayCaster::VolPtr& volume, const fs::path& view_dir, const fs::path& output,
              size_type count, const boost::compute::context& context, const boost::compute::command_queue& queue,
              bool save_images) {
  RayCaster::CameraModelList cameras;
  ProjDataF32List measured;
  for (size_type i = 0; i < count; ++i) {
    measured.push_back(DownsampleProjData(ReadView(view_dir, i), kOverlayScale));
    cameras.push_back(measured.back().cam);
    if (save_images) {
      WriteITKImageToDisk(measured.back().img.GetPointer(), (output / ("measured-" + std::to_string(i) + ".mha")).string());
    }
  }
  std::ifstream manifest(output / "qc_views.txt");
  if (!manifest) throw std::runtime_error("Missing projection manifest.");
  std::vector<std::string> names;
  RayCaster::CamModelAssocList associations;
  FrameTransformList case_to_volume;
  std::string name;
  while (manifest >> name) {
    size_type view;
    Mat4x4 volume_to_case;
    manifest >> view;
    ReadMatrix(manifest, volume_to_case);
    if (!manifest || !ValidKey(name) || view >= count) {
      throw std::runtime_error("Invalid projection manifest entry: " + name);
    }
    names.push_back(name);
    associations.push_back(view);
    case_to_volume.push_back(FrameTransform(volume_to_case).inverse());
  }
  if (names.empty() || !manifest.eof()) throw std::runtime_error("Invalid projection manifest.");

  RayCasterLineIntOCL renderer(context, queue);
  renderer.set_camera_models(cameras);
  renderer.set_num_projs(names.size());
  renderer.set_volume(volume);
  renderer.allocate_resources();
  renderer.set_camera_model_proj_associations(associations);
  for (size_type i = 0; i < names.size(); ++i) renderer.xform_cam_to_itk_phys(i) = case_to_volume[i];
  renderer.compute();
  if (save_images) {
    for (size_type i = 0; i < names.size(); ++i) {
      WriteITKImageToDisk(renderer.proj(i).GetPointer(), (output / (names[i] + ".mha")).string());
    }
  }

  // Score each set of DRRs against the measured image from its own view.
  std::ofstream costs(output / "pgncc.tsv");
  costs << std::setprecision(17);
  for (size_type first = 0; first < names.size();) {
    size_type last = first + 1;
    while (last < names.size() && associations[last] == associations[first]) ++last;
    auto metric = MakeCost(context, queue, kOverlayScale, 4);
    metric->set_fixed_image(measured[associations[first]].img);
    metric->set_num_moving_images(last - first);
    metric->set_mov_imgs_buf_from_ray_caster(&renderer, first);
    metric->allocate_resources();
    metric->compute();
    for (size_type i = first; i < last; ++i) costs << names[i] << '\t' << metric->sim_val(i - first) << '\n';
    first = last;
  }
  costs.close();
  if (!costs) throw std::runtime_error("Could not save projection scores.");
}
}  // namespace

int main(int argc, char** argv) {
  const std::string mode = argc == 6 ? argv[5] : "";
  const bool fit = mode == "--timed-fits" || mode == "--timed-fits-diagnostics";
  if (!fit && mode != "--render-batch-score" && mode != "--score-batch") {
    std::cerr << "Usage: xreg_multiview VOLUME VIEW_DIR VIEW_COUNT OUTPUT_DIR MODE\n";
    return 2;
  }
  try {
    const size_type count = std::stoul(argv[3]);
    if (count < 2) throw std::runtime_error("At least two projections are required.");
    const auto device = SelectDevice();
    const boost::compute::context context(device);
    const boost::compute::command_queue queue(context, device);
    std::cout << "OpenCL GPU: " << device.name() << ", views: " << count << std::endl;
    const auto hu = ReadITKImageFromDisk<RayCaster::Vol>(argv[1]);
    const auto volume = HUToLinAtt(hu.GetPointer());
    if (fit) RunFits(volume, argv[2], argv[4], count, context, queue);
    else RenderQC(volume, argv[2], argv[4], count, context, queue, mode == "--render-batch-score");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
