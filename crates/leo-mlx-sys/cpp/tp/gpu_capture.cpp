#include "gpu_capture.h"

#include <cstdlib>
#include <cstring>

#include <Metal/Metal.hpp>

#include "mlx/backend/metal/metal.h"

namespace tpc::gpu_capture {

std::string unsupported_reason() {
  const char* on = std::getenv("MTL_CAPTURE_ENABLED");
  if (!on || std::strcmp(on, "1") != 0)
    return "MTL_CAPTURE_ENABLED=1 is not set in the process environment (it must be set before the process starts)";
  auto* manager = MTL::CaptureManager::sharedCaptureManager();
  if (!manager) return "no Metal capture manager";
  if (!manager->supportsDestination(MTL::CaptureDestinationGPUTraceDocument))
    return "the Metal capture manager does not support the GPU trace document destination";
  return {};
}

void start(const std::string& path) { mlx::core::metal::start_capture(path); }

void stop() { mlx::core::metal::stop_capture(); }

}  // namespace tpc::gpu_capture
