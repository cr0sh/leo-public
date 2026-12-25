// Opt-in scoped Xcode GPU capture (.gputrace) through MLX's own capture entry points on the legacy Metal
// backend. Nothing here runs unless the Rust side asks: no hooks, no Metal calls at startup.
#pragma once

#include <string>

namespace tpc::gpu_capture {

// Empty when a trace document capture can start in this process; otherwise why not. Needs
// MTL_CAPTURE_ENABLED=1 in the environment at process start and a capture manager that supports
// the GPU trace document destination.
std::string unsupported_reason();

// Starts a capture of MLX's GPU queue into `path` (absolute; the caller has checked that it does not
// exist). Throws on failure.
void start(const std::string& path);

// Ends the capture. Throws on failure; harmless when none runs.
void stop();

}  // namespace tpc::gpu_capture
