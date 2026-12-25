// Stage marks for the prefill operator probe (src/stage.rs): which stage a GPU primitive belongs to, and how to encode
// it (mlx-patches/0005-stage-hook.patch). Nothing is installed until a probe arms it.
//
// A mark walks the graph from a stage's outputs through nodes that are neither scheduled nor marked yet, up to the
// CPU stream's nodes, and tags every primitive it passes; an output that the CPU stream computes stands for what the GPU
// hands that stream. A tag holds a weak pointer: MLX reuses the address of a primitive that is gone, and a tag must
// neither keep a primitive's arrays alive nor name its successor. When MLX encodes a primitive the hook looks its tag
// up; the native timeline writes the label into the rows of its dispatches (cpp/tp/timeline.h). Work that no mark
// reached has no label.
#pragma once

#include "leo-mlx-sys/cpp/shim.h"

namespace leo {

struct StageCounts;  // defined by the bridge

namespace stage {
// The label of what this thread is encoding, or null. The pointer stays valid until stage_disarm.
const char* current();
}  // namespace stage

void stage_arm(bool split);
void stage_disarm();
void stage_serial();
std::size_t stage_mark(const ArrayList& outputs, rust::Str label, std::int32_t repeats);
std::unique_ptr<ArrayList> stage_inputs(const ArrayList& outputs, rust::Vec<rust::String>& labels);
StageCounts stage_finish();

}  // namespace leo
