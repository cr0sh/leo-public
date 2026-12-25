// Stage marks: see stage.h.
#include "leo-mlx-sys/cpp/stage.h"

#include <deque>
#include <map>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include "leo-mlx-sys/src/stage.rs.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace leo {

namespace mx = mlx::core;

namespace {

struct Tag {
  std::weak_ptr<mx::Primitive> primitive;
  unsigned label;
  int repeats;
};

struct State {
  bool split;
  std::deque<std::string> labels{""};  // by id; 0: no stage
  std::map<std::string, unsigned, std::less<>> ids;
  std::unordered_map<const mx::Primitive*, Tag> tags;
  // What is being encoded, and the label of the last primitive that was.
  unsigned current = 0, last = 0;
  const char* primitive = "";
  bool serial = false;  // for the next primitive that dispatches
  // Since the last stage_finish.
  std::size_t repeated = 0;
  std::map<std::string, std::size_t> skipped, unmarked;

  unsigned label(std::string_view name) {
    if (auto it = ids.find(name); it != ids.end()) return it->second;
    labels.emplace_back(name);
    return ids[labels.back()] = labels.size() - 1;
  }

  // "2/14/wq_b" -> "2/14/crossing".
  unsigned crossing() {
    const auto& of = labels[last];
    return last ? label(of.substr(0, of.rfind('/') + 1) + "crossing") : 0;
  }

  void skip() { ++skipped[labels[current] + " " + primitive]; }

  const Tag* tag(const mx::Primitive* p) const {
    auto it = tags.find(p);
    return it != tags.end() && !it->second.primitive.expired() ? &it->second : nullptr;
  }

  // Whether a stage reads `a` rather than computes it: it is scheduled or a leaf, the CPU stream's, or another stage's.
  bool border(const array& a) const {
    return a.status() != array::Status::unscheduled || !a.has_primitive() || a.primitive().device() != mx::Device::gpu ||
        tag(&a.primitive());
  }
};

// MLX encodes on the thread that evaluates, which is the one that built and marked the graph.
thread_local std::unique_ptr<State> tl_state;

LeoMlxStage hook(LeoMlxStageEvent event, const mx::Primitive* primitive, int dispatches) {
  State* s = tl_state.get();
  if (!s) return {};
  int repeats = 0;
  switch (event) {
    case LEO_MLX_STAGE_BEGIN: {
      s->primitive = primitive->name();
      if (auto* tag = s->tag(primitive)) {
        s->current = tag->label;
        repeats = tag->repeats;
      } else {
        s->current = 0;
      }
      s->last = s->current;
      // Accumulates into its output with device atomics.
      if (repeats > 0 && std::string_view(s->primitive).starts_with("Scatter")) {
        s->skip();
        repeats = 0;
      }
      return {s->current, s->split, repeats, s->serial};
    }
    case LEO_MLX_STAGE_CROSSING:
      s->current = s->crossing();
      return {s->current, s->split, 0};
    case LEO_MLX_STAGE_END:
      // A crossing ends without a count: MLX's dispatches for it belong to no primitive.
      if (dispatches && !s->current) s->unmarked[s->primitive] += dispatches;
      if (dispatches) s->serial = false;
      s->current = 0;
      return {};
    case LEO_MLX_STAGE_REPEATED:
      ++s->repeated;
      return {};
    case LEO_MLX_STAGE_SKIPPED:
      s->skip();
      return {};
  }
  return {};
}

State& armed() {
  if (!tl_state) throw std::logic_error("stage marks: not armed on this thread");
  return *tl_state;
}

// Where a stage's walk starts: its outputs or, for one that the CPU stream computes, what the GPU hands that stream.
std::vector<const array*> roots(const ArrayList& outputs) {
  std::vector<const array*> out;
  for (const auto& a : outputs.v) {
    if (a.status() == array::Status::unscheduled && a.has_primitive() && a.primitive().device() != mx::Device::gpu) {
      for (const auto& in : a.inputs()) out.push_back(&in);
    } else {
      out.push_back(&a);
    }
  }
  return out;
}
rust::Vec<StageCount> counts(std::map<std::string, std::size_t>& from) {
  rust::Vec<StageCount> out;
  for (const auto& [name, count] : from) out.push_back({rust::String(name), count});
  from.clear();
  return out;
}

}  // namespace

const char* stage::current() {
  return tl_state && tl_state->current ? tl_state->labels[tl_state->current].c_str() : nullptr;
}

void stage_arm(bool split) {
  if (leo_mlx_stage_hook_get()) throw std::logic_error("stage marks: already armed");
  tl_state = std::make_unique<State>();
  tl_state->split = split;
  __atomic_store_n(&leo_mlx_stage_hook, &hook, __ATOMIC_RELEASE);
}

void stage_disarm() {
  if (!tl_state) return;
  __atomic_store_n(&leo_mlx_stage_hook, nullptr, __ATOMIC_RELEASE);
  tl_state.reset();
}

void stage_serial() { armed().serial = true; }

std::size_t stage_mark(const ArrayList& outputs, rust::Str label, std::int32_t repeats) {
  State& s = armed();
  const unsigned id = s.label({label.data(), label.size()});
  std::size_t marked = 0;
  auto stack = roots(outputs);
  while (!stack.empty()) {
    const array& a = *stack.back();
    stack.pop_back();
    if (s.border(a)) continue;
    s.tags[&a.primitive()] = {a.primitive_ptr(), id, repeats};
    ++marked;
    for (const auto& in : a.inputs()) stack.push_back(&in);
  }
  return marked;
}

std::unique_ptr<ArrayList> stage_inputs(const ArrayList& outputs, rust::Vec<rust::String>& labels) {
  State& s = armed();
  auto found = std::make_unique<ArrayList>();
  std::unordered_set<std::uintptr_t> seen;
  auto stack = roots(outputs);
  while (!stack.empty()) {
    const array& a = *stack.back();
    stack.pop_back();
    if (s.border(a)) {
      if (!seen.insert(a.id()).second) continue;
      auto* tag = a.has_primitive() ? s.tag(&a.primitive()) : nullptr;
      labels.push_back(tag ? s.labels[tag->label] : "");
      found->v.push_back(a);
    } else if (seen.insert(a.primitive_id()).second) {
      for (const auto& in : a.inputs()) stack.push_back(&in);
    }
  }
  return found;
}

StageCounts stage_finish() {
  State& s = armed();
  s.tags.clear();
  StageCounts out{s.repeated, counts(s.skipped), counts(s.unmarked)};
  s.repeated = 0;
  return out;
}

}  // namespace leo
