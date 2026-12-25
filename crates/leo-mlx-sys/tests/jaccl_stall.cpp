// Exercise MLX's Connection::poll, substituting only the verbs and time.
// Runs once per child process: changing ibv() here cannot affect another test.
#include <jaccl/rdma.h>

#include <string_view>
#include <thread>

namespace {
using namespace std::chrono_literals;
using namespace jaccl;

struct Clock {
  static inline std::chrono::steady_clock::time_point time{};
  static auto now() { return time; }
};

struct Wire {
  ibv_context context{};
  ibv_cq cq{};
  ibv_qp qp{};
  Connection connection{nullptr};
  int ready = 0;
  ibv_wc_status status = IBV_WC_SUCCESS;

  Wire(std::shared_ptr<FailureState> group, int wire) {
    context.ops.poll_cq = [](ibv_cq* cq, int, ibv_wc* wc) {
      auto& w = *static_cast<Wire*>(cq->cq_context);
      for (int i = 0; i < w.ready; ++i) {
        wc[i].status = w.status;
        wc[i].qp_num = w.qp.qp_num;
      }
      return w.ready;
    };
    qp.qp_num = 42 + wire;
    cq.context = &context;
    cq.cq_context = this;
    connection.completion_queue = &cq;
    connection.queue_pair = &qp;
    connection.share_failure(group, wire, 1);
  }
  ~Wire() {
    connection.queue_pair = nullptr;
    connection.completion_queue = nullptr;
  }

  void poll(int count = 0) {
    ibv_wc wc[4]{};
    ready = count;
    for (uint64_t i = 0; i < (count ? 1 : STALL_CHECK_POLLS); ++i) {
      if (connection.poll<Clock>(4, wc) != count) {
        std::abort();
      }
    }
  }
};
} // namespace

extern "C" void jaccl_stall_test(const char* scenario) {
  std::string_view test(scenario);
  ibv().query_qp = [](ibv_qp*, ibv_qp_attr* attr, int, ibv_qp_init_attr*) {
    attr->qp_state = IBV_QPS_RTS;
    return 0;
  };
  auto group = std::make_shared<FailureState>(2);
  Wire a(group, 0), b(group, 1);
  group->begin(test == "gather" ? "all_gather" : "all_sum", 1048576);
  a.poll(1); // local send
  a.poll();
  if (test == "qp") {
    ibv().query_qp = [](ibv_qp*, ibv_qp_attr* attr, int, ibv_qp_init_attr*) {
      attr->qp_state = IBV_QPS_ERR;
      return 0;
    };
    Clock::time += 100ms;
    a.poll();
  } else if (test == "flush") {
    a.status = IBV_WC_WR_FLUSH_ERR;
    a.poll(1);
  } else if (test == "cq") {
    a.poll(-1);
  } else if (test == "idle") {
    Clock::time += 1200s;
    group->begin("all_gather", 256);
    a.poll();
    Clock::time += 59999ms;
    a.poll();
    a.poll(1);
  } else if (test == "wires" || test == "both") {
    for (int i = 0; i < 4; ++i) {
      Clock::time += 59999ms;
      a.poll();
      std::thread([&] { b.poll(2); }).join();
      Clock::time += 100ms;
      a.poll(); // sees the other wire's progress, not a timeout
    }
    if (test == "both") {
      b.poll();
      Clock::time += 60s;
      std::thread other([&] { b.poll(); });
      a.poll();
      other.join();
    }
    a.poll(1);
  } else {
    if (test == "slow" || test == "midway") {
      for (int i = 0; i < 4; ++i) {
        Clock::time += 59999ms;
        a.poll();
        a.poll(3);
        a.poll();
      }
      if (test == "slow") {
        a.poll(1);
        return;
      }
    }
    Clock::time += 60s;
    a.poll();
  }
}
