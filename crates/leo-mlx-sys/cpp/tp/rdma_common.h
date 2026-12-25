// rdma_common.h - TCP bootstrap + verbs setup for Apple RDMA over Thunderbolt 5.
// From earlier RDMA latency experiments (rdma_common.{h,c}),
// and reduced to what the extension uses. Changes, marked "tpc:" in the .cpp:
//   - C++, and errors throw std::runtime_error instead of _exit(2): this code runs inside a
//     Python process (only during tpc.init(), before any GPU work of ours);
//   - accept() and the bootstrap reads have timeouts instead of alarm(2);
//   - one channel only (one UC QP + its send CQ and recv CQ), no bufset, no sched helper.
//
// UC has no RNR and no retransmit: keep receives posted ahead of the peer's sends.
#pragma once

#include <infiniband/verbs.h>

#include <cstddef>
#include <cstdint>

namespace tpc {

uint64_t now_ticks();                 // mach_absolute_time
double ticks_to_ns(uint64_t ticks);   // 41.67 ns / tick on this hardware
uint64_t ms_to_ticks(double ms);

// ---- TCP bootstrap / control connection ----
int boot_listen(int port, double timeout_s);                     // one peer; returns the socket
int boot_connect(const char* host, int port, double timeout_s);  // retries; returns the socket
void boot_send(int fd, const void* buf, size_t n);
void boot_recv(int fd, void* buf, size_t n, double timeout_s);

// ---- verbs ----
struct RdmaCtx {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* scq = nullptr;
  ibv_cq* rcq = nullptr;
  ibv_qp* qp = nullptr;
  int gid_index = 1;
  int port = 1;
  uint32_t max_send_wr = 0, max_recv_wr = 0;  // as granted by ibv_query_qp
  ibv_device_attr dev_attr{};
  ibv_port_attr port_attr{};
};

// Device + PD only (enough for ibv_reg_mr; used by the single-host self-check).
void rdma_open_device(RdmaCtx* c, const char* dev_name);
// One UC QP with its two CQs, moved to INIT. depth: requested max_send_wr = max_recv_wr in
// 4 KiB frames (<= 4095).
void rdma_create_qp(RdmaCtx* c, int gid_index, uint32_t depth);
// Exchange {gid, lid, qpn, psn} over TCP and move the QP INIT -> RTR -> RTS (Apple TN3205).
void rdma_connect(RdmaCtx* c, int boot_fd, double timeout_s);

// Return 0 or the code of ibv_post_*. All sends are signaled.
int rdma_post_recv_raw(RdmaCtx* c, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id);
int rdma_post_send_raw(RdmaCtx* c, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id);

}  // namespace tpc
