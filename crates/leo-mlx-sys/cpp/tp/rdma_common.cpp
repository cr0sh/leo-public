// rdma_common.cpp - see rdma_common.h. Link with -lrdma (macOS SDK librdma.tbd).
#include "rdma_common.h"

#include <arpa/inet.h>
#include <mach/mach_time.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace tpc {

namespace {

// tpc: throws instead of _exit(2).
[[noreturn]] __attribute__((format(printf, 1, 2))) void fail(const char* fmt, ...) {
  char buf[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  throw std::runtime_error(std::string("[tpc] ") + buf);
}

mach_timebase_info_data_t g_tb;

// tpc: wait until fd is readable, bounded.
void wait_readable(int fd, double timeout_s, const char* what) {
  pollfd p = {fd, POLLIN, 0};
  int r;
  do {
    r = poll(&p, 1, (int)(timeout_s * 1e3));
  } while (r < 0 && errno == EINTR);
  if (r == 0) fail("%s: timeout after %.0f s", what, timeout_s);
  if (r < 0) fail("%s: poll: %s", what, strerror(errno));
}

}  // namespace

uint64_t now_ticks() { return mach_absolute_time(); }

double ticks_to_ns(uint64_t t) {
  if (!g_tb.denom) mach_timebase_info(&g_tb);
  return (double)t * g_tb.numer / g_tb.denom;
}

uint64_t ms_to_ticks(double ms) {
  if (!g_tb.denom) mach_timebase_info(&g_tb);
  return (uint64_t)(ms * 1e6 * g_tb.denom / g_tb.numer);
}

// ------------------------------------------------------------ bootstrap

int boot_listen(int port, double timeout_s) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  a.sin_addr.s_addr = INADDR_ANY;
  if (bind(s, (sockaddr*)&a, sizeof a) || listen(s, 1)) {
    int e = errno;
    close(s);
    fail("bind/listen :%d: %s", port, strerror(e));
  }
  try {
    wait_readable(s, timeout_s, "waiting for the peer to connect");  // tpc: was alarm(120)
  } catch (...) {
    close(s);
    throw;
  }
  int fd = accept(s, nullptr, nullptr);
  int e = errno;
  close(s);
  if (fd < 0) fail("accept: %s", strerror(e));
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);  // tpc: no SIGPIPE in a Python process
  return fd;
}

int boot_connect(const char* host, int port, double timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons((uint16_t)port);
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1) fail("bad IPv4 address %s", host);
  int tries = (int)(timeout_s * 10);
  for (int i = 0; i < tries; i++) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (connect(s, (sockaddr*)&a, sizeof a) == 0) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
      return s;
    }
    close(s);
    usleep(100000);
  }
  fail("connect %s:%d failed for %.0f s", host, port, timeout_s);
}

void boot_send(int fd, const void* buf, size_t n) {
  const char* p = (const char*)buf;
  while (n) {
    ssize_t k = write(fd, p, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) fail("bootstrap write: %s", strerror(errno));
    p += k, n -= (size_t)k;
  }
}

void boot_recv(int fd, void* buf, size_t n, double timeout_s) {
  char* p = (char*)buf;
  while (n) {
    wait_readable(fd, timeout_s, "bootstrap read");
    ssize_t k = read(fd, p, n);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) fail("bootstrap read: %s", k ? strerror(errno) : "peer closed");
    p += k, n -= (size_t)k;
  }
}

// ---------------------------------------------------------------- verbs

void rdma_open_device(RdmaCtx* c, const char* dev_name) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  if (!list) fail("ibv_get_device_list failed");
  ibv_device* dev = nullptr;
  for (int i = 0; i < n; i++)
    if (!strcmp(ibv_get_device_name(list[i]), dev_name)) dev = list[i];
  if (!dev) {
    ibv_free_device_list(list);
    fail("device %s not found", dev_name);
  }
  c->ctx = ibv_open_device(dev);
  int e = errno;
  ibv_free_device_list(list);
  if (!c->ctx) fail("ibv_open_device(%s): %s", dev_name, strerror(e));
  if (ibv_query_device(c->ctx, &c->dev_attr)) fail("ibv_query_device");
  if (ibv_query_port(c->ctx, (uint8_t)c->port, &c->port_attr)) fail("ibv_query_port");
  if (c->port_attr.state != IBV_PORT_ACTIVE) fail("%s port not ACTIVE (state %d)", dev_name, c->port_attr.state);
  c->pd = ibv_alloc_pd(c->ctx);
  if (!c->pd) fail("ibv_alloc_pd: %s", strerror(errno));
}

void rdma_create_qp(RdmaCtx* c, int gid_index, uint32_t depth) {
  c->gid_index = gid_index;
  // ibv_create_cq(ctx, cqe, ctx, channel, vector); depth+1 per TN3205
  c->scq = ibv_create_cq(c->ctx, (int)depth + 1, nullptr, nullptr, 0);
  c->rcq = ibv_create_cq(c->ctx, (int)depth + 1, nullptr, nullptr, 0);
  if (!c->scq || !c->rcq) fail("ibv_create_cq(depth %u): %s", depth + 1, strerror(errno));
  ibv_qp_init_attr ia{};
  ia.send_cq = c->scq;
  ia.recv_cq = c->rcq;
  ia.cap.max_send_wr = depth;
  ia.cap.max_recv_wr = depth;
  ia.cap.max_send_sge = 1;
  ia.cap.max_recv_sge = 1;
  ia.qp_type = IBV_QPT_UC;
  c->qp = ibv_create_qp(c->pd, &ia);
  if (!c->qp) fail("ibv_create_qp(UC, depth %u): %s", depth, strerror(errno));
  ibv_qp_attr qa{};
  ibv_qp_init_attr qi{};
  if (ibv_query_qp(c->qp, &qa, IBV_QP_CAP, &qi) == 0) {
    c->max_send_wr = qa.cap.max_send_wr;
    c->max_recv_wr = qa.cap.max_recv_wr;
  }
  ibv_qp_attr init{};
  init.qp_state = IBV_QPS_INIT;
  init.pkey_index = 0;
  init.port_num = (uint8_t)c->port;
  init.qp_access_flags = 0;
  if (ibv_modify_qp(c->qp, &init, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    fail("QP->INIT: %s", strerror(errno));
}

namespace {
struct __attribute__((packed)) QpInfo {
  ibv_gid gid;
  uint16_t lid;
  uint32_t qpn, psn;
};
}  // namespace

void rdma_connect(RdmaCtx* c, int fd, double timeout_s) {
  QpInfo mine{}, peer{};
  ibv_gid gid{};
  if (ibv_query_gid(c->ctx, (uint8_t)c->port, c->gid_index, &gid))
    fail("ibv_query_gid(%d): %s", c->gid_index, strerror(errno));
  mine.gid = gid;
  mine.lid = c->port_attr.lid;
  mine.qpn = c->qp->qp_num;
  mine.psn = 7;
  boot_send(fd, &mine, sizeof mine);
  boot_recv(fd, &peer, sizeof peer, timeout_s);
  ibv_qp_attr rtr{};
  rtr.qp_state = IBV_QPS_RTR;
  rtr.path_mtu = IBV_MTU_4096;
  rtr.rq_psn = peer.psn;
  rtr.dest_qp_num = peer.qpn;
  rtr.ah_attr.dlid = peer.lid;
  rtr.ah_attr.sl = 0;
  rtr.ah_attr.src_path_bits = 0;
  rtr.ah_attr.port_num = (uint8_t)c->port;
  rtr.ah_attr.is_global = 1;
  rtr.ah_attr.grh.hop_limit = 1;
  rtr.ah_attr.grh.dgid = peer.gid;
  rtr.ah_attr.grh.sgid_index = (uint8_t)c->gid_index;
  if (ibv_modify_qp(c->qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN))
    fail("QP->RTR: %s", strerror(errno));
  ibv_qp_attr rts{};
  rts.qp_state = IBV_QPS_RTS;
  rts.sq_psn = mine.psn;
  if (ibv_modify_qp(c->qp, &rts, IBV_QP_STATE | IBV_QP_SQ_PSN)) fail("QP->RTS: %s", strerror(errno));
}

int rdma_post_recv_raw(RdmaCtx* c, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
  ibv_sge sge{};
  sge.addr = (uintptr_t)addr;
  sge.length = len;
  sge.lkey = lkey;
  ibv_recv_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  return ibv_post_recv(c->qp, &wr, &bad);
}

int rdma_post_send_raw(RdmaCtx* c, void* addr, uint32_t len, uint32_t lkey, uint64_t wr_id) {
  ibv_sge sge{};
  sge.addr = (uintptr_t)addr;
  sge.length = len;
  sge.lkey = lkey;
  ibv_send_wr wr{}, *bad = nullptr;
  wr.wr_id = wr_id;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_SEND;
  wr.send_flags = IBV_SEND_SIGNALED;
  return ibv_post_send(c->qp, &wr, &bad);
}

}  // namespace tpc
