// Host memory traffic of the expert misses' path, on this machine: what the copies from the page
// cache into page-locked buffers cost at 1 to 8 threads (memcpy, non-temporal stores, a read
// only), and what the GPU does with the same bytes (a copy from page-locked buffers, and a copy
// straight from the file's mapping registered with the driver).
#include <cuda_runtime.h>
#include <immintrin.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define CHUNK (480UL * 1024)
#define SLOT (1280UL * 1024)
#define SLOTS 64
#define POOL 2048

static double now() {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static unsigned char *map, *ring;
static size_t fsize;
static size_t offs[POOL];
static int mode, nthreads, per_thread;
static volatile unsigned long sink;
static unsigned long counter;

static void nt_copy(void *d, const void *s, size_t n) {
  __m256i *dd = (__m256i *)d;
  const __m256i *ss = (const __m256i *)s;
  for (size_t i = 0; i < n / 32; i++) _mm256_stream_si256(dd + i, _mm256_loadu_si256(ss + i));
  _mm_sfence();
}
static unsigned long sum_read(const void *s, size_t n) {
  const __m256i *ss = (const __m256i *)s;
  __m256i acc = _mm256_setzero_si256();
  for (size_t i = 0; i < n / 32; i++) acc = _mm256_add_epi64(acc, _mm256_loadu_si256(ss + i));
  unsigned long v[4];
  _mm256_storeu_si256((__m256i *)v, acc);
  return v[0] + v[1] + v[2] + v[3];
}
static void *work(void *a) {
  long id = (long)a;
  unsigned long s = 12345 + id * 7919, acc = 0;
  for (int i = 0; i < per_thread; i++) {
    s = s * 6364136223846793005UL + 1442695040888963407UL;
    size_t off = offs[(s >> 20) % POOL];
    unsigned long k = __sync_fetch_and_add(&counter, 1);
    unsigned char *dst = ring + (k % SLOTS) * SLOT;
    if (mode == 0) memcpy(dst, map + off, CHUNK);
    else if (mode == 1) nt_copy(dst, map + off, CHUNK);
    else acc += sum_read(map + off, CHUNK);
  }
  sink += acc;
  return 0;
}
static void check(cudaError_t e, const char *what) {
  if (e != cudaSuccess) printf("  %s: %s\n", what, cudaGetErrorString(e));
}
int main(int argc, char **argv) {
  int fd = open(argv[1], O_RDONLY);
  struct stat st;
  fstat(fd, &st);
  fsize = st.st_size;
  map = (unsigned char *)mmap(0, fsize, PROT_READ, MAP_SHARED, fd, 0);
  ring = (unsigned char *)aligned_alloc(4096, SLOT * SLOTS);
  memset(ring, 1, SLOT * SLOTS);
  unsigned long s = 99;
  for (int i = 0; i < POOL; i++) {
    s = s * 6364136223846793005UL + 1442695040888963407UL;
    offs[i] = ((s >> 16) % ((fsize - CHUNK) / 4096)) * 4096;
    for (size_t p = 0; p < CHUNK; p += 4096) sink += map[offs[i] + p];
  }
  const char *names[] = {"memcpy", "non-temporal copy", "read only"};
  int threads[] = {1, 2, 3, 4, 6, 8};
  printf("host: copying 480 KiB chunks of the file's mapping (%d chunks, %.1f GB) into a ring of %d buffers of 1.25 MiB\n",
         POOL, POOL * CHUNK / 1e9, SLOTS);
  for (int m = 0; m < 3; m++)
    for (int t = 0; t < 6; t++) {
      mode = m;
      nthreads = threads[t];
      per_thread = 6000 / nthreads;
      pthread_t th[8];
      double t0 = now();
      for (long i = 0; i < nthreads; i++) pthread_create(&th[i], 0, work, (void *)i);
      for (int i = 0; i < nthreads; i++) pthread_join(th[i], 0);
      double dt = now() - t0;
      printf("  %-18s %d threads: %6.2f GB/s of payload (%.0f us a chunk a thread)\n", names[m], nthreads,
             nthreads * per_thread * CHUNK / 1e9 / dt, dt / per_thread * 1e6);
    }
  // The GPU.
  int dev = 0;
  cudaGetDevice(&dev);
  int ro = -1, hostpt = -1;
  cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, dev);
  cudaDeviceGetAttribute(&hostpt, cudaDevAttrPageableMemoryAccessUsesHostPageTables, dev);
  printf("gpu: read-only host registration supported %d, pageable access through host page tables %d\n", ro, hostpt);
  unsigned char *pinned, *devbuf;
  check(cudaHostAlloc((void **)&pinned, SLOT * SLOTS, 0), "cudaHostAlloc");
  check(cudaMalloc((void **)&devbuf, SLOT * 64), "cudaMalloc");
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  for (int pass = 0; pass < 2; pass++) {
    double t0 = now();
    for (int i = 0; i < 4000; i++)
      cudaMemcpyAsync(devbuf + (i % 64) * SLOT, pinned + (i % SLOTS) * SLOT, CHUNK, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    double dt = now() - t0;
    if (pass) printf("  page-locked buffer to the Device: %.2f GB/s (%.0f us a chunk)\n", 4000 * CHUNK / 1e9 / dt, dt / 4000 * 1e6);
  }
  // Registering a chunk of the mapping for one copy.
  int ok = 0, failed = 0;
  double reg = 0, copy = 0, unreg = 0;
  cudaError_t first = cudaSuccess;
  for (int i = 0; i < 500; i++) {
    void *p = map + offs[i];
    double a = now();
    cudaError_t e = cudaHostRegister(p, CHUNK, cudaHostRegisterReadOnly);
    double b = now();
    if (e != cudaSuccess) {
      if (!failed) first = e;
      failed++;
      cudaGetLastError();
      continue;
    }
    cudaMemcpyAsync(devbuf + (i % 64) * SLOT, p, CHUNK, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    double c = now();
    cudaHostUnregister(p);
    double d = now();
    reg += b - a;
    copy += c - b;
    unreg += d - c;
    ok++;
  }
  printf("  a chunk of the mapping registered read-only, copied, unregistered: %d done, %d failed (first failure: %s)\n", ok,
         failed, failed ? cudaGetErrorString(first) : "none");
  if (ok) printf("    register %.0f us, copy %.0f us (%.2f GB/s), unregister %.0f us\n", reg / ok * 1e6, copy / ok * 1e6,
                 CHUNK * ok / 1e9 / copy, unreg / ok * 1e6);
  // The whole mapping registered once.
  size_t region = fsize < (4UL << 30) ? fsize : (4UL << 30);
  double a = now();
  cudaError_t e = cudaHostRegister(map, region, cudaHostRegisterReadOnly);
  double b = now();
  printf("  %.1f GB of the mapping registered at once: %s in %.2f s\n", region / 1e9, cudaGetErrorString(e), b - a);
  if (e == cudaSuccess) {
    double t0 = now();
    for (int i = 0; i < 4000; i++) cudaMemcpyAsync(devbuf + (i % 64) * SLOT, map + offs[i % POOL], CHUNK, cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
    double dt = now() - t0;
    printf("  from the registered mapping to the Device: %.2f GB/s (%.0f us a chunk)\n", 4000 * CHUNK / 1e9 / dt, dt / 4000 * 1e6);
    cudaHostUnregister(map);
  }
  return 0;
}
