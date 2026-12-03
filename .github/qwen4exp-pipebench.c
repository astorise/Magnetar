// An emulation of the 4K prompt's reads of the experts, without the GPU.
//
//   pipebench FILE MODE LAYERS BASE_MIB DEPTH PREFETCH_THREADS NON_EXPERT_MS EXPERT_COMPUTE_MS [SLICE_KIB [CHUNK_MIB]]
//
// A layer is three tables of 512 expert slices (SLICE bytes each, 0.5 MiB by
// default: the export's experts are 1.43 MB each); about 82 % of a layer's
// experts are needed (the 4K prompt's routing touches 422 of 512). A layer is:
// the non-expert nodes (a sleep), the hints, then the experts' reads in waves
// of 16 on 16 reader threads that copy out of the file's mapping (what the
// loader does) or out of a ring of buffers the prefetcher filled, while the
// Device's compute on a wave (a timestamp) overlaps the next wave's reads.
//
// MODE is one of:
//   none                no hints
//   mmap-expert         `madvise(WILLNEED)` on each expert's slices (all 512) of the DEPTH
//                       layers ahead, on the host's thread (what the Provider does)
//   mmap-expert-thread  the same on a thread of its own
//   mmap-table          `madvise(WILLNEED)` on each of a layer's three tables, DEPTH layers ahead
//   ring-whole          PREFETCH_THREADS threads read whole tables, 4 MiB at a time with
//                       O_DIRECT, into a ring of DEPTH layers
//   ring-whole-buffered the same through the page cache (`pread`)
//   ring-needed         the same for the runs of needed experts only (the oracle)
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { TABLES = 3, EXPERTS = 512, WAVE = 16, RUN_MAX = 16 };
static uint64_t CHUNK = 4 << 20;

static size_t SLICE = 524288;
static uint64_t TABLE_BYTES, LAYER_BYTES, BASE;
static int LAYERS, DEPTH, PREFETCH_THREADS;
static double NON_EXPERT_S, EXPERT_COMPUTE_S;
static int fd_buffered, fd_direct;
static unsigned char *map;
static const char *mode;
static atomic_ulong checksum;

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static void pause_for(double seconds) {
  if (seconds <= 0) return;
  struct timespec t = {(time_t)seconds, (long)((seconds - (time_t)seconds) * 1e9)};
  nanosleep(&t, NULL);
}
static uint32_t hash32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
  return x;
}
static int needed(int layer, int e) {
  return hash32((uint32_t)(layer * EXPERTS + e) * 2654435761U + 12345U) % 1000 < 820;
}
static uint64_t slice_off(int l, int t, int e) {
  return BASE + (uint64_t)l * LAYER_BYTES + (uint64_t)t * TABLE_BYTES + (uint64_t)e * SLICE;
}
static uint64_t disk_read_bytes(void) {
  FILE *f = fopen("/proc/self/io", "r");
  char line[256];
  uint64_t value = 0;
  if (!f) return 0;
  while (fgets(line, sizeof line, f))
    if (sscanf(line, "read_bytes: %lu", &value) == 1) break;
  fclose(f);
  return value;
}
static double cached_gb(void) {
  FILE *f = fopen("/proc/meminfo", "r");
  char line[256];
  unsigned long kb = 0;
  if (!f) return 0;
  while (fgets(line, sizeof line, f))
    if (sscanf(line, "Cached: %lu kB", &kb) == 1) break;
  fclose(f);
  return (double)kb / 1048576.0;
}

// ---- the readers: WAVE threads that copy an expert's three slices ----
static pthread_barrier_t start_b, done_b;
static int wave_n, wave_layer, wave_experts[WAVE], ring_mode;
static atomic_int quit;
static unsigned char **ring;
static void *reader(void *arg) {
  long idx = (long)arg;
  unsigned char *buf = aligned_alloc(4096, SLICE * TABLES);
  unsigned long sum = 0;
  for (;;) {
    pthread_barrier_wait(&start_b);
    if (atomic_load(&quit)) break;
    if (idx < wave_n) {
      int e = wave_experts[idx];
      for (int t = 0; t < TABLES; t++) {
        const unsigned char *src = ring_mode
            ? ring[wave_layer % DEPTH] + (uint64_t)t * TABLE_BYTES + (uint64_t)e * SLICE
            : map + slice_off(wave_layer, t, e);
        memcpy(buf + t * SLICE, src, SLICE);
      }
      sum += buf[0] + buf[SLICE * TABLES - 1];
    }
    pthread_barrier_wait(&done_b);
  }
  atomic_fetch_add(&checksum, sum);
  free(buf);
  return NULL;
}

// ---- the hints on the file's mapping ----
static int per_expert_hint, hint_depth;
static void hint_layer(int l, int all) {
  if (l >= LAYERS) return;
  if (per_expert_hint) {
    for (int t = 0; t < TABLES; t++)
      for (int e = 0; e < EXPERTS; e++)
        if (all || needed(l, e)) madvise(map + slice_off(l, t, e), SLICE, MADV_WILLNEED);
  } else {
    for (int t = 0; t < TABLES; t++) madvise(map + slice_off(l, t, 0), TABLE_BYTES, MADV_WILLNEED);
  }
}
// a hint thread: layers handed over through a counter
static atomic_int hint_target = -1;
static pthread_t hint_thread;
static void *hinter(void *unused) {
  (void)unused;
  int done = -1;
  while (!atomic_load(&quit)) {
    int target = atomic_load(&hint_target);
    if (done < target) {
      for (int l = done + 1; l <= target; l++) hint_layer(l, 1);
      done = target;
    } else {
      pause_for(0.0005);
    }
  }
  return NULL;
}

// ---- the ring and its prefetchers ----
typedef struct { uint64_t file_off, ring_off; uint32_t len; int layer; } Chunk;
static Chunk *chunks;
static size_t chunk_count, *layer_first;
static int *layer_chunks;
static atomic_int *layer_done;
static atomic_size_t next_chunk;
static atomic_int consumed;
static pthread_t pf[64];
static int buffered_ring;

static void build_chunks(int whole) {
  size_t cap = (size_t)LAYERS * (LAYER_BYTES / CHUNK + 4 * EXPERTS + 4);
  chunks = malloc(cap * sizeof(Chunk));
  layer_first = calloc(LAYERS + 1, sizeof(size_t));
  layer_chunks = calloc(LAYERS, sizeof(int));
  for (int l = 0; l < LAYERS; l++) {
    layer_first[l] = chunk_count;
    for (int t = 0; t < TABLES; t++) {
      if (whole) {
        for (uint64_t off = 0; off < TABLE_BYTES; off += CHUNK) {
          uint32_t len = (uint32_t)((TABLE_BYTES - off) < CHUNK ? (TABLE_BYTES - off) : CHUNK);
          chunks[chunk_count++] = (Chunk){slice_off(l, t, 0) + off, (uint64_t)t * TABLE_BYTES + off, len, l};
        }
      } else {
        for (int e = 0; e < EXPERTS;) {
          if (!needed(l, e)) { e++; continue; }
          int run = 1;
          while (e + run < EXPERTS && run < RUN_MAX && needed(l, e + run)) run++;
          chunks[chunk_count++] = (Chunk){slice_off(l, t, e), (uint64_t)t * TABLE_BYTES + (uint64_t)e * SLICE,
                                          (uint32_t)(run * SLICE), l};
          e += run;
        }
      }
    }
    layer_chunks[l] = (int)(chunk_count - layer_first[l]);
  }
}
static void *prefetcher(void *unused) {
  (void)unused;
  int fd = buffered_ring ? fd_buffered : fd_direct;
  for (;;) {
    size_t i = atomic_fetch_add(&next_chunk, 1);
    if (i >= chunk_count) break;
    Chunk c = chunks[i];
    while (c.layer >= atomic_load(&consumed) + DEPTH) {
      if (atomic_load(&quit)) return NULL;
      pause_for(0.0002);
    }
    unsigned char *dst = ring[c.layer % DEPTH] + c.ring_off;
    size_t done = 0;
    while (done < c.len) {
      ssize_t got = pread(fd, dst + done, c.len - done, (off_t)(c.file_off + done));
      if (got <= 0) { perror("pread"); exit(1); }
      done += (size_t)got;
    }
    atomic_fetch_add(&layer_done[c.layer], 1);
  }
  return NULL;
}

static void drop_cache(int fd, uint64_t from, uint64_t length) {
  sync();
  posix_fadvise(fd, (off_t)from, (off_t)length, POSIX_FADV_DONTNEED);
  FILE *f = fopen("/proc/sys/vm/drop_caches", "w");
  if (f) { fputs("1\n", f); fclose(f); }
}

int main(int argc, char **argv) {
  if (argc < 9) { fprintf(stderr, "usage\n"); return 2; }
  const char *path = argv[1];
  mode = argv[2];
  LAYERS = atoi(argv[3]);
  BASE = (uint64_t)atoll(argv[4]) << 20;
  DEPTH = atoi(argv[5]);
  PREFETCH_THREADS = atoi(argv[6]);
  NON_EXPERT_S = atof(argv[7]) / 1000.0;
  EXPERT_COMPUTE_S = atof(argv[8]) / 1000.0;
  if (argc > 9) SLICE = (size_t)atoi(argv[9]) << 10;
  if (argc > 10) CHUNK = (uint64_t)atoi(argv[10]) << 20;
  TABLE_BYTES = (uint64_t)EXPERTS * SLICE;
  LAYER_BYTES = TABLE_BYTES * TABLES;

  fd_buffered = open(path, O_RDONLY);
  fd_direct = open(path, O_RDONLY | O_DIRECT);
  struct stat st;
  if (fd_buffered < 0 || fstat(fd_buffered, &st) < 0) { perror("open"); return 2; }
  if (BASE + (uint64_t)LAYERS * LAYER_BYTES > (uint64_t)st.st_size) { fprintf(stderr, "file too small\n"); return 3; }
  map = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd_buffered, 0);
  if (map == MAP_FAILED) { perror("mmap"); return 2; }
  if (getenv("PIPEBENCH_RANDOM")) madvise(map, (size_t)st.st_size, MADV_RANDOM);

  int is_ring = strncmp(mode, "ring-", 5) == 0;
  ring_mode = is_ring;
  if (is_ring) {
    if (fd_direct < 0 && strcmp(mode, "ring-whole-buffered") != 0) { fprintf(stderr, "no O_DIRECT here\n"); return 4; }
    buffered_ring = strcmp(mode, "ring-whole-buffered") == 0;
    ring = malloc(sizeof(unsigned char *) * DEPTH);
    for (int s = 0; s < DEPTH; s++) {
      ring[s] = aligned_alloc(4096, LAYER_BYTES);
      memset(ring[s], 1, LAYER_BYTES);
    }
    build_chunks(strcmp(mode, "ring-needed") != 0);
    layer_done = calloc(LAYERS, sizeof(atomic_int));
  } else if (strcmp(mode, "mmap-expert") == 0 || strcmp(mode, "mmap-expert-thread") == 0) {
    per_expert_hint = 1;
  } else if (strcmp(mode, "mmap-table") == 0) {
    per_expert_hint = 0;
  } else if (strcmp(mode, "none") != 0) {
    fprintf(stderr, "unknown mode %s\n", mode);
    return 2;
  }
  hint_depth = DEPTH;

  drop_cache(fd_buffered, BASE, (uint64_t)LAYERS * LAYER_BYTES);
  double cached_before = cached_gb();
  uint64_t disk_before = disk_read_bytes();

  pthread_barrier_init(&start_b, NULL, WAVE + 1);
  pthread_barrier_init(&done_b, NULL, WAVE + 1);
  pthread_t readers[WAVE];
  for (long i = 0; i < WAVE; i++) pthread_create(&readers[i], NULL, reader, (void *)i);

  double started = now(), waiting = 0, hinting = 0;
  double compute_free = started;
  int hinted_through = -1, own_started = 0;
  for (int l = 0; l < LAYERS; l++) {
    pause_for(NON_EXPERT_S);
    double h0 = now();
    if (is_ring) {
      if (!own_started) {
        own_started = 1;
        for (int i = 0; i < PREFETCH_THREADS; i++) pthread_create(&pf[i], NULL, prefetcher, NULL);
      }
    } else if (strcmp(mode, "none") != 0) {
      int target = l + DEPTH;
      if (target >= LAYERS) target = LAYERS - 1;
      if (strcmp(mode, "mmap-expert-thread") == 0) {
        if (!own_started) { own_started = 1; pthread_create(&hint_thread, NULL, hinter, NULL); }
        if (target > atomic_load(&hint_target)) atomic_store(&hint_target, target);
        if (l == 0) hint_layer(0, 0); // the layer's own experts, as the arena does
      } else {
        int from = hinted_through < l - 1 ? l - 1 : hinted_through;
        for (int k = from + 1; k <= target; k++) hint_layer(k, 1);
        if (target > hinted_through) hinted_through = target;
        if (l == 0) hint_layer(0, 0);
      }
    }
    hinting += now() - h0;
    if (is_ring) {
      double w0 = now();
      while (atomic_load(&layer_done[l]) < layer_chunks[l]) pause_for(0.0002);
      waiting += now() - w0;
    }
    int list[EXPERTS], n = 0;
    for (int e = 0; e < EXPERTS; e++) if (needed(l, e)) list[n++] = e;
    int waves = (n + WAVE - 1) / WAVE;
    double per_wave = EXPERT_COMPUTE_S / waves;
    for (int w = 0; w < waves; w++) {
      wave_n = n - w * WAVE < WAVE ? n - w * WAVE : WAVE;
      wave_layer = l;
      for (int i = 0; i < wave_n; i++) wave_experts[i] = list[w * WAVE + i];
      double r0 = now();
      pthread_barrier_wait(&start_b);
      pthread_barrier_wait(&done_b);
      double r1 = now();
      if (!is_ring) waiting += r1 - r0;
      double begin = r1 > compute_free ? r1 : compute_free;
      compute_free = begin + per_wave;
    }
    double t = now();
    if (compute_free > t) pause_for(compute_free - t);
    atomic_store(&consumed, l + 1);
  }
  double total = now() - started;
  atomic_store(&quit, 1);
  pthread_barrier_wait(&start_b);
  for (int i = 0; i < WAVE; i++) pthread_join(readers[i], NULL);
  if (is_ring) for (int i = 0; i < PREFETCH_THREADS; i++) pthread_join(pf[i], NULL);
  if (own_started && !is_ring && strcmp(mode, "mmap-expert-thread") == 0) pthread_join(hint_thread, NULL);
  double disk = (double)(disk_read_bytes() - disk_before) / 1e9;
  printf("%-22s depth %d, %d prefetch threads, chunk %lu MiB: %6.2f s for %d layers; waiting for bytes %5.2f s, hints on the host %5.2f s; "
         "the disk read %5.1f GB (%4.2f GB/s); page cache %4.1f -> %4.1f GB\n",
         mode, DEPTH, PREFETCH_THREADS, (unsigned long)(CHUNK >> 20), total, LAYERS, waiting, hinting, disk, disk / total, cached_before, cached_gb());
  return (int)(atomic_load(&checksum) == 1);
}
