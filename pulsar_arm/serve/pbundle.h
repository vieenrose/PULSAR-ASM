/* pbundle.h -- llamafile-style self-appended PBUNDLE1 footer format.
   Payloads are 4096-byte aligned and appended after the thin ELF binary; an
   80-byte footer at exact EOF describes their offsets/lengths. */
#ifndef PBUNDLE_H
#define PBUNDLE_H
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#define PBUNDLE_ALIGN 4096ULL

typedef struct {
    char magic[8];       /* "PBUNDLE1" */
    uint64_t gguf_off;   /* 4096-aligned offset in file (0 = absent) */
    uint64_t gguf_len;
    uint64_t tok_off;    /* 4096-aligned offset in file (0 = absent) */
    uint64_t tok_len;
    uint64_t cuda_off;   /* 4096-aligned offset of embedded CUDA engine ELF (0 = absent) */
    uint64_t cuda_len;
    uint64_t snap_off;   /* 4096-aligned offset of pre-warmed CPU prefix .snap (0 = absent) */
    uint64_t snap_len;
    uint64_t crc64;      /* FNV-1a 64-bit over the preceding 72 bytes */
} __attribute__((packed)) PBundleFooter;

typedef char pbundle_size_check[(sizeof(PBundleFooter) == 80) ? 1 : -1];

static uint64_t pbundle_fnv(const void *p, size_t n) {
    const uint8_t *b = (const uint8_t *)p;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h;
}

static int pbundle_footer_valid(const PBundleFooter *f, uint64_t file_size) {
    if (memcmp(f->magic, "PBUNDLE1", 8) != 0) return 0;
    if (pbundle_fnv(f, 72) != f->crc64) return 0;
    if (file_size < sizeof(PBundleFooter)) return 0;
    uint64_t offs[4] = { f->gguf_off, f->tok_off, f->cuda_off, f->snap_off };
    uint64_t lens[4] = { f->gguf_len, f->tok_len, f->cuda_len, f->snap_len };
    for (int i = 0; i < 4; i++) {
        if (lens[i] == 0) { if (offs[i] != 0) return 0; continue; }
        if (offs[i] == 0 || (offs[i] & (PBUNDLE_ALIGN - 1)) != 0) return 0;
        if (offs[i] > file_size - sizeof(PBundleFooter)) return 0;
        if (lens[i] > file_size - sizeof(PBundleFooter) - offs[i]) return 0;
    }
    return 1;
}

static int pbundle_read_footer_fd(int fd, PBundleFooter *out, uint64_t *file_size) {
    struct stat st;
    if (fstat(fd, &st) != 0) return 0;
    uint64_t sz = (uint64_t)st.st_size;
    if (file_size) *file_size = sz;
    if (sz < sizeof(PBundleFooter)) return 0;
    PBundleFooter f;
    if (pread(fd, &f, sizeof f, (off_t)(sz - sizeof f)) != (ssize_t)sizeof f) return 0;
    if (!pbundle_footer_valid(&f, sz)) return 0;
    if (out) *out = f;
    return 1;
}

static int pbundle_read_self(PBundleFooter *out, uint64_t *file_size) {
    int fd = open("/proc/self/exe", O_RDONLY);
    if (fd < 0) return 0;
    int ok = pbundle_read_footer_fd(fd, out, file_size);
    close(fd);
    return ok;
}
#endif
