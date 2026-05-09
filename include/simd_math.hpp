#pragma once
// =============================================================================
// simd_math.hpp — SIMD-accelerated math primitives for DQLCT HPC pipeline
//
// Provides:
//   - Aligned memory helpers
//   - Batch sincos computation
//   - Vectorised reductions (sum, dot)
//   - Compile-time SIMD feature detection
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

// ── SIMD feature detection ──────────────────────────────────────────────────
#if defined(__AVX2__)
#  include <immintrin.h>
#  define DQLCT_HAS_AVX2 1
#elif defined(__SSE4_2__) || defined(__SSE2__)
#  include <emmintrin.h>   // SSE2
#  include <smmintrin.h>   // SSE4.1
#  define DQLCT_HAS_SSE 1
#endif

#if defined(__FMA__)
#  define DQLCT_HAS_FMA 1
#endif

// ── Constants ───────────────────────────────────────────────────────────────
namespace dqlct {

inline constexpr double PI        = 3.14159265358979323846;
inline constexpr double TWO_PI    = 6.28318530717958647692;
inline constexpr double INV_SQRT2 = 0.70710678118654752440;

inline constexpr std::size_t CACHE_LINE   = 64;
inline constexpr std::size_t SIMD_ALIGN   = 32;  // AVX2 alignment
inline constexpr std::size_t TILE_SIZE    = 64;   // L1-cache-friendly tile

// ── Aligned allocator ───────────────────────────────────────────────────────

/// RAII wrapper for aligned heap allocation
template <typename T>
struct AlignedDeleter {
    void operator()(T* ptr) const noexcept {
        std::free(ptr);
    }
};

template <typename T>
using AlignedPtr = std::unique_ptr<T[], AlignedDeleter<T>>;

/// Allocate n elements of T with `alignment`-byte alignment, zero-initialised.
template <typename T>
[[nodiscard]] inline AlignedPtr<T> aligned_alloc_array(std::size_t n,
                                                       std::size_t alignment = SIMD_ALIGN)
{
    // aligned_alloc requires size to be a multiple of alignment
    std::size_t bytes = ((n * sizeof(T) + alignment - 1) / alignment) * alignment;
    void* raw = std::aligned_alloc(alignment, bytes);
    if (!raw) throw std::bad_alloc();
    std::memset(raw, 0, bytes);
    return AlignedPtr<T>(static_cast<T*>(raw));
}

/// STL-compatible aligned allocator for std::vector
template <typename T, std::size_t Align = SIMD_ALIGN>
struct AlignedAllocator {
    using value_type = T;

    /// Required by allocator_traits for rebind
    template <typename U>
    struct rebind { using other = AlignedAllocator<U, Align>; };

    AlignedAllocator() noexcept = default;
    template <class U> AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        // aligned_alloc requires size to be a multiple of alignment
        std::size_t bytes = ((n * sizeof(T) + Align - 1) / Align) * Align;
        void* p = std::aligned_alloc(Align, bytes);
        if (!p) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) noexcept { std::free(p); }

    friend bool operator==(const AlignedAllocator&, const AlignedAllocator&) noexcept { return true; }
    friend bool operator!=(const AlignedAllocator&, const AlignedAllocator&) noexcept { return false; }
};

/// Convenience alias
template <typename T>
using AlignedVector = std::vector<T, AlignedAllocator<T>>;

// ── Batch sincos ────────────────────────────────────────────────────────────

/// Compute sin and cos for an array of phases simultaneously.
/// Uses glibc sincos() which computes both in a single x87/SSE operation.
/// Results are stored in pre-allocated aligned arrays.
inline void batch_sincos(const double* __restrict__ phases,
                         double*       __restrict__ sin_out,
                         double*       __restrict__ cos_out,
                         std::size_t n) noexcept
{
    // Hint the compiler to vectorize
    #pragma omp simd aligned(phases, sin_out, cos_out: SIMD_ALIGN)
    for (std::size_t i = 0; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
        sincos(phases[i], &sin_out[i], &cos_out[i]);
#else
        sin_out[i] = std::sin(phases[i]);
        cos_out[i] = std::cos(phases[i]);
#endif
    }
}

/// Scalar sincos wrapper
inline void fast_sincos(double theta, double& s, double& c) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    sincos(theta, &s, &c);
#else
    s = std::sin(theta);
    c = std::cos(theta);
#endif
}

// ── Vectorised reductions ───────────────────────────────────────────────────

/// Sum an aligned array of doubles.
inline double vector_sum(const double* __restrict__ data, std::size_t n) noexcept {
    double acc = 0.0;
    #pragma omp simd reduction(+:acc) aligned(data: SIMD_ALIGN)
    for (std::size_t i = 0; i < n; ++i) {
        acc += data[i];
    }
    return acc;
}

/// Dot product of two arrays (unaligned-safe, still SIMD-vectorized).
inline double vector_dot(const double* __restrict__ a,
                         const double* __restrict__ b,
                         std::size_t n) noexcept
{
    double acc = 0.0;
    #pragma omp simd reduction(+:acc)
    for (std::size_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

/// Element-wise a[i]*a[i] + b[i]*b[i] + c[i]*c[i] + d[i]*d[i] → out[i]
inline void vector_norm_sq_4(const double* __restrict__ w,
                             const double* __restrict__ x,
                             const double* __restrict__ y,
                             const double* __restrict__ z,
                             double*       __restrict__ out,
                             std::size_t n) noexcept
{
    #pragma omp simd aligned(w, x, y, z, out: SIMD_ALIGN)
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = w[i]*w[i] + x[i]*x[i] + y[i]*y[i] + z[i]*z[i];
    }
}

/// Element-wise sqrt (supports in-place: in == out is valid)
inline void vector_sqrt(const double* in,
                        double*       out,
                        std::size_t n) noexcept
{
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::sqrt(in[i]);
    }
}

/// Element-wise max-abs for normalization
inline double vector_max_abs(const double* __restrict__ data, std::size_t n) noexcept {
    double mx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double v = std::fabs(data[i]);
        if (v > mx) mx = v;
    }
    return mx;
}

/// Element-wise scale: out[i] = data[i] * scale
inline void vector_scale(const double* __restrict__ data,
                         double scale,
                         double*       __restrict__ out,
                         std::size_t n) noexcept
{
    #pragma omp simd aligned(data, out: SIMD_ALIGN)
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = data[i] * scale;
    }
}

} // namespace dqlct
