#pragma once
// =============================================================================
// dqlct_transform.hpp — Discrete Quaternion Linear Canonical Transform (DQLCT)
//
// Two implementations:
//   1. O(N²) direct   — reference, for validation
//   2. O(N log N) fast — Bluestein chirp-Z, for production
//
// Bluestein decomposition:
//   m·n = ½[m² + n² − (m−n)²]
//   → exp_j(phase) factors into pre-chirp × convolution × post-chirp
//   → convolution via FFT: 4 forward + 4 inverse FFTs
//   → "two-for-one" trick: only 2+2 = 4 FFTs total
//
// HPC features:
//   - All chirp/twiddle/FFT tables precomputed in constructor
//   - Pre-allocated per-thread working buffers (zero malloc in hot path)
//   - Two-for-one real FFT packing (halves FFT count)
//   - Precomputed chirp FFTs (reused across calls)
//   - OpenMP parallelism at frame level
// =============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "fft_engine.hpp"
#include "quaternion.hpp"
#include "simd_math.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace dqlct {

// ── Standard ABCD matrices ──────────────────────────────────────────────────

struct ABCDMatrix {
    double a, b, c, d;

    [[nodiscard]] double det() const noexcept { return a * d - b * c; }
    [[nodiscard]] bool is_unimodular(double tol = 1e-10) const noexcept {
        return std::fabs(det() - 1.0) < tol;
    }
};

/// Standard matrix configurations.
[[nodiscard]] inline std::unordered_map<std::string, ABCDMatrix> create_standard_matrices() {
    return {
        {"QFT",              {0.0, 1.0, -1.0, 0.0}},
        {"Fractional_45deg", {std::cos(PI / 4.0), std::sin(PI / 4.0),
                              -std::sin(PI / 4.0), std::cos(PI / 4.0)}},
        {"Fractional_30deg", {std::cos(PI / 6.0), std::sin(PI / 6.0),
                              -std::sin(PI / 6.0), std::cos(PI / 6.0)}},
        {"Custom",           {1.0, 0.5, 0.0, 1.0}},
    };
}

// ── QLCT1D class ────────────────────────────────────────────────────────────

class QLCT1D {
public:
    /// Construct with signal length and ABCD parameters.
    QLCT1D(std::size_t N, double a, double b, double c, double d, double dt = 1.0);

    /// Construct from matrix name.
    QLCT1D(std::size_t N, const std::string& matrix_type, double dt = 1.0);

    // ── Fast transforms (Bluestein O(N log N)) ──────────────────────────────

    /// Forward DQLCT via Bluestein. Default, used by pipeline.
    [[nodiscard]] QuaternionArray direct_transform(const QuaternionArray& signal) const;

    /// Inverse DQLCT via Bluestein.
    [[nodiscard]] QuaternionArray inverse_transform(const QuaternionArray& spectrum) const;

    // ── Reference transforms (O(N²), for validation) ────────────────────────

    [[nodiscard]] QuaternionArray direct_transform_naive(const QuaternionArray& signal) const;
    [[nodiscard]] QuaternionArray inverse_transform_naive(const QuaternionArray& spectrum) const;

    // ── Accessors ───────────────────────────────────────────────────────────

    [[nodiscard]] std::size_t N() const noexcept { return N_; }
    [[nodiscard]] ABCDMatrix matrix() const noexcept { return {a_, b_, c_, d_}; }
    [[nodiscard]] double dt() const noexcept { return dt_; }
    [[nodiscard]] double du() const noexcept { return du_; }

private:
    std::size_t N_;
    double a_, b_, c_, d_;
    double dt_, du_;
    double norm_factor_;

    // ── O(N²) direct tables ─────────────────────────────────────────────────
    AlignedVector<double> chirp_in_;
    AlignedVector<double> twiddle_base_;
    AlignedVector<double> chirp_out_;

    void precompute_direct_tables();

    // ── Bluestein O(N log N) state ──────────────────────────────────────────
    std::size_t M_;          // FFT length = next_pow2(2N − 1)
    FFTPlan fft_plan_;

    // Pre-chirp tables: cos/sin of (chirp_in[n] − π·n²/N)
    AlignedVector<double> fwd_pre_cos_, fwd_pre_sin_;
    AlignedVector<double> inv_pre_cos_, inv_pre_sin_;

    // Post-chirp tables: cos/sin of (chirp_out[m] − π·m²/N)
    AlignedVector<double> fwd_post_cos_, fwd_post_sin_;
    AlignedVector<double> inv_post_cos_, inv_post_sin_;

    // Precomputed FFTs of the Bluestein chirp sequence (complex, interleaved)
    // CW = FFT(cos(π·k²/N)),  SW = FFT(sin(π·k²/N)),  zero-padded to M
    AlignedVector<double> chirp_cos_fft_;   // length 2*M
    AlignedVector<double> chirp_sin_fft_;   // length 2*M
    // Conjugated chirp FFTs for inverse
    AlignedVector<double> chirp_cos_fft_inv_;
    AlignedVector<double> chirp_sin_fft_inv_;

    // Per-thread working buffers (pre-allocated, zero malloc in hot path)
    struct WorkBuf {
        std::vector<double> pad_a, pad_b;      // zero-padded input, length M each
        std::vector<double> fft_a, fft_b;      // FFT output (complex interleaved), 2*M
        std::vector<double> work;              // scratch for two-for-one, 2*M
        std::vector<double> out_a, out_b;      // frequency domain result, 2*M
        std::vector<double> ifft_a, ifft_b;    // time domain result, M each
    };
    mutable std::vector<WorkBuf> thread_bufs_;

    void precompute_bluestein_tables();
    void allocate_work_buffers();

    [[nodiscard]] WorkBuf& get_work_buf() const;

    // Internal Bluestein implementation
    [[nodiscard]] QuaternionArray bluestein_transform(
        const QuaternionArray& input,
        const double* pre_cos, const double* pre_sin,
        const double* post_cos, const double* post_sin,
        const double* cw_fft, const double* sw_fft) const;
};

// ── Validation functions ────────────────────────────────────────────────────

struct ValidationResults {
    double energy_in       = 0.0;
    double energy_out      = 0.0;
    double energy_error    = 0.0;
    double recon_mean_error = 0.0;
    double recon_max_error  = 0.0;
    double linearity_error = 0.0;
    int    tests_passed    = 0;
};

void test_energy_conservation(const QLCT1D& qlct,
                              const QuaternionArray& signal,
                              double& E_in, double& E_out, double& error);

void test_reconstruction(const QLCT1D& qlct,
                         const QuaternionArray& signal,
                         QuaternionArray& reconstructed,
                         double& mean_error, double& max_error);

double test_linearity(const QLCT1D& qlct,
                      const QuaternionArray& signal1,
                      const QuaternionArray& signal2,
                      double alpha = 2.0, double beta = 3.0);

ValidationResults validate_dqlct(const QLCT1D& qlct, const QuaternionArray& test_signal);

} // namespace dqlct