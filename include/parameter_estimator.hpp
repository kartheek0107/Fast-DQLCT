#pragma once
// =============================================================================
// parameter_estimator.hpp — Analytical O(N) LCT Parameter Selection
//
// Paper ref: Eq. (4)–(5): Instantaneous frequency slope → optimal chirp rate
//
// Algorithm:
//   1. Instantaneous frequency via central difference of analytic phase:
//      θ̇[n] = Im{ conj(z[n]) · (z[n+1] − z[n−1]) / 2 }
//      → avoids atan2 entirely: 4 muls + 2 adds per sample
//   2. Weighted linear regression for chirp rate:
//      α* = Σ(n−n̄)(θ̇[n]−θ̇̄) / Σ(n−n̄)²
//      Denominator = N(N²−1)/12 (integer arithmetic, single division)
//   3. ABCD construction: a = −α*, b = 1, c = 0, d = −1/α*
//
// Performance:
//   - Entire estimator is branchless arithmetic on contiguous arrays
//   - Compiler auto-vectorizes with #pragma omp simd
//   - Precomputed centered indices reused across frames
// =============================================================================

#include <cmath>
#include <cstddef>
#include <vector>

#include "simd_math.hpp"

namespace dqlct {

struct LCTParams {
    double a, b, c, d;

    [[nodiscard]] double det() const noexcept { return a * d - b * c; }
    [[nodiscard]] bool is_unimodular(double tol = 1e-10) const noexcept {
        return std::fabs(det() - 1.0) < tol;
    }
};

class AnalyticalParameterEstimator {
public:
    /// Construct for a given frame size. Precomputes centered indices.
    explicit AnalyticalParameterEstimator(std::size_t frame_size = 0) {
        if (frame_size > 0) prepare(frame_size);
    }

    /// Estimate optimal ABCD parameters from signal and its Hilbert transform.
    ///
    /// @param ps1         Real signal (station 1), length N
    /// @param hilbert_ps1 Hilbert transform of ps1, length N
    /// @param N           Signal length
    /// @return            Optimal LCTParams with ad − bc = 1
    [[nodiscard]] LCTParams estimate(
        const double* ps1, const double* hilbert_ps1, std::size_t N)
    {
        prepare(N);

        // ── Step 1: Instantaneous frequency via analytic signal ─────────────
        //
        // z[n] = ps1[n] + j·H{ps1}[n]    (analytic signal, j = imaginary unit)
        // θ̇[n] = Im{ conj(z[n]) · (z[n+1] − z[n−1]) } / (2·|z[n]|²)
        //
        // Expanded:
        //   conj(z[n]) = ps1[n] − j·H{ps1}[n]
        //   diff = z[n+1] − z[n−1] = (ps1[n+1]−ps1[n−1]) + j·(H[n+1]−H[n−1])
        //   Im{conj(z)·diff} = ps1[n]·(H[n+1]−H[n−1]) − H[n]·(ps1[n+1]−ps1[n−1])
        //   |z[n]|² = ps1[n]² + H[n]²
        //
        // Total: 4 muls + 2 adds + 1 sub + 1 div per sample (no atan2!)

        inst_freq_.resize(N);

        // Boundary: use forward/backward difference at edges
        {
            double r0 = ps1[0], h0 = hilbert_ps1[0];
            double r1 = ps1[1], h1 = hilbert_ps1[1];
            double norm_sq = r0 * r0 + h0 * h0;
            if (norm_sq > 1e-30) {
                inst_freq_[0] = (r0 * (h1 - h0) - h0 * (r1 - r0)) / norm_sq;
            } else {
                inst_freq_[0] = 0.0;
            }
        }

        // Interior: central difference (main hot loop)
        #pragma omp simd
        for (std::size_t n = 1; n < N - 1; ++n) {
            double rn = ps1[n], hn = hilbert_ps1[n];
            double dr = ps1[n + 1] - ps1[n - 1];
            double dh = hilbert_ps1[n + 1] - hilbert_ps1[n - 1];
            double norm_sq = rn * rn + hn * hn;
            // Branchless: if norm_sq ≈ 0, result is 0 (0/very_large = 0)
            double inv_norm = 1.0 / (norm_sq + 1e-30);
            inst_freq_[n] = (rn * dh - hn * dr) * 0.5 * inv_norm;
        }

        // Boundary: backward difference at end
        {
            std::size_t n = N - 1;
            double rn = ps1[n], hn = hilbert_ps1[n];
            double rp = ps1[n - 1], hp = hilbert_ps1[n - 1];
            double norm_sq = rn * rn + hn * hn;
            if (norm_sq > 1e-30) {
                inst_freq_[n] = (rn * (hn - hp) - hn * (rn - rp)) / norm_sq;
            } else {
                inst_freq_[n] = 0.0;
            }
        }

        // ── Step 2: Weighted linear regression for chirp rate ───────────────
        //
        // α* = Σ_n (n−n̄)·(θ̇[n]−θ̇̄) / Σ_n (n−n̄)²
        // Denominator = N(N²−1)/12 (precomputed as integer arithmetic)
        // Numerator: single-pass dot product

        // Compute mean of instantaneous frequency
        // Note: if_mean is not needed because Σ centered_n[i] = 0
        // so Σ centered_n[i]·(f[i] - f̄) = Σ centered_n[i]·f[i]
        // We keep the computation commented out for clarity:
        // double if_mean = 0.0;
        // for (size_t n = 0; n < N; ++n) if_mean += inst_freq_[n];
        // if_mean /= double(N);

        // Compute numerator: Σ centered_n[i] · (inst_freq[i] − mean)
        // = Σ centered_n[i] · inst_freq[i]  (since Σ centered_n[i] = 0)
        double numerator = 0.0;
        #pragma omp simd reduction(+:numerator)
        for (std::size_t n = 0; n < N; ++n) {
            numerator += centered_n_[n] * inst_freq_[n];
        }

        double alpha_star = numerator / denom_;

        // ── Step 3: Construct ABCD matrix ───────────────────────────────────
        //
        // α* = −a/b with b = 1:
        //   a = −α*,  b = 1,  c = 0,  d = −1/α*
        // Must satisfy ad − bc = 1: (−α*)(−1/α*) − 1·0 = 1 ✓
        //
        // Fallback to QFT when chirp is negligible:
        //   |α*| < threshold means the signal has no significant chirp.
        //   Using tiny α* creates extreme d = −1/α* ≈ −1e5, making the
        //   Bluestein transform ill-conditioned and amplifying round-off.
        constexpr double CHIRP_THRESHOLD = 0.01;

        if (std::fabs(alpha_star) < CHIRP_THRESHOLD) {
            // No significant chirp → use standard QFT
            return {0.0, 1.0, -1.0, 0.0};
        }

        double a = -alpha_star;
        double b = 1.0;
        double c = 0.0;
        double d = -1.0 / alpha_star;

        // Verify unimodularity (should be exact, but defensive)
        double det = a * d - b * c;
        if (std::fabs(det - 1.0) > 1e-8) {
            // Numerical correction: scale d to enforce ad − bc = 1
            d = (1.0 + b * c) / a;
        }

        return {a, b, c, d};
    }

    /// Convenience: estimate from QuaternionArray (uses w and y components)
    [[nodiscard]] LCTParams estimate_from_quaternion(
        const double* qw, const double* qy, std::size_t N)
    {
        return estimate(qw, qy, N);
    }

    [[nodiscard]] std::size_t frame_size() const noexcept { return frame_size_; }
    [[nodiscard]] double denominator() const noexcept { return denom_; }

private:
    std::size_t frame_size_ = 0;
    AlignedVector<double> centered_n_;  // (n − n̄), precomputed per frame size
    double denom_ = 0.0;               // N(N²−1)/12
    std::vector<double> inst_freq_;     // workspace for instantaneous frequency

    void prepare(std::size_t N) {
        if (N == frame_size_) return;
        frame_size_ = N;

        // Precompute centered indices: n − (N-1)/2
        centered_n_.resize(N);
        double center = static_cast<double>(N - 1) * 0.5;
        for (std::size_t n = 0; n < N; ++n) {
            centered_n_[n] = static_cast<double>(n) - center;
        }

        // Denominator: N(N²−1)/12 via integer arithmetic
        // For centered indices, Σ(n−n̄)² = N(N²−1)/12
        double Nd = static_cast<double>(N);
        denom_ = Nd * (Nd * Nd - 1.0) / 12.0;

        inst_freq_.resize(N);
    }
};

} // namespace dqlct
