#pragma once
// =============================================================================
// metrics.hpp — Complete Evaluation Metrics Suite
//
// Paper ref: Section 6
//
// Metrics: RMSE, Spectral Entropy, Energy Compaction, TDOA Jitter,
//          Peak Prominence (IS-CosH already in spectral_distance.hpp)
//
// Performance:
//   - RMSE: vector_dot on diff, single sqrt
//   - Spectral Entropy: fast log2 via CLZ
//   - Energy Compaction: partial_sort for top-K
//   - TDOA Jitter: Welford's online variance (O(1) memory)
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "quaternion.hpp"
#include "simd_math.hpp"

namespace dqlct {

namespace metrics {

// ── RMSE ────────────────────────────────────────────────────────────────────
//
// √((1/N) Σ (s[i] − ŝ[i])²) — single SIMD pass + one sqrt

[[nodiscard]] inline double rmse(const double* original, const double* reconstructed,
                                  std::size_t n)
{
    double sum = 0.0;
    #pragma omp simd reduction(+:sum)
    for (std::size_t i = 0; i < n; ++i) {
        double d = original[i] - reconstructed[i];
        sum += d * d;
    }
    return std::sqrt(sum / static_cast<double>(n));
}

/// Quaternion RMSE: component-wise across SoA arrays
[[nodiscard]] inline double rmse_quaternion(
    const QuaternionArray& original,
    const QuaternionArray& reconstructed)
{
    std::size_t n = std::min(original.size(), reconstructed.size());
    double sum = 0.0;

    const double *ow = original.w(), *ox = original.x();
    const double *oy = original.y(), *oz = original.z();
    const double *rw = reconstructed.w(), *rx = reconstructed.x();
    const double *ry = reconstructed.y(), *rz = reconstructed.z();

    #pragma omp simd reduction(+:sum)
    for (std::size_t i = 0; i < n; ++i) {
        double dw = ow[i] - rw[i], dx = ox[i] - rx[i];
        double dy = oy[i] - ry[i], dz = oz[i] - rz[i];
        sum += dw*dw + dx*dx + dy*dy + dz*dz;
    }
    return std::sqrt(sum / static_cast<double>(4 * n));
}

// ── Spectral Entropy ────────────────────────────────────────────────────────
//
// H = −Σ p_k · log2(p_k),  where p_k = |X_k|² / Σ|X_k|²
// Higher entropy → more spread out (noisy), lower → concentrated (clean)

[[nodiscard]] inline double spectral_entropy(const double* spectrum_power,
                                              std::size_t n)
{
    // Compute total power
    double total = 0.0;
    #pragma omp simd reduction(+:total)
    for (std::size_t i = 0; i < n; ++i) total += spectrum_power[i];

    if (total < 1e-30) return 0.0;

    double inv_total = 1.0 / total;
    double entropy = 0.0;

    #pragma omp simd reduction(+:entropy)
    for (std::size_t i = 0; i < n; ++i) {
        double p = spectrum_power[i] * inv_total;
        if (p > 1e-30) {
            entropy -= p * std::log2(p);
        }
    }
    return entropy;
}

/// Spectral entropy from quaternion spectrum
[[nodiscard]] inline double spectral_entropy_quaternion(const QuaternionArray& spectrum) {
    std::size_t n = spectrum.size();
    auto norms_sq = aligned_alloc_array<double>(n);
    spectrum.norm_squared_batch(norms_sq.get());
    return spectral_entropy(norms_sq.get(), n);
}

// ── Energy Compaction ───────────────────────────────────────────────────────
//
// What fraction of total energy is captured by the top-K coefficients?
// Uses partial_sort for O(N + K·log(K)) instead of full sort O(N·log(N))

[[nodiscard]] inline double energy_compaction(
    const QuaternionArray& spectrum, std::size_t top_k)
{
    std::size_t n = spectrum.size();
    if (n == 0 || top_k == 0) return 0.0;
    top_k = std::min(top_k, n);

    // Compute norm² for all coefficients
    std::vector<double> norms_sq(n);
    auto buf = aligned_alloc_array<double>(n);
    spectrum.norm_squared_batch(buf.get());
    std::memcpy(norms_sq.data(), buf.get(), n * sizeof(double));

    // Total energy
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += norms_sq[i];
    if (total < 1e-30) return 0.0;

    // partial_sort to find top-K largest
    std::partial_sort(norms_sq.begin(),
                      norms_sq.begin() + static_cast<std::ptrdiff_t>(top_k),
                      norms_sq.end(), std::greater<>{});

    // Sum top-K
    double top_energy = 0.0;
    for (std::size_t i = 0; i < top_k; ++i) top_energy += norms_sq[i];

    return top_energy / total;
}

/// Energy compaction ratio: find K such that top-K captures given fraction
[[nodiscard]] inline std::size_t compaction_count(
    const QuaternionArray& spectrum, double target_ratio = 0.95)
{
    std::size_t n = spectrum.size();
    if (n == 0) return 0;

    std::vector<double> norms_sq(n);
    auto buf = aligned_alloc_array<double>(n);
    spectrum.norm_squared_batch(buf.get());
    std::memcpy(norms_sq.data(), buf.get(), n * sizeof(double));

    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += norms_sq[i];
    if (total < 1e-30) return n;

    // Full sort for this utility function
    std::sort(norms_sq.begin(), norms_sq.end(), std::greater<>{});

    double cumsum = 0.0;
    double target = total * target_ratio;
    for (std::size_t k = 0; k < n; ++k) {
        cumsum += norms_sq[k];
        if (cumsum >= target) return k + 1;
    }
    return n;
}

// ── Welford's Online Variance (TDOA Jitter) ─────────────────────────────────
//
// O(1) memory running variance computation for Monte Carlo trials.

class WelfordVariance {
public:
    void update(double value) noexcept {
        ++count_;
        double delta = value - mean_;
        mean_ += delta / static_cast<double>(count_);
        double delta2 = value - mean_;
        m2_ += delta * delta2;
    }

    [[nodiscard]] double mean() const noexcept { return mean_; }
    [[nodiscard]] double variance() const noexcept {
        return count_ > 1 ? m2_ / static_cast<double>(count_ - 1) : 0.0;
    }
    [[nodiscard]] double stddev() const noexcept { return std::sqrt(variance()); }
    [[nodiscard]] std::size_t count() const noexcept { return count_; }

    void reset() noexcept { count_ = 0; mean_ = 0.0; m2_ = 0.0; }

private:
    std::size_t count_ = 0;
    double mean_ = 0.0;
    double m2_ = 0.0;
};

// ── Peak Prominence ─────────────────────────────────────────────────────────
//
// Ratio of primary peak to secondary sidelobe maximum.
// Single-pass dual-max tracking.

struct PeakProminenceResult {
    double primary_peak;
    double secondary_peak;
    double prominence;      // primary / secondary
    std::size_t peak_index;
};

[[nodiscard]] inline PeakProminenceResult peak_prominence(
    const double* data, std::size_t n)
{
    PeakProminenceResult r{};
    if (n == 0) return r;

    double max1 = -1e300, max2 = -1e300;
    std::size_t idx1 = 0;

    for (std::size_t i = 0; i < n; ++i) {
        double v = std::fabs(data[i]);
        if (v > max1) {
            max2 = max1;
            max1 = v;
            idx1 = i;
        } else if (v > max2) {
            max2 = v;
        }
    }

    r.primary_peak   = max1;
    r.secondary_peak = max2;
    r.prominence     = (max2 > 1e-30) ? max1 / max2 : 1e6;
    r.peak_index     = idx1;
    return r;
}

// ── SNR computation ─────────────────────────────────────────────────────────

[[nodiscard]] inline double compute_snr_db(
    const double* clean, const double* noisy, std::size_t n)
{
    double p_signal = vector_dot(clean, clean, n);
    double p_noise = 0.0;
    #pragma omp simd reduction(+:p_noise)
    for (std::size_t i = 0; i < n; ++i) {
        double d = noisy[i] - clean[i];
        p_noise += d * d;
    }
    if (p_noise < 1e-30) return 100.0;
    return 10.0 * std::log10(p_signal / p_noise);
}

} // namespace metrics
} // namespace dqlct
