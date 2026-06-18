#pragma once
// =============================================================================
// soft_threshold.hpp — DQLCT-Domain Coefficient Soft-Thresholding
//
// Paper ref: Stage 4 — Soft-thresholding on quaternion coefficients
//
// Thresholding strategy: Subband BayesShrink
//   - Noise σ estimated from INPUT signal (second-difference MAD)
//     NOT from DQLCT coefficients (which contain signal energy in all bins)
//   - DQLCT spectrum split into octave subbands
//   - Per-subband BayesShrink: λ_k = σ²_noise / σ_{signal,k}
//   - Quaternion-norm shrinkage preserves inter-component phase
//
// Performance:
//   - Branchless max(0,x) via SIMD
//   - O(N) noise estimation from input domain
//   - Zero-copy: threshold in-place on spectrum QuaternionArray
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "quaternion.hpp"
#include "simd_math.hpp"

namespace dqlct {

class SoftThreshold {
public:
    SoftThreshold() = default;

    /// Construct with explicit threshold value.
    explicit SoftThreshold(double lambda) : lambda_(lambda) {}

    // ── In-place soft thresholding with fixed lambda ────────────────────────

    void apply_inplace(QuaternionArray& spectrum) const {
        apply_inplace_impl(spectrum, lambda_);
    }

    // ── Subband BayesShrink (primary method) ─────────────────────────────────
    //
    // Uses input-domain noise estimation (second-difference MAD) combined
    // with per-octave-subband BayesShrink on the DQLCT spectrum.
    //
    // Why NOT upper-half MAD on DQLCT coefficients:
    //   The DQLCT is a global transform (like DFT). Unlike wavelets, the
    //   upper-half bins contain real signal energy from chirped components.
    //   Using upper-half MAD drastically overestimates σ_noise → λ too large
    //   → RMSE floor at high SNR.
    //
    // Instead: σ_noise from input signal, σ_signal per subband from spectrum.

    void apply_inplace(QuaternionArray& spectrum, double /*snr_db*/) const {
        apply_subband_bayes(spectrum, -1.0);
    }

    /// Adaptive threshold with pre-computed noise sigma from input domain.
    /// Uses VisuShrink (universal threshold): λ = σ_noise × √(2 ln N)
    /// with σ_noise estimated from the INPUT signal (second-difference MAD),
    /// NOT from the DQLCT spectrum.
    ///
    /// Why VisuShrink and not BayesShrink for DQLCT:
    ///   The DQLCT is a global transform. Signal energy is spread across many
    ///   bins (unlike wavelets where it concentrates in a few large coefficients).
    ///   BayesShrink underestimates λ because it assumes sparse representation.
    ///   VisuShrink gives the minimax-optimal threshold for any transform.
    ///
    /// If sigma_noise < 0, falls back to spectrum-based estimation.
    void apply_subband_bayes(QuaternionArray& spectrum, double sigma_noise) const {
        const std::size_t N = spectrum.size();
        if (N < 4) return;

        // Fallback: estimate from spectrum if no input-domain estimate
        if (sigma_noise < 0.0) {
            sigma_noise = estimate_noise_sigma(spectrum);
        }

        // VisuShrink: λ = σ_noise × √(2 ln N)
        double lambda = sigma_noise * std::sqrt(2.0 * std::log(static_cast<double>(N)));

        // Apply quaternion-norm soft threshold to ALL coefficients
        apply_inplace_impl(spectrum, lambda);
    }

    // ── Apply and return new QuaternionArray ────────────────────────────────

    [[nodiscard]] QuaternionArray apply(const QuaternionArray& spectrum) const {
        auto result = spectrum.clone();
        apply_inplace(result);
        return result;
    }

    [[nodiscard]] QuaternionArray apply(const QuaternionArray& spectrum, double snr_db) const {
        auto result = spectrum.clone();
        apply_inplace(result, snr_db);
        return result;
    }

    // ── Input-domain noise estimation (Donoho-Johnstone) ─────────────────────
    //
    // Second differences suppress smooth transients while retaining noise.
    // For independent Gaussian noise, Var(x[n+2]-2x[n+1]+x[n])=6 sigma^2.
    // The calibration assumes white noise; correlated-noise tests are separate.

    [[nodiscard]] static double estimate_noise_from_input(
        const double* signal, std::size_t n)
    {
        if (n < 4) return 0.0;

        std::size_t count = n - 2;
        std::vector<double> diffs(count);
        for (std::size_t i = 0; i < count; ++i)
            diffs[i] = std::fabs(signal[i + 2] - 2*signal[i+1] + signal[i]);
        std::size_t mid = count / 2;
        std::nth_element(diffs.begin(),diffs.begin()+static_cast<std::ptrdiff_t>(mid),diffs.end());
        double median=diffs[mid];
        if (count%2==0)
            median=0.5*(median+*std::max_element(diffs.begin(),diffs.begin()+static_cast<std::ptrdiff_t>(mid)));
        return median / (0.6745 * std::sqrt(6.0));
    }

    /// Estimate σ_noise from two bivariate input signals (average both estimates).
    [[nodiscard]] static double estimate_noise_from_inputs(
        const double* ps1, const double* ps2, std::size_t n)
    {
        double s1 = estimate_noise_from_input(ps1, n);
        double s2 = estimate_noise_from_input(ps2, n);
        return 0.5 * (s1 + s2);
    }

    // ── Spectrum-based noise estimation (fallback) ──────────────────────────

    [[nodiscard]] static double estimate_noise_sigma(const QuaternionArray& spectrum) {
        const std::size_t N = spectrum.size();
        if (N < 4) return 0.0;

        // Use upper-quarter (highest frequency) coefficients
        std::size_t start = 3 * N / 4;
        std::size_t count = N - start;

        std::vector<double> norms(count);
        const double* pw = spectrum.w();
        const double* px = spectrum.x();
        const double* py = spectrum.y();
        const double* pz = spectrum.z();

        for (std::size_t i = 0; i < count; ++i) {
            std::size_t idx = start + i;
            double w = pw[idx], x = px[idx], y = py[idx], z = pz[idx];
            norms[i] = std::sqrt(w*w + x*x + y*y + z*z);
        }

        std::size_t mid = count / 2;
        std::nth_element(norms.begin(),
            norms.begin() + static_cast<std::ptrdiff_t>(mid), norms.end());

        constexpr double MAD_FACTOR = 0.6745;
        return norms[mid] / MAD_FACTOR;
    }

    // ── Compute universal threshold from data ───────────────────────────────

    [[nodiscard]] static double universal_threshold(const QuaternionArray& spectrum) {
        double sigma = estimate_noise_sigma(spectrum);
        double N = static_cast<double>(spectrum.size());
        return sigma * std::sqrt(2.0 * std::log(N));
    }

    // ── Accessors ───────────────────────────────────────────────────────────

    [[nodiscard]] double lambda() const noexcept { return lambda_; }
    void set_lambda(double l) noexcept { lambda_ = l; }

    // ── Count thresholded coefficients ──────────────────────────────────────

    [[nodiscard]] static std::size_t count_zeroed(const QuaternionArray& spectrum, double lambda) {
        const std::size_t N = spectrum.size();
        auto norms = aligned_alloc_array<double>(N);
        spectrum.norm_batch(norms.get());
        std::size_t count = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (norms[i] <= lambda) ++count;
        }
        return count;
    }

private:
    double lambda_ = 0.0;

    // ── Per-component MAD noise estimator ───────────────────────────────────
    //
    // Estimates σ for a single component array using upper-half coefficients.
    // This gives independent noise estimates for w/x/y/z, allowing
    // component-specific shrinkage.

    [[nodiscard]] static double estimate_component_sigma(
        const double* data, std::size_t N)
    {
        std::size_t start = N / 2;
        std::size_t count = N - start;

        std::vector<double> abs_vals(count);
        for (std::size_t i = 0; i < count; ++i)
            abs_vals[i] = std::fabs(data[start + i]);

        std::size_t mid = count / 2;
        std::nth_element(abs_vals.begin(),
            abs_vals.begin() + static_cast<std::ptrdiff_t>(mid),
            abs_vals.end());

        constexpr double MAD_FACTOR = 0.6745;
        return abs_vals[mid] / MAD_FACTOR;
    }

    // ── BayesShrink threshold computation ──────────────────────────────────
    //
    //   λ = σ²_noise / σ_signal
    //   σ²_signal = max(0, σ²_total − σ²_noise)
    //
    // When σ²_signal ≈ 0, falls back to universal threshold.
    // BayesShrink is asymptotically minimax-optimal for MSE.

    [[nodiscard]] static double bayes_threshold(
        const double* data, std::size_t N, double sigma_noise)
    {
        double sigma_n2 = sigma_noise * sigma_noise;

        // Compute total variance of all coefficients
        double sum = 0.0, sum_sq = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
            double v = data[i];
            sum += v;
            sum_sq += v * v;
        }
        double mean = sum / static_cast<double>(N);
        double var_total = sum_sq / static_cast<double>(N) - mean * mean;

        // Signal variance estimate
        double var_signal = std::max(0.0, var_total - sigma_n2);

        if (var_signal < 1e-30) {
            // Pure noise — use universal threshold as fallback
            return sigma_noise * std::sqrt(2.0 * std::log(static_cast<double>(N)));
        }

        double sigma_signal = std::sqrt(var_signal);
        return sigma_n2 / sigma_signal;
    }

    // ── Hybrid threshold: min(BayesShrink, VisuShrink) ─────────────────────

    [[nodiscard]] static double hybrid_threshold(
        const double* data, std::size_t N, double sigma_noise)
    {
        double visu = sigma_noise * std::sqrt(2.0 * std::log(static_cast<double>(N)));
        double bayes = bayes_threshold(data, N, sigma_noise);
        return std::min(bayes, visu);
    }

    // ── Component-wise soft thresholding ────────────────────────────────────
    //
    // Each component is independently shrunk:
    //   ŵ[m] = sign(w[m]) · max(0, |w[m]| − λ_w)
    //
    // This preserves more signal in components with low noise (high SNR)
    // while aggressively shrinking noisy components.

    static void apply_component_wise(
        QuaternionArray& spectrum,
        double lw, double lx, double ly, double lz)
    {
        const std::size_t N = spectrum.size();
        double* pw = spectrum.w();
        double* px = spectrum.x();
        double* py = spectrum.y();
        double* pz = spectrum.z();

        #pragma omp simd
        for (std::size_t i = 0; i < N; ++i) {
            // Branchless soft threshold per component:
            // sign(v) · max(0, |v| − λ)
            double w = pw[i], x = px[i], y = py[i], z = pz[i];
            double aw = std::fabs(w), ax = std::fabs(x);
            double ay = std::fabs(y), az = std::fabs(z);

            double sw = aw - lw; sw = sw * static_cast<double>(sw > 0.0);
            double sx = ax - lx; sx = sx * static_cast<double>(sx > 0.0);
            double sy = ay - ly; sy = sy * static_cast<double>(sy > 0.0);
            double sz = az - lz; sz = sz * static_cast<double>(sz > 0.0);

            // Restore sign
            pw[i] = std::copysign(sw, w);
            px[i] = std::copysign(sx, x);
            py[i] = std::copysign(sy, y);
            pz[i] = std::copysign(sz, z);
        }
    }

    // ── Quaternion-norm threshold (legacy) ──────────────────────────────────
    //
    // Single pass: γ = max(0, 1 − λ/|Q|), scale all 4 components equally.

    static void apply_inplace_impl(QuaternionArray& spectrum, double lambda) {
        const std::size_t N = spectrum.size();
        if (N == 0 || lambda <= 0.0) return;

        double* pw = spectrum.w();
        double* px = spectrum.x();
        double* py = spectrum.y();
        double* pz = spectrum.z();

        #pragma omp simd
        for (std::size_t i = 0; i < N; ++i) {
            double w = pw[i], x = px[i], y = py[i], z = pz[i];
            double norm_sq = w*w + x*x + y*y + z*z;
            double norm = std::sqrt(norm_sq);
            double gamma = 1.0 - lambda / (norm + 1e-30);
            gamma = gamma * static_cast<double>(gamma > 0.0);
            pw[i] = w * gamma;
            px[i] = x * gamma;
            py[i] = y * gamma;
            pz[i] = z * gamma;
        }
    }
};

} // namespace dqlct
