#pragma once
// =============================================================================
// baselines/independent_dqlct.hpp — Per-channel DQLCT (ablation baseline)
//
// Applies DQLCT independently to each station (no bivariate coupling).
// Uses the SAME full-signal approach and BayesShrink threshold as the
// bivariate DQLCT pipeline, ensuring a fair ablation comparison.
//
// The only difference: signal is placed in w-component only (no x coupling).
// This isolates the bivariate coupling advantage.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "../dqlct_transform.hpp"
#include "../quaternion.hpp"
#include "../simd_math.hpp"

namespace dqlct {
namespace baselines {

class IndependentDQLCTDenoise {
public:
    /// @param frame_len  Frame length for DQLCT (used for transform sizing)
    /// @param a,b,c,d    ABCD matrix parameters
    IndependentDQLCTDenoise(std::size_t frame_len = 512,
                            double a = 0.0, double b = 1.0,
                            double c = -1.0, double d = 0.0)
        : frame_len_(frame_len), a_(a), b_(b), c_(c), d_(d)
    {}

    IndependentDQLCTDenoise(std::size_t frame_len, const std::string& /*matrix_type*/)
        : frame_len_(frame_len), a_(0.0), b_(1.0), c_(-1.0), d_(0.0)
    {}

    /// Denoise a single channel using DQLCT + BayesShrink (no bivariate coupling).
    /// Uses full-signal transform (no OLA) matching the bivariate pipeline.
    [[nodiscard]] std::vector<double> denoise(
        const double* signal, std::size_t n, double /*threshold*/ = -1.0) const
    {
        // Pad to next power of 2 (same as bivariate pipeline)
        std::size_t nfft = 1;
        while (nfft < n) nfft <<= 1;

        // Create quaternion input: signal in w only (no bivariate x coupling)
        QuaternionArray qin(nfft);
        std::memset(qin.w(), 0, nfft * sizeof(double));
        std::memset(qin.x(), 0, nfft * sizeof(double));
        std::memset(qin.y(), 0, nfft * sizeof(double));
        std::memset(qin.z(), 0, nfft * sizeof(double));

        std::memcpy(qin.w(), signal, n * sizeof(double));

        // Forward DQLCT (same transform as bivariate)
        QLCT1D qlct(nfft, a_, b_, c_, d_);
        auto spectrum = qlct.direct_transform(qin);

        // BayesShrink threshold using quaternion norms (same as bivariate)
        double sigma_noise = estimate_noise_sigma(spectrum, nfft);
        double lambda = compute_bayes_threshold(spectrum, nfft, sigma_noise);

        // Apply quaternion-norm soft thresholding (same as bivariate)
        apply_soft_threshold(spectrum, nfft, lambda);

        // Inverse DQLCT
        auto recon = qlct.inverse_transform(spectrum);

        // Extract w-component (trim zero-padding)
        std::vector<double> output(n);
        std::memcpy(output.data(), recon.w(), n * sizeof(double));

        return output;
    }

    [[nodiscard]] std::vector<double> denoise(
        const std::vector<double>& signal, double threshold = -1.0) const
    {
        return denoise(signal.data(), signal.size(), threshold);
    }

private:
    std::size_t frame_len_;
    double a_, b_, c_, d_;

    // ── Noise estimation from upper-half quaternion norms ────────────────────

    static double estimate_noise_sigma(const QuaternionArray& spectrum, std::size_t N) {
        std::size_t start = N / 2;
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
            norms.begin() + static_cast<std::ptrdiff_t>(mid),
            norms.end());

        return norms[mid] / 0.6745;
    }

    // ── BayesShrink: λ = σ²_noise / σ_signal ───────────────────────────────

    static double compute_bayes_threshold(const QuaternionArray& spectrum,
                                          std::size_t N, double sigma_noise)
    {
        double sigma_n2 = sigma_noise * sigma_noise;

        double sum_norm2 = 0.0;
        const double* pw = spectrum.w();
        const double* px = spectrum.x();
        const double* py = spectrum.y();
        const double* pz = spectrum.z();
        for (std::size_t i = 0; i < N; ++i) {
            double w = pw[i], x = px[i], y = py[i], z = pz[i];
            sum_norm2 += w*w + x*x + y*y + z*z;
        }
        double var_total = sum_norm2 / static_cast<double>(N);
        double var_signal = std::max(0.0, var_total - sigma_n2);

        if (var_signal < 1e-30) {
            return sigma_noise * std::sqrt(2.0 * std::log(static_cast<double>(N)));
        }
        return sigma_n2 / std::sqrt(var_signal);
    }

    // ── Quaternion-norm soft thresholding ────────────────────────────────────

    static void apply_soft_threshold(QuaternionArray& spectrum,
                                     std::size_t N, double lambda)
    {
        double* pw = spectrum.w();
        double* px = spectrum.x();
        double* py = spectrum.y();
        double* pz = spectrum.z();

        for (std::size_t i = 0; i < N; ++i) {
            double norm = std::sqrt(pw[i]*pw[i] + px[i]*px[i] +
                                    py[i]*py[i] + pz[i]*pz[i]);
            if (norm > 1e-30) {
                double shrink = std::max(0.0, 1.0 - lambda / norm);
                pw[i] *= shrink;
                px[i] *= shrink;
                py[i] *= shrink;
                pz[i] *= shrink;
            } else {
                pw[i] = px[i] = py[i] = pz[i] = 0.0;
            }
        }
    }
};

} // namespace baselines
} // namespace dqlct
