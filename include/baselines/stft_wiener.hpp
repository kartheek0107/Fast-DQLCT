#pragma once
// =============================================================================
// baselines/stft_wiener.hpp — STFT + Wiener Filter baseline
//
// Spectral subtraction / Wiener gain filtering.
// Branchless Wiener gain via SIMD max.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "../fft_engine.hpp"
#include "../simd_math.hpp"

namespace dqlct {
namespace baselines {

class STFTWienerDenoise {
public:
    /// @param frame_len  STFT frame length
    /// @param hop_len    Hop length for STFT
    STFTWienerDenoise(std::size_t frame_len = 512, std::size_t hop_len = 256)
        : frame_len_(frame_len), hop_len_(hop_len)
    {
        nfft_ = 1;
        while (nfft_ < frame_len_) nfft_ <<= 1;
        plan_ = FFTPlan(nfft_);
    }

    [[nodiscard]] std::vector<double> denoise(
        const double* noisy, std::size_t n,
        const double* noise_estimate = nullptr, std::size_t noise_len = 0) const
    {
        // Estimate noise spectrum if not provided
        std::vector<double> noise_power(nfft_ / 2 + 1, 0.0);
        if (noise_estimate != nullptr && noise_len > 0) {
            // Use provided noise estimate
            compute_average_power(noise_estimate, noise_len, noise_power);
        } else {
            // Use first few frames as noise estimate (assumes leading silence)
            std::size_t est_len = std::min(n, 4 * frame_len_);
            compute_average_power(noisy, est_len, noise_power);
        }

        // Hanning window
        std::vector<double> window(frame_len_);
        for (std::size_t i = 0; i < frame_len_; ++i)
            window[i] = 0.5 * (1.0 - std::cos(TWO_PI * static_cast<double>(i)
                                                / static_cast<double>(frame_len_)));

        // Output buffer
        std::vector<double> output(n, 0.0);
        std::vector<double> window_sum(n, 0.0);

        // Frame buffer
        std::vector<double> frame(2 * nfft_, 0.0);

        for (std::size_t start = 0; start + frame_len_ <= n; start += hop_len_) {
            // Window and zero-pad
            std::memset(frame.data(), 0, 2 * nfft_ * sizeof(double));
            for (std::size_t i = 0; i < frame_len_; ++i)
                frame[2 * i] = noisy[start + i] * window[i];

            // Forward FFT
            plan_.forward(frame.data());

            // Wiener gain: G(k) = max(0, 1 − P_noise(k) / P_noisy(k))
            // Branchless: max(0, x) → x * (x > 0)
            for (std::size_t k = 0; k <= nfft_ / 2; ++k) {
                double p_noisy = frame[2*k]*frame[2*k] + frame[2*k+1]*frame[2*k+1];
                double gain = 1.0 - noise_power[k] / (p_noisy + 1e-30);
                gain = gain * static_cast<double>(gain > 0.0);  // branchless max(0,x)

                // Apply gain (square root for magnitude domain)
                double sqrt_gain = std::sqrt(gain);
                frame[2*k]   *= sqrt_gain;
                frame[2*k+1] *= sqrt_gain;

                // Mirror for negative frequencies
                if (k > 0 && k < nfft_ / 2) {
                    std::size_t mk = nfft_ - k;
                    frame[2*mk]   *= sqrt_gain;
                    frame[2*mk+1] *= sqrt_gain;
                }
            }

            // Inverse FFT
            plan_.inverse(frame.data());

            // Overlap-add with window
            for (std::size_t i = 0; i < frame_len_; ++i) {
                if (start + i < n) {
                    output[start + i] += frame[2 * i] * window[i];
                    window_sum[start + i] += window[i] * window[i];
                }
            }
        }

        // Normalize by window sum
        for (std::size_t i = 0; i < n; ++i) {
            if (window_sum[i] > 1e-10)
                output[i] /= window_sum[i];
        }

        return output;
    }

    [[nodiscard]] std::vector<double> denoise(
        const std::vector<double>& noisy,
        const std::vector<double>& noise_estimate = {}) const
    {
        return denoise(noisy.data(), noisy.size(),
                       noise_estimate.empty() ? nullptr : noise_estimate.data(),
                       noise_estimate.size());
    }

private:
    std::size_t frame_len_, hop_len_, nfft_;
    FFTPlan plan_;

    void compute_average_power(const double* signal, std::size_t n,
                                std::vector<double>& avg_power) const
    {
        std::vector<double> frame(2 * nfft_, 0.0);
        std::size_t n_frames = 0;
        std::fill(avg_power.begin(), avg_power.end(), 0.0);

        for (std::size_t start = 0; start + frame_len_ <= n; start += hop_len_) {
            std::memset(frame.data(), 0, 2 * nfft_ * sizeof(double));
            for (std::size_t i = 0; i < frame_len_; ++i)
                frame[2 * i] = signal[start + i];
            plan_.forward(frame.data());

            for (std::size_t k = 0; k <= nfft_ / 2; ++k)
                avg_power[k] += frame[2*k]*frame[2*k] + frame[2*k+1]*frame[2*k+1];
            ++n_frames;
        }

        if (n_frames > 0) {
            double inv = 1.0 / static_cast<double>(n_frames);
            for (auto& v : avg_power) v *= inv;
        }
    }
};

} // namespace baselines
} // namespace dqlct
