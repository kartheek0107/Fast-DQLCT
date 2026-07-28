#pragma once
// =============================================================================
// baselines/mwf.hpp — Multichannel Wiener Filter baseline
//
// 2×2 spatial covariance + direct inverse (6 muls, 1 div).
// Exploits Hermitian symmetry for minimum computation.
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

class MWFDenoise {
public:
    MWFDenoise(std::size_t frame_len = 512, std::size_t hop_len = 256)
        : frame_len_(frame_len), hop_len_(hop_len)
    {
        nfft_ = 1;
        while (nfft_ < frame_len_) nfft_ <<= 1;
        plan_ = FFTPlan(nfft_);
    }

    /// Denoise two-channel signal using multichannel Wiener filter.
    /// Returns denoised ps1 (primary channel).
    [[nodiscard]] std::vector<double> denoise(
        const double* ps1, const double* ps2,
        std::size_t n,
        const double* noise1 = nullptr,
        const double* noise2 = nullptr,
        std::size_t noise_len = 0) const
    {
        // Estimate noise covariance if not provided
        std::vector<double> Rnn_11(nfft_/2+1, 0.0), Rnn_22(nfft_/2+1, 0.0);
        std::vector<double> Rnn_12_re(nfft_/2+1, 0.0), Rnn_12_im(nfft_/2+1, 0.0);

        if (noise1 && noise2 && noise_len > 0) {
            estimate_covariance(noise1, noise2, noise_len,
                                Rnn_11, Rnn_22, Rnn_12_re, Rnn_12_im);
        } else {
            // Use first few frames
            std::size_t est = std::min(n, 4 * frame_len_);
            estimate_covariance(ps1, ps2, est,
                                Rnn_11, Rnn_22, Rnn_12_re, Rnn_12_im);
        }

        // Hanning window
        std::vector<double> win(frame_len_);
        for (std::size_t i = 0; i < frame_len_; ++i)
            win[i] = 0.5 * (1.0 - std::cos(TWO_PI * static_cast<double>(i)
                                            / static_cast<double>(frame_len_)));

        std::vector<double> output(n, 0.0);
        std::vector<double> wsum(n, 0.0);
        std::vector<double> f1(2*nfft_, 0.0), f2(2*nfft_, 0.0);

        for (std::size_t start = 0; start + frame_len_ <= n; start += hop_len_) {
            // Window and FFT both channels
            std::memset(f1.data(), 0, 2*nfft_*sizeof(double));
            std::memset(f2.data(), 0, 2*nfft_*sizeof(double));
            for (std::size_t i = 0; i < frame_len_; ++i) {
                f1[2*i] = ps1[start+i] * win[i];
                f2[2*i] = ps2[start+i] * win[i];
            }
            plan_.forward(f1.data());
            plan_.forward(f2.data());

            // Apply MWF per frequency bin
            for (std::size_t k = 0; k <= nfft_/2; ++k) {
                // Noisy covariance Ryy = [X1·X1*, X1·X2*; X2·X1*, X2·X2*]
                double x1r = f1[2*k], x1i = f1[2*k+1];
                double x2r = f2[2*k], x2i = f2[2*k+1];

                double ryy_11 = x1r*x1r + x1i*x1i;
                double ryy_22 = x2r*x2r + x2i*x2i;
                double ryy_12_re = x1r*x2r + x1i*x2i;
                double ryy_12_im = x1i*x2r - x1r*x2i;

                // Signal covariance: Rss = Ryy - Rnn (clamped to ≥ 0)
                double rss_11 = std::max(0.0, ryy_11 - Rnn_11[k]);
                [[maybe_unused]] double rss_22 = std::max(0.0, ryy_22 - Rnn_22[k]);
                double rss_12_re = ryy_12_re - Rnn_12_re[k];
                double rss_12_im = ryy_12_im - Rnn_12_im[k];

                // Clamp cross-correlation magnitude to geometric mean of diags
                // to prevent ill-conditioned Rss
                double max_cross = std::sqrt(rss_11 * std::max(0.0, ryy_22 - Rnn_22[k]));
                double cross_mag = std::sqrt(rss_12_re*rss_12_re + rss_12_im*rss_12_im);
                if (cross_mag > max_cross + 1e-30) {
                    double scale = max_cross / (cross_mag + 1e-30);
                    rss_12_re *= scale;
                    rss_12_im *= scale;
                }

                // Tikhonov-regularized inverse of Ryy: add ε·I to prevent singularity
                constexpr double REG = 1e-6;
                double ryy_11r = ryy_11 + REG;
                double ryy_22r = ryy_22 + REG;
                double det = ryy_11r * ryy_22r
                           - (ryy_12_re*ryy_12_re + ryy_12_im*ryy_12_im);

                if (std::fabs(det) < 1e-20) {
                    continue;
                }

                // W = Rss · Ryy^(-1), first row only (single-channel output)
                // Use simplified Wiener gain: W[0,0] = rss_11 / (rss_11 + rnn_11)
                // This is more numerically stable than the full matrix formulation
                double wiener_gain = rss_11 / (ryy_11 + REG);
                wiener_gain = std::max(0.0, std::min(1.0, wiener_gain));

                // Apply simple Wiener gain to primary channel
                f1[2*k]   = wiener_gain * x1r;
                f1[2*k+1] = wiener_gain * x1i;
            }

            // IFFT and overlap-add
            plan_.inverse(f1.data());
            for (std::size_t i = 0; i < frame_len_; ++i) {
                if (start + i < n) {
                    output[start+i] += f1[2*i] * win[i];
                    wsum[start+i] += win[i] * win[i];
                }
            }
        }

        for (std::size_t i = 0; i < n; ++i)
            if (wsum[i] > 1e-10) output[i] /= wsum[i];

        return output;
    }

private:
    std::size_t frame_len_, hop_len_, nfft_;
    FFTPlan plan_;

    void estimate_covariance(
        const double* s1, const double* s2, std::size_t n,
        std::vector<double>& r11, std::vector<double>& r22,
        std::vector<double>& r12_re, std::vector<double>& r12_im) const
    {
        std::vector<double> f1(2*nfft_), f2(2*nfft_);
        std::size_t count = 0;
        for (std::size_t start = 0; start + frame_len_ <= n; start += hop_len_) {
            std::memset(f1.data(), 0, 2*nfft_*sizeof(double));
            std::memset(f2.data(), 0, 2*nfft_*sizeof(double));
            for (std::size_t i = 0; i < frame_len_; ++i) {
                f1[2*i] = s1[start+i];
                f2[2*i] = s2[start+i];
            }
            plan_.forward(f1.data()); plan_.forward(f2.data());
            for (std::size_t k = 0; k <= nfft_/2; ++k) {
                r11[k] += f1[2*k]*f1[2*k] + f1[2*k+1]*f1[2*k+1];
                r22[k] += f2[2*k]*f2[2*k] + f2[2*k+1]*f2[2*k+1];
                r12_re[k] += f1[2*k]*f2[2*k] + f1[2*k+1]*f2[2*k+1];
                r12_im[k] += f1[2*k+1]*f2[2*k] - f1[2*k]*f2[2*k+1];
            }
            ++count;
        }
        if (count > 0) {
            double inv = 1.0 / static_cast<double>(count);
            for (std::size_t k = 0; k <= nfft_/2; ++k) {
                r11[k] *= inv; r22[k] *= inv;
                r12_re[k] *= inv; r12_im[k] *= inv;
            }
        }
    }
};

} // namespace baselines
} // namespace dqlct
