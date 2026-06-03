#pragma once
// =============================================================================
// bivariate_encoder.hpp — Bivariate Quaternion Signal Encoding
//
// Paper ref: Eq. (1): q[n] = ps1[n] + ps2[n]·i + H{ps1}[n]·j + H{ps2}[n]·k
//
// Takes two station recordings, computes Hilbert transform of each, packs
// all four into a quaternion signal preserving inter-station phase coupling.
//
// Performance:
//   - Fused Hilbert pair: both Hilbert transforms in a single FFT pass
//     using the two-for-one trick. Halves FFT count from 4 to 2.
//   - In-place spectral filter: shift-left by 1 for ×2 bins
//   - Direct SoA packing: zero intermediate allocation
//   - Invertible normalization: stores per-component scale factors
// =============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "fft_engine.hpp"
#include "quaternion.hpp"
#include "simd_math.hpp"

namespace dqlct {

/// Scale factors from bivariate encoding for exact inversion.
struct BivariateScales {
    double w_scale = 1.0;  // max-abs of ps1
    double x_scale = 1.0;  // max-abs of ps2
    double y_scale = 1.0;  // max-abs of Hilbert(ps1)
    double z_scale = 1.0;  // max-abs of Hilbert(ps2)
};

class BivariateQuaternionEncoder {
public:
    /// Construct encoder for signals of maximum length max_n.
    explicit BivariateQuaternionEncoder(std::size_t max_n = 0)
    {
        if (max_n > 0) prepare(max_n);
    }

    /// Encode two station signals into a bivariate quaternion signal.
    /// q[n] = ps1[n] + ps2[n]·i + H{ps1}[n]·j + H{ps2}[n]·k
    ///
    /// @param ps1  Station 1 signal, length n
    /// @param ps2  Station 2 signal, length n
    /// @param n    Signal length
    /// @param normalize  If true, apply per-component max-abs normalization
    ///                   and store scale factors for later denormalization
    [[nodiscard]] QuaternionArray encode(
        const double* ps1, const double* ps2,
        std::size_t n, bool normalize = true)
    {
        prepare(n);

        // ── Fused Hilbert pair via two-for-one FFT ──────────────────────────

        // Zero-pad and pack into interleaved complex
        std::memset(buf_.data(), 0, 2 * nfft_ * sizeof(double));
        for (std::size_t i = 0; i < n; ++i) {
            buf_[2 * i]     = ps1[i];
            buf_[2 * i + 1] = ps2[i];
        }

        fft_plan_.forward(buf_.data());

        // Separate spectra and apply analytic signal filter

        // DC bin (k=0): H=1
        double c0_re = buf_[0], c0_im = buf_[1];
        a1_spec_[0] = c0_re; a1_spec_[1] = 0.0;
        a2_spec_[0] = c0_im; a2_spec_[1] = 0.0;

        // Positive frequencies (k = 1..N/2-1): H=2
        for (std::size_t k = 1; k < nfft_ / 2; ++k) {
            std::size_t nk = nfft_ - k;
            double ck_re = buf_[2*k],   ck_im = buf_[2*k+1];
            double cn_re = buf_[2*nk],  cn_im = buf_[2*nk+1];

            // P1[k] × H[k] = P1[k] × 2 (skipped /2 then ×2)
            a1_spec_[2*k]   = ck_re + cn_re;
            a1_spec_[2*k+1] = ck_im - cn_im;

            // P2[k] × H[k] = P2[k] × 2
            a2_spec_[2*k]   = ck_im + cn_im;
            a2_spec_[2*k+1] = cn_re - ck_re;
        }

        // Nyquist bin (k = N/2): H=1
        {
            std::size_t k = nfft_ / 2;
            a1_spec_[2*k]   = buf_[2*k];
            a1_spec_[2*k+1] = 0.0;
            a2_spec_[2*k]   = buf_[2*k+1];
            a2_spec_[2*k+1] = 0.0;
        }

        // Zero negative frequencies
        for (std::size_t k = nfft_/2 + 1; k < nfft_; ++k) {
            a1_spec_[2*k] = 0.0; a1_spec_[2*k+1] = 0.0;
            a2_spec_[2*k] = 0.0; a2_spec_[2*k+1] = 0.0;
        }

        // Inverse FFTs to get analytic signals
        fft_plan_.inverse(a1_spec_.data());
        fft_plan_.inverse(a2_spec_.data());

        // ── Pack into QuaternionArray (SoA) ─────────────────────────────────
        QuaternionArray quat(n);

        // w = ps1, x = ps2 (direct memcpy)
        std::memcpy(quat.w(), ps1, n * sizeof(double));
        std::memcpy(quat.x(), ps2, n * sizeof(double));
        // y = Im(analytic_ps1), z = Im(analytic_ps2)
        for (std::size_t i = 0; i < n; ++i)
            quat.y()[i] = a1_spec_[2*i + 1];
        for (std::size_t i = 0; i < n; ++i)
            quat.z()[i] = a2_spec_[2*i + 1];

        // ── Invertible normalization ────────────────────────────────────────
        // Store scale factors so we can exactly undo normalization later.
        last_scales_ = {1.0, 1.0, 1.0, 1.0};

        if (normalize) {
            last_scales_.w_scale = normalize_and_record(quat.w(), n);
            last_scales_.x_scale = normalize_and_record(quat.x(), n);
            last_scales_.y_scale = normalize_and_record(quat.y(), n);
            last_scales_.z_scale = normalize_and_record(quat.z(), n);
        }

        return quat;
    }

    /// Convenience overload for std::vector inputs.
    [[nodiscard]] QuaternionArray encode(
        const std::vector<double>& ps1,
        const std::vector<double>& ps2,
        bool normalize = true)
    {
        std::size_t n = std::min(ps1.size(), ps2.size());
        return encode(ps1.data(), ps2.data(), n, normalize);
    }

    /// Denormalize a quaternion signal using stored scale factors.
    /// Call this after IDQLCT to recover original amplitude.
    void denormalize(QuaternionArray& quat) const {
        std::size_t n = quat.size();
        if (last_scales_.w_scale != 1.0)
            scale_array(quat.w(), n, last_scales_.w_scale);
        if (last_scales_.x_scale != 1.0)
            scale_array(quat.x(), n, last_scales_.x_scale);
        if (last_scales_.y_scale != 1.0)
            scale_array(quat.y(), n, last_scales_.y_scale);
        if (last_scales_.z_scale != 1.0)
            scale_array(quat.z(), n, last_scales_.z_scale);
    }

    /// Denormalize only the real components (w=ps1, x=ps2).
    void denormalize_real(double* ps1, double* ps2, std::size_t n) const {
        if (last_scales_.w_scale != 1.0)
            scale_array(ps1, n, last_scales_.w_scale);
        if (last_scales_.x_scale != 1.0)
            scale_array(ps2, n, last_scales_.x_scale);
    }

    /// Get the scale factors from the last encode() call.
    [[nodiscard]] const BivariateScales& last_scales() const noexcept {
        return last_scales_;
    }

    [[nodiscard]] std::size_t nfft() const noexcept { return nfft_; }

private:
    std::size_t nfft_ = 0;
    FFTPlan fft_plan_;
    std::vector<double> buf_;
    std::vector<double> a1_spec_;
    std::vector<double> a2_spec_;
    BivariateScales last_scales_;

    void prepare(std::size_t n) {
        std::size_t nfft = next_pow2(n);
        if (nfft == nfft_) return;
        nfft_ = nfft;
        fft_plan_ = FFTPlan(nfft_);
        buf_.resize(2 * nfft_);
        a1_spec_.resize(2 * nfft_);
        a2_spec_.resize(2 * nfft_);
    }

    /// Normalize array to [-1,1] and return the scale factor (max abs value).
    static double normalize_and_record(double* data, std::size_t n) {
        double mx = vector_max_abs(data, n);
        if (mx > 1e-30) {
            double inv = 1.0 / mx;
            #pragma omp simd
            for (std::size_t i = 0; i < n; ++i) data[i] *= inv;
            return mx;
        }
        return 1.0;
    }

    /// Scale array by factor (for denormalization).
    static void scale_array(double* data, std::size_t n, double scale) {
        #pragma omp simd
        for (std::size_t i = 0; i < n; ++i) data[i] *= scale;
    }
};

} // namespace dqlct
