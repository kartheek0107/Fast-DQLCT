#pragma once
// =============================================================================
// tdoa_estimator.hpp — Cross-Correlation TDOA Recovery
//
// Paper ref: Stage 5 — Cross-correlation peak clarity for inter-station TDOA
//
// Algorithm:
//   1. FFT-based cross-correlation: R[τ] = IFFT(conj(FFT(ps1)) · FFT(ps2))
//   2. Eightfold spectral interpolation followed by parabolic peak refinement
//   3. Legacy peak ratio: largest / second-largest lag magnitude
//
// Performance:
//   - Conjugate multiply: 4 muls + 2 adds per bin
//   - Parabolic interpolation: 5 arithmetic ops for sub-sample accuracy
//   - Single-pass dual-max tracking for prominence
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>
#include <stdexcept>

#include "fft_engine.hpp"
#include "simd_math.hpp"

namespace dqlct {

struct TDOAResult {
    double delay_samples;     // Fractional sample delay (parabolic-interpolated)
    double delay_seconds;     // Delay in seconds (delay_samples / sample_rate)
    double peak_prominence;   // Legacy diagnostic; adjacent samples are not excluded
    double peak_value;        // Cross-correlation peak magnitude
    std::size_t peak_index;   // Peak index on the eightfold lag grid
};

class TDOAEstimator {
public:
    TDOAEstimator(bool use_phat = false) : use_phat_(use_phat) {}

    /// Pre-allocate for signals of given maximum length.
    explicit TDOAEstimator(std::size_t max_n, bool use_phat = false)
        : use_phat_(use_phat) { prepare(max_n); }

    /// Estimate TDOA between two signals.
    [[nodiscard]] TDOAResult estimate(
        const double* ps1, const double* ps2,
        std::size_t n, double sr)
    {
        if (n<2 || !std::isfinite(sr) || sr<=0)
            throw std::invalid_argument("TDOA requires two samples and a positive sample rate");
        prepare(n);

        // ── Step 1: Compute FFT of both signals (zero-padded) ──────────────

        // ps1 → fft_a_
        std::memset(fft_a_.data(), 0, 2 * nfft_ * sizeof(double));
        for (std::size_t i = 0; i < n; ++i) fft_a_[2 * i] = ps1[i];
        fft_plan_.forward(fft_a_.data());

        // ps2 → fft_b_
        std::memset(fft_b_.data(), 0, 2 * nfft_ * sizeof(double));
        for (std::size_t i = 0; i < n; ++i) fft_b_[2 * i] = ps2[i];
        fft_plan_.forward(fft_b_.data());

        // ── Step 2: Cross-spectrum: conj(FFT(ps1)) · FFT(ps2) ────────────
        //   This convention gives positive delay when ps2 is delayed.
        //   conj(a) · b = (a_re − j·a_im) · (b_re + j·b_im)
        //              = (a_re·b_re + a_im·b_im) + j·(a_re·b_im − a_im·b_re)

        for (std::size_t k = 0; k < nfft_; ++k) {
            double a_re = fft_a_[2*k], a_im = fft_a_[2*k+1];
            double b_re = fft_b_[2*k], b_im = fft_b_[2*k+1];
            xcorr_spec_[2*k]   = a_re * b_re + a_im * b_im;
            xcorr_spec_[2*k+1] = a_re * b_im - a_im * b_re;
        }

        // ── Step 2b: GCC-PHAT weighting ──────────────────────────────────
        //   Normalize cross-spectrum by magnitude → phase-only correlation.
        //   This optional phase-only weighting is evaluated as a separate baseline.
        //   R_PHAT[k] = R[k] / |R[k]|
        if (use_phat_) {
            for (std::size_t k = 0; k < nfft_; ++k) {
                double re = xcorr_spec_[2*k], im = xcorr_spec_[2*k+1];
                double mag = std::sqrt(re*re + im*im);
                double inv = 1.0 / (mag + 1e-30);
                xcorr_spec_[2*k]   *= inv;
                xcorr_spec_[2*k+1] *= inv;
            }
        }

        // Zero-pad the cross-spectrum for an eight-times oversampled lag grid.
        const std::size_t length=nfft_*interpolation_;
        std::fill(interpolated_spectrum_.begin(),interpolated_spectrum_.end(),0.0);
        for (std::size_t k=0;k<nfft_;++k) {
            std::size_t target=k<=nfft_/2 ? k : length-(nfft_-k);
            double scale=k==nfft_/2 ? .5 : 1.0;
            interpolated_spectrum_[2*target]=scale*xcorr_spec_[2*k];
            interpolated_spectrum_[2*target+1]=scale*xcorr_spec_[2*k+1];
            if (k==nfft_/2) {
                interpolated_spectrum_[2*(length-k)]=scale*xcorr_spec_[2*k];
                interpolated_spectrum_[2*(length-k)+1]=-scale*xcorr_spec_[2*k+1];
            }
        }
        interpolated_plan_.inverse(interpolated_spectrum_.data());
        double max1=0,max2=0;
        std::size_t idx1=0;
        for (std::size_t i=0;i<length;++i) {
            auto lag=i<=length/2 ? static_cast<std::ptrdiff_t>(i)
                                : static_cast<std::ptrdiff_t>(i)-static_cast<std::ptrdiff_t>(length);
            if (std::abs(lag)>static_cast<std::ptrdiff_t>((n-1)*interpolation_)) continue;
            double v=std::abs(interpolated_spectrum_[2*i]);
            if (v>max1) {max2=max1;max1=v;idx1=i;} else if (v>max2) max2=v;
        }
        double ym1=std::abs(interpolated_spectrum_[2*((idx1+length-1)%length)]);
        double yp1=std::abs(interpolated_spectrum_[2*((idx1+1)%length)]);
        double denom=2*(ym1-2*max1+yp1);
        double fraction=std::abs(denom)>1e-30 ? std::clamp((ym1-yp1)/denom,-.5,.5) : 0;
        double signed_index=idx1<=length/2 ? double(idx1) : double(idx1)-double(length);
        double delay_samples=(signed_index+fraction)/double(interpolation_);

        TDOAResult result;
        result.delay_samples   = delay_samples;
        result.delay_seconds   = delay_samples / sr;
        result.peak_value      = max1;
        result.peak_prominence = (max2 > 1e-30) ? max1 / max2 : 1e6;
        result.peak_index      = idx1; // index on the oversampled grid

        return result;
    }

    /// Convenience overload for std::vector inputs.
    [[nodiscard]] TDOAResult estimate(
        const std::vector<double>& ps1,
        const std::vector<double>& ps2,
        double sr)
    {
        std::size_t n = std::min(ps1.size(), ps2.size());
        return estimate(ps1.data(), ps2.data(), n, sr);
    }

private:
    std::size_t nfft_ = 0;
    bool use_phat_ = false;
    static constexpr std::size_t interpolation_=8;
    FFTPlan interpolated_plan_;
    std::vector<double> interpolated_spectrum_;
    FFTPlan fft_plan_;
    std::vector<double> fft_a_;       // 2*nfft interleaved complex (FFT of ps1)
    std::vector<double> fft_b_;       // 2*nfft interleaved complex (FFT of ps2)
    std::vector<double> xcorr_spec_;  // 2*nfft interleaved complex

    void prepare(std::size_t n) {
        std::size_t nfft = next_pow2(2 * n);
        if (nfft == nfft_) return;
        nfft_ = nfft;
        fft_plan_ = FFTPlan(nfft_);
        fft_a_.resize(2 * nfft_);
        fft_b_.resize(2 * nfft_);
        xcorr_spec_.resize(2 * nfft_);
        interpolated_plan_=FFTPlan(nfft_*interpolation_);
        interpolated_spectrum_.resize(2*nfft_*interpolation_);
    }
};

} // namespace dqlct
