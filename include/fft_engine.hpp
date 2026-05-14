#pragma once
// =============================================================================
// fft_engine.hpp — High-performance radix-2 FFT with precomputed twiddles
//
// Features:
//   - Precomputed twiddle factors and bit-reversal table (zero runtime trig)
//   - In-place interleaved complex: [re0, im0, re1, im1, ...]
//   - "Two-for-one" real FFT trick: pack 2 real signals into 1 complex FFT
//   - All buffers 32-byte aligned
// =============================================================================

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

#include "simd_math.hpp"

namespace dqlct {

class FFTPlan {
public:
    FFTPlan() = default;

    /// Create a plan for length-N complex FFT.  N must be a power of 2.
    explicit FFTPlan(std::size_t N) : N_(N) {
        assert(N > 0 && (N & (N - 1)) == 0 && "N must be power of 2");

        // Precompute bit-reversal permutation
        bit_rev_.resize(N);
        for (std::size_t i = 0; i < N; ++i) {
            std::size_t rev = 0;
            std::size_t x = i;
            for (std::size_t bits = N >> 1; bits > 0; bits >>= 1) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            bit_rev_[i] = rev;
        }

        // Precompute twiddle factors for all stages
        // For length-len butterfly: w = exp(-i·2π·j/len), j = 0..len/2-1
        // Total twiddles needed: N/2 + N/4 + ... + 1 = N-1
        twiddle_re_.resize(N);
        twiddle_im_.resize(N);

        std::size_t idx = 0;
        for (std::size_t len = 2; len <= N; len <<= 1) {
            double ang = -TWO_PI / static_cast<double>(len);
            for (std::size_t j = 0; j < len / 2; ++j) {
                double theta = ang * static_cast<double>(j);
                double s, c;
                fast_sincos(theta, s, c);
                twiddle_re_[idx] = c;
                twiddle_im_[idx] = s;
                ++idx;
            }
        }
    }

    [[nodiscard]] std::size_t size() const noexcept { return N_; }

    /// In-place forward FFT. data = [re0, im0, re1, im1, ...], length 2*N.
    void forward(double* data) const noexcept {
        apply_bit_reversal(data);
        butterfly(data, false);
    }

    /// In-place inverse FFT (includes 1/N scaling).
    void inverse(double* data) const noexcept {
        apply_bit_reversal(data);
        butterfly(data, true);

        double inv_n = 1.0 / static_cast<double>(N_);
        for (std::size_t i = 0; i < 2 * N_; ++i) {
            data[i] *= inv_n;
        }
    }

    // ── Two-for-one real FFT trick ──────────────────────────────────────────

    /// Pack two real signals a[], b[] into complex c[] = a + i·b, then FFT.
    /// Output: A[k] and B[k] in separate arrays (interleaved complex each).
    /// All arrays must be length 2*N (interleaved complex).
    void forward_two_real(const double* a, const double* b,
                          double* work,
                          double* A_out, double* B_out) const noexcept
    {
        // Pack: work[2k] = a[k], work[2k+1] = b[k]
        for (std::size_t k = 0; k < N_; ++k) {
            work[2 * k]     = a[k];
            work[2 * k + 1] = b[k];
        }

        forward(work);

        // Unpack using Hermitian symmetry:
        // A[k] = (C[k] + conj(C[N-k])) / 2
        // B[k] = -i·(C[k] - conj(C[N-k])) / 2
        A_out[0] = work[0]; A_out[1] = 0.0;
        B_out[0] = work[1]; B_out[1] = 0.0;

        for (std::size_t k = 1; k < N_; ++k) {
            std::size_t nk = N_ - k;
            double ck_re = work[2 * k],     ck_im = work[2 * k + 1];
            double cn_re = work[2 * nk],    cn_im = work[2 * nk + 1];

            // A[k] = (C[k] + conj(C[N-k])) / 2
            A_out[2 * k]     = 0.5 * (ck_re + cn_re);
            A_out[2 * k + 1] = 0.5 * (ck_im - cn_im);

            // B[k] = (C[k] - conj(C[N-k])) / (2i)
            //       = (ck_im + cn_im)/2 + i·(cn_re - ck_re)/2
            B_out[2 * k]     = 0.5 * (ck_im + cn_im);
            B_out[2 * k + 1] = 0.5 * (cn_re - ck_re);
        }
    }

    /// Inverse of two-for-one: given A[k], B[k] in frequency domain,
    /// pack into C[k] = A[k] + i·B[k], IFFT, extract real parts.
    void inverse_two_real(const double* A_freq, const double* B_freq,
                          double* work,
                          double* a_out, double* b_out) const noexcept
    {
        // Pack: C[k] = A[k] + i·B[k]
        //   C[k].re = A[k].re - B[k].im
        //   C[k].im = A[k].im + B[k].re
        for (std::size_t k = 0; k < N_; ++k) {
            work[2 * k]     = A_freq[2 * k] - B_freq[2 * k + 1];
            work[2 * k + 1] = A_freq[2 * k + 1] + B_freq[2 * k];
        }

        inverse(work);

        // Extract: a = Re(c), b = Im(c)
        for (std::size_t k = 0; k < N_; ++k) {
            a_out[k] = work[2 * k];
            b_out[k] = work[2 * k + 1];
        }
    }

private:
    std::size_t N_ = 0;
    std::vector<std::size_t> bit_rev_;
    std::vector<double> twiddle_re_;
    std::vector<double> twiddle_im_;

    void apply_bit_reversal(double* data) const noexcept {
        for (std::size_t i = 0; i < N_; ++i) {
            std::size_t j = bit_rev_[i];
            if (i < j) {
                std::swap(data[2 * i],     data[2 * j]);
                std::swap(data[2 * i + 1], data[2 * j + 1]);
            }
        }
    }

    void butterfly(double* data, bool inverse) const noexcept {
        double sign = inverse ? -1.0 : 1.0;
        std::size_t tw_idx = 0;

        for (std::size_t len = 2; len <= N_; len <<= 1) {
            std::size_t half = len / 2;

            for (std::size_t i = 0; i < N_; i += len) {
                for (std::size_t j = 0; j < half; ++j) {
                    // Twiddle: precomputed forward; negate im for inverse
                    double w_re = twiddle_re_[tw_idx + j];
                    double w_im = sign * twiddle_im_[tw_idx + j];

                    std::size_t u = i + j;
                    std::size_t v = u + half;

                    double t_re = w_re * data[2*v]   - w_im * data[2*v+1];
                    double t_im = w_re * data[2*v+1] + w_im * data[2*v];

                    data[2*v]   = data[2*u]   - t_re;
                    data[2*v+1] = data[2*u+1] - t_im;
                    data[2*u]   += t_re;
                    data[2*u+1] += t_im;
                }
            }
            tw_idx += half;
        }
    }
};

/// Next power of 2 >= n.
[[nodiscard]] inline std::size_t next_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// ── Complex arithmetic helpers (interleaved format) ─────────────────────────

/// Complex multiply: (a_re + i·a_im) * (b_re + i·b_im)
inline void cmul(double a_re, double a_im, double b_re, double b_im,
                 double& out_re, double& out_im) noexcept
{
    out_re = a_re * b_re - a_im * b_im;
    out_im = a_re * b_im + a_im * b_re;
}

/// Complex multiply-accumulate: out += a * b
inline void cmad(double a_re, double a_im, double b_re, double b_im,
                 double& out_re, double& out_im) noexcept
{
    out_re += a_re * b_re - a_im * b_im;
    out_im += a_re * b_im + a_im * b_re;
}

} // namespace dqlct
