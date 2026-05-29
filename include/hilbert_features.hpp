#pragma once
// =============================================================================
// hilbert_features.hpp — Hilbert-transform-based quaternion feature extraction
//
// Ports: holistic_features.py → HPC C++
// Method: q[n] = Re{analytic[n]} + Im{analytic[n]}·i + 0·j + 0·k
//
// Uses FFTW3 when available, otherwise falls back to a built-in Cooley-Tukey
// radix-2 FFT (zero external dependencies).
// =============================================================================

#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "quaternion.hpp"
#include "simd_math.hpp"

// ── Optional FFTW3 support ──────────────────────────────────────────────────
#ifdef DQLCT_USE_FFTW
#include <fftw3.h>
#endif

namespace dqlct {

// ── Built-in radix-2 Cooley-Tukey FFT (no dependencies) ────────────────────

namespace detail {

/// In-place Cooley-Tukey radix-2 FFT.  n must be a power of 2.
/// data layout: [re0, im0, re1, im1, ...] (interleaved complex).
inline void fft_radix2(double* data, std::size_t n, bool inverse) {
    // Bit-reversal permutation
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            std::swap(data[2*i],   data[2*j]);
            std::swap(data[2*i+1], data[2*j+1]);
        }
    }

    // Butterfly stages
    double sign = inverse ? 1.0 : -1.0;
    for (std::size_t len = 2; len <= n; len <<= 1) {
        double ang = sign * TWO_PI / static_cast<double>(len);
        double wn_re, wn_im;
        fast_sincos(ang, wn_im, wn_re);  // wn = cos(ang) + i·sin(ang)

        for (std::size_t i = 0; i < n; i += len) {
            double w_re = 1.0, w_im = 0.0;
            for (std::size_t j = 0; j < len / 2; ++j) {
                std::size_t u = i + j;
                std::size_t v = u + len / 2;

                double t_re = w_re * data[2*v]   - w_im * data[2*v+1];
                double t_im = w_re * data[2*v+1] + w_im * data[2*v];

                data[2*v]   = data[2*u]   - t_re;
                data[2*v+1] = data[2*u+1] - t_im;
                data[2*u]   += t_re;
                data[2*u+1] += t_im;

                double tmp = w_re * wn_re - w_im * wn_im;
                w_im = w_re * wn_im + w_im * wn_re;
                w_re = tmp;
            }
        }
    }

    // Scale for inverse
    if (inverse) {
        double inv_n = 1.0 / static_cast<double>(n);
        for (std::size_t i = 0; i < 2 * n; ++i) {
            data[i] *= inv_n;
        }
    }
}

/// Next power of 2 ≥ n.
inline std::size_t next_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

/// Compute the Hilbert transform: returns the imaginary part of the analytic signal.
/// Input: real signal of length n.  Output: Hilbert-transformed signal (same length).
/// Uses FFT → multiply by step function → IFFT.
inline void hilbert_transform(const double* signal, double* hilbert_out, std::size_t n) {
    std::size_t nfft = next_pow2(n);

    // Interleaved complex buffer
    std::vector<double> buf(2 * nfft, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        buf[2*i] = signal[i];     // real
        buf[2*i+1] = 0.0;        // imag
    }

    // Forward FFT
    fft_radix2(buf.data(), nfft, false);

    // Apply Hilbert spectral filter:
    //   H(0) = 1, H(N/2) = 1
    //   H(k) = 2 for 1 ≤ k < N/2
    //   H(k) = 0 for N/2 < k < N
    // DC stays the same (index 0)
    for (std::size_t k = 1; k < nfft / 2; ++k) {
        buf[2*k]   *= 2.0;
        buf[2*k+1] *= 2.0;
    }
    // Nyquist stays the same (index nfft/2)
    for (std::size_t k = nfft / 2 + 1; k < nfft; ++k) {
        buf[2*k]   = 0.0;
        buf[2*k+1] = 0.0;
    }

    // Inverse FFT
    fft_radix2(buf.data(), nfft, true);

    // Extract imaginary part (= Hilbert transform of original signal)
    for (std::size_t i = 0; i < n; ++i) {
        hilbert_out[i] = buf[2*i+1];
    }
}

} // namespace detail

// ── HilbertQuaternionFeatures ───────────────────────────────────────────────

class HilbertQuaternionFeatures {
public:
    HilbertQuaternionFeatures(int sr = 16000, int frame_length = 512, int hop_length = 256)
        : sr_(sr), frame_length_(frame_length), hop_length_(hop_length)
    {
        std::cout << "Initialized HilbertQuaternionFeatures (HPC C++):\n"
                  << "  Sample rate: " << sr_ << " Hz\n"
                  << "  Frame length: " << frame_length_ << " samples ("
                  << (frame_length_ * 1000.0 / sr_) << " ms)\n"
                  << "  Hop length: " << hop_length_ << " samples ("
                  << (hop_length_ * 1000.0 / sr_) << " ms)\n"
                  << "  Overlap: " << ((1.0 - static_cast<double>(hop_length_) / frame_length_) * 100.0)
                  << "%\n"
                  << "  Method: q[n] = Re{fa[n]} + Im{fa[n]}i + 0j + 0k\n";
    }

    /// Convert raw audio samples to quaternion signal using Hilbert transform.
    ///
    /// Steps:
    ///   1. Hilbert transform → analytic signal
    ///   2. w[n] = real part (normalised), x[n] = imag part (normalised)
    ///   3. y[n] = z[n] = 0
    [[nodiscard]] QuaternionArray audio_to_quaternion_signal(
        const double* audio, std::size_t n, bool verbose = true) const
    {
        if (verbose) {
            std::cout << "\nExtracting standard Hilbert-based quaternion features...\n";
        }

        // Step 1: Compute Hilbert transform
        if (verbose) std::cout << "  - Computing Hilbert transform of audio...\n";

        std::vector<double> hilbert_imag(n);
        detail::hilbert_transform(audio, hilbert_imag.data(), n);

        // Step 2: Normalise components
        if (verbose) std::cout << "  - Normalizing components...\n";

        // Max-abs normalisation for w (real) and x (imaginary)
        double max_w = vector_max_abs(audio, n);
        double max_x = vector_max_abs(hilbert_imag.data(), n);

        // Build QuaternionArray (SoA)
        QuaternionArray quat(n);

        if (max_w > 0.0) {
            double inv_w = 1.0 / max_w;
            #pragma omp simd
            for (std::size_t i = 0; i < n; ++i) {
                quat.w()[i] = audio[i] * inv_w;
            }
        } else {
            std::memset(quat.w(), 0, n * sizeof(double));
        }

        if (max_x > 0.0) {
            double inv_x = 1.0 / max_x;
            #pragma omp simd
            for (std::size_t i = 0; i < n; ++i) {
                quat.x()[i] = hilbert_imag[i] * inv_x;
            }
        }
        // y and z are already zero from construction

        if (verbose) {
            std::cout << "  ✓ Created " << n << " quaternion samples\n"
                      << "    Duration: " << (static_cast<double>(n) / sr_) << " seconds\n"
                      << "    Format: q = w + xi + 0j + 0k (standard Hilbert)\n";
        }

        return quat;
    }

    /// Convenience overload for std::vector input.
    [[nodiscard]] QuaternionArray audio_to_quaternion_signal(
        const std::vector<double>& audio, bool verbose = true) const
    {
        return audio_to_quaternion_signal(audio.data(), audio.size(), verbose);
    }

    [[nodiscard]] int sr() const noexcept { return sr_; }
    [[nodiscard]] int frame_length() const noexcept { return frame_length_; }
    [[nodiscard]] int hop_length() const noexcept { return hop_length_; }

private:
    int sr_;
    int frame_length_;
    int hop_length_;
};

} // namespace dqlct
