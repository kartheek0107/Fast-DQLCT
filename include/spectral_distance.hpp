#pragma once
// =============================================================================
// spectral_distance.hpp — IS-CosH spectral distance and power spectrum
//
// Ports: spectral_distance.py → HPC C++
// Uses built-in radix-2 FFT (same as hilbert_features.hpp).
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "simd_math.hpp"
#include "hilbert_features.hpp"   // reuse detail::fft_radix2, detail::next_pow2

namespace dqlct {

// ── Power spectrum ──────────────────────────────────────────────────────────

/// Compute one-sided power spectrum: P(k) = |FFT(signal)[k]|², k = 0..n_fft/2.
/// Returns vector of length n_fft/2 + 1.
[[nodiscard]] inline std::vector<double> compute_power_spectrum(
    const double* signal, std::size_t signal_len, std::size_t n_fft = 512)
{
    std::size_t nfft = detail::next_pow2(n_fft);

    // Interleaved complex buffer
    std::vector<double> buf(2 * nfft, 0.0);
    std::size_t copy_len = std::min(signal_len, nfft);
    for (std::size_t i = 0; i < copy_len; ++i) {
        buf[2 * i] = signal[i];
    }

    // Forward FFT
    detail::fft_radix2(buf.data(), nfft, false);

    // Compute power: |X(k)|² = Re²(k) + Im²(k)
    std::size_t n_bins = nfft / 2 + 1;
    std::vector<double> power(n_bins);
    for (std::size_t k = 0; k < n_bins; ++k) {
        double re = buf[2 * k];
        double im = buf[2 * k + 1];
        power[k] = std::max(re * re + im * im, 1e-10);  // floor to avoid log(0)
    }

    return power;
}

// ── IS-CosH distance ───────────────────────────────────────────────────────

/// Compute Itakura-Saito Cosh (IS-CosH) spectral distance:
///   D = (1/K) * Σ [P_orig(k)/P_recon(k) + P_recon(k)/P_orig(k) - 2]
///
/// Lower is better.
[[nodiscard]] inline double is_cosh_distance(
    const double* original, const double* reconstructed,
    std::size_t len, std::size_t n_fft = 512)
{
    auto P_orig  = compute_power_spectrum(original, len, n_fft);
    auto P_recon = compute_power_spectrum(reconstructed, len, n_fft);

    std::size_t K = P_orig.size();
    double sum = 0.0;

    #pragma omp simd reduction(+:sum)
    for (std::size_t k = 0; k < K; ++k) {
        double r1 = P_orig[k] / P_recon[k];
        double r2 = P_recon[k] / P_orig[k];
        sum += r1 + r2 - 2.0;
    }

    return sum / static_cast<double>(K);
}

// ── Signal framing ──────────────────────────────────────────────────────────

/// Frame a signal into overlapping windows.
/// Returns vector of frames, each of length frame_length.
[[nodiscard]] inline std::vector<std::vector<double>> frame_signal(
    const double* signal, std::size_t signal_len,
    std::size_t frame_length, std::size_t hop_length)
{
    std::vector<std::vector<double>> frames;
    std::size_t start = 0;

    while (start + frame_length <= signal_len) {
        frames.emplace_back(signal + start, signal + start + frame_length);
        start += hop_length;
    }

    return frames;
}

// ── Frame-wise IS-CosH ─────────────────────────────────────────────────────

/// Compute IS-CosH distance for each pair of frames.
[[nodiscard]] inline std::vector<double> compute_frame_distances(
    const std::vector<std::vector<double>>& orig_frames,
    const std::vector<std::vector<double>>& recon_frames,
    std::size_t n_fft = 512)
{
    std::size_t n = std::min(orig_frames.size(), recon_frames.size());
    std::vector<double> distances(n);

    #pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < n; ++i) {
        distances[i] = is_cosh_distance(
            orig_frames[i].data(), recon_frames[i].data(),
            orig_frames[i].size(), n_fft);
    }

    return distances;
}

} // namespace dqlct
