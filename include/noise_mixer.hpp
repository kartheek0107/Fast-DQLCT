#pragma once
// =============================================================================
// noise_mixer.hpp — Calibrated SNR Noise Mixing
//
// Paper ref: Stage 1 — Synthetic mixing at −15 dB to +10 dB in 2.5 dB steps
//
// Performance:
//   - Powers via vector_dot (SIMD dot product with self)
//   - 10^(SNR/10) precomputed as LUT for the 11 standard SNR values
//   - Wind noise via IIR filter (2 muls per sample)
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "simd_math.hpp"

namespace dqlct {

class NoiseMixer {
public:
    static constexpr std::size_t NUM_SNR_LEVELS = 11;
    static constexpr std::array<double, NUM_SNR_LEVELS> SNR_LEVELS = {
        -15.0, -12.5, -10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0
    };

    NoiseMixer() {
        for (std::size_t i = 0; i < NUM_SNR_LEVELS; ++i)
            snr_linear_lut_[i] = std::pow(10.0, SNR_LEVELS[i] / 10.0);
    }

    // ── White Gaussian noise (xoshiro256** + Box-Muller) ────────────────────

    [[nodiscard]] std::vector<double> generate_white_noise(std::size_t n, uint64_t seed) const {
        uint64_t s[4];
        s[0] = splitmix64(seed); s[1] = splitmix64(s[0]);
        s[2] = splitmix64(s[1]); s[3] = splitmix64(s[2]);
        std::vector<double> noise(n);
        for (std::size_t i = 0; i + 1 < n; i += 2) {
            double u1 = next_uniform(s), u2 = next_uniform(s);
            if (u1 < 1e-300) u1 = 1e-300;
            double r = std::sqrt(-2.0 * std::log(u1));
            double sv, cv; fast_sincos(TWO_PI * u2, sv, cv);
            noise[i] = r * cv; noise[i + 1] = r * sv;
        }
        if (n % 2 != 0) {
            double u1 = next_uniform(s), u2 = next_uniform(s);
            if (u1 < 1e-300) u1 = 1e-300;
            noise[n-1] = std::sqrt(-2.0*std::log(u1)) * std::cos(TWO_PI*u2);
        }
        return noise;
    }

    // ── Wind noise (1/f² via IIR, 2 muls/sample) ───────────────────────────

    [[nodiscard]] std::vector<double> generate_wind_noise(std::size_t n, uint64_t seed) const {
        auto white = generate_white_noise(n, seed);
        double y1 = 0.0, y2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double y = 0.01 * white[i] + 1.99 * y1 - 0.99 * y2;
            y2 = y1; y1 = y; white[i] = y;
        }
        return white;
    }

    // ── Pink noise (1/f via Kellet's 3-pole filter) ─────────────────────────

    [[nodiscard]] std::vector<double> generate_pink_noise(std::size_t n, uint64_t seed) const {
        auto white = generate_white_noise(n, seed);
        double b0 = 0.0, b1 = 0.0, b2 = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double w = white[i];
            b0 = 0.99765*b0 + w*0.0990460;
            b1 = 0.96300*b1 + w*0.2965164;
            b2 = 0.57000*b2 + w*1.0526913;
            white[i] = (b0 + b1 + b2 + w*0.1848) * 0.12;
        }
        return white;
    }

    // ── Core mixing: SIMD-accelerated power + vectorized add ────────────────

    [[nodiscard]] std::vector<double> mix(
        const double* clean, const double* noise,
        std::size_t n, double snr_db) const
    {
        const double P_s = vector_dot(clean, clean, n) / static_cast<double>(n);
        const double P_n = vector_dot(noise, noise, n) / static_cast<double>(n);
        if (P_n < 1e-30 || P_s < 1e-30)
            return std::vector<double>(clean, clean + n);
        const double alpha = std::sqrt(P_s / (P_n * snr_linear_lookup(snr_db)));
        std::vector<double> out(n);
        #pragma omp simd
        for (std::size_t i = 0; i < n; ++i)
            out[i] = clean[i] + alpha * noise[i];
        return out;
    }

    [[nodiscard]] std::vector<double> mix(
        const std::vector<double>& clean,
        const std::vector<double>& noise, double snr_db) const
    {
        return mix(clean.data(), noise.data(), std::min(clean.size(), noise.size()), snr_db);
    }

    [[nodiscard]] std::vector<double> mix_with_white_noise(
        const double* clean, std::size_t n, double snr_db, uint64_t seed) const
    {
        auto noise = generate_white_noise(n, seed);
        return mix(clean, noise.data(), n, snr_db);
    }

    [[nodiscard]] std::vector<double> mix_with_wind_noise(
        const double* clean, std::size_t n, double snr_db, uint64_t seed) const
    {
        auto noise = generate_wind_noise(n, seed);
        return mix(clean, noise.data(), n, snr_db);
    }

    [[nodiscard]] static double measure_snr_db(
        const double* clean, const double* noisy, std::size_t n)
    {
        double p_signal = vector_dot(clean, clean, n);
        double p_noise = 0.0;
        #pragma omp simd reduction(+:p_noise)
        for (std::size_t i = 0; i < n; ++i) {
            double d = noisy[i] - clean[i]; p_noise += d*d;
        }
        if (p_noise < 1e-30) return 100.0;
        return 10.0 * std::log10(p_signal / p_noise);
    }

private:
    std::array<double, NUM_SNR_LEVELS> snr_linear_lut_{};

    [[nodiscard]] double snr_linear_lookup(double snr_db) const {
        for (std::size_t i = 0; i < NUM_SNR_LEVELS; ++i)
            if (std::fabs(snr_db - SNR_LEVELS[i]) < 0.01) return snr_linear_lut_[i];
        return std::pow(10.0, snr_db / 10.0);
    }

    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

    static uint64_t splitmix64(uint64_t& state) {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    static double next_uniform(uint64_t s[4]) {
        const uint64_t result = rotl(s[1] * 5, 7) * 9;
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t; s[3] = rotl(s[3], 45);
        return static_cast<double>(result >> 12) * 0x1.0p-52;
    }
};

} // namespace dqlct
