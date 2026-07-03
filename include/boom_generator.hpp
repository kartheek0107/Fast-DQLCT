#pragma once
// =============================================================================
// boom_generator.hpp — Synthetic Sonic Boom Waveform Generation
//
// Paper ref: NASA QSF18 / PCBoom N-wave model
//
// Waveforms:
//   1. Classic N-wave:      b(t) = P_peak · (1 − 2t/T) · rect(t/T)
//   2. Modified Friedlander: b(t) = P_peak · (1 − t/τ) · exp(−αt/τ)
//   3. Shaped boom (X-59):   Gaussian-enveloped chirp
//
// Performance:
//   - Geometric series exp() for Friedlander (1 mul/sample vs exp())
//   - Branchless rect() via integer comparison mask
//   - 65-tap windowed-sinc interpolation for fractional sample delay
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <utility>
#include <stdexcept>
#include <vector>

#include "simd_math.hpp"

namespace dqlct {

// ── Configuration ───────────────────────────────────────────────────────────

struct BoomParams {
    double peak_pressure      = 100.0;    // Pa (N-wave peak overpressure)
    double duration_ms        = 40.0;     // N-wave total duration in ms
    double rise_time_ms       = 0.5;      // Shock front rise time in ms
    double sample_rate        = 16000.0;  // Hz
    double station_delay_samples = 17.3;  // Fractional sample TDOA ground truth
    double friedlander_alpha  = 1.5;      // Friedlander decay parameter
    double shaped_chirp_f0    = 20.0;     // Shaped boom start freq Hz
    double shaped_chirp_f1    = 80.0;     // Shaped boom end freq Hz
};

// ── BoomGenerator ───────────────────────────────────────────────────────────

class BoomGenerator {
public:
    // ── Classic N-wave ──────────────────────────────────────────────────────
    //
    // b(t) = P_peak · (1 − 2t/T) for 0 ≤ t ≤ T, else 0
    // Branchless rect: value is multiplied by mask = (t >= 0) & (t <= T)
    // which compiles to conditional moves (no branch mispredicts)

    [[nodiscard]] static std::vector<double> generate_nwave(const BoomParams& p) {
        const double sr = p.sample_rate;
        const double T  = p.duration_ms * 0.001;          // duration in seconds
        const std::size_t T_samples = static_cast<std::size_t>(T * sr + 0.5);
        // Add leading/trailing silence: 20% each side
        const std::size_t pad = T_samples / 5;
        const std::size_t total = T_samples + 2 * pad;

        std::vector<double> out(total, 0.0);
        const double inv_T = 1.0 / T;
        const double two_inv_T = 2.0 * inv_T;

        // Core N-wave generation — branchless, vectorizable
        #pragma omp simd
        for (std::size_t i = 0; i < T_samples; ++i) {
            const double t = static_cast<double>(i) / sr;
            out[pad + i] = p.peak_pressure * (1.0 - two_inv_T * t);
        }

        // Apply smooth rise time if specified (tanh shaping at edges)
        if (p.rise_time_ms > 0.0) {
            const double rise_samples = p.rise_time_ms * 0.001 * sr;
            const double inv_rise = 1.0 / rise_samples;
            // Smooth the leading edge
            for (std::size_t i = 0; i < static_cast<std::size_t>(rise_samples * 4); ++i) {
                if (pad + i >= total) break;
                double frac = static_cast<double>(i) * inv_rise;
                // Use tanh for smooth transition (faster than erf)
                double smooth = 0.5 * (1.0 + std::tanh(3.0 * (frac - 1.0)));
                out[pad + i] *= smooth;
            }
            // Smooth the trailing edge
            for (std::size_t i = 0; i < static_cast<std::size_t>(rise_samples * 4); ++i) {
                std::size_t idx = pad + T_samples - 1 - i;
                if (idx >= total) continue;
                double frac = static_cast<double>(i) * inv_rise;
                double smooth = 0.5 * (1.0 + std::tanh(3.0 * (frac - 1.0)));
                out[idx] *= smooth;
            }
        }

        return out;
    }

    // ── Modified Friedlander blast wave ─────────────────────────────────────
    //
    // b(t) = P_peak · (1 − t/τ) · exp(−α·t/τ)  for t ≥ 0
    //
    // Greedy: Compute exp() via geometric series:
    //   exp(−α·n·dt/τ) = r^n  where  r = exp(−α·dt/τ)
    //   → 1 multiply per sample instead of exp() per sample

    [[nodiscard]] static std::vector<double> generate_friedlander(const BoomParams& p) {
        const double sr = p.sample_rate;
        const double tau = p.duration_ms * 0.001;
        const double dt = 1.0 / sr;
        const double alpha = p.friedlander_alpha;

        // Duration: go until amplitude drops below 1e-6 of peak
        // |b(t)| ≈ P_peak · exp(−α·t/τ) → drops below threshold at t ≈ 14τ/α
        const double t_max = std::min(14.0 * tau / alpha, 0.5); // cap at 500ms
        const std::size_t n_samples = static_cast<std::size_t>(t_max * sr + 0.5);
        const std::size_t pad = n_samples / 5;
        const std::size_t total = n_samples + 2 * pad;

        std::vector<double> out(total, 0.0);

        // Geometric series for exp(−α·n·dt/τ)
        const double r = std::exp(-alpha * dt / tau);     // ratio (computed once)
        const double inv_tau = 1.0 / tau;
        double exp_val = 1.0;                             // r^0 = 1

        for (std::size_t i = 0; i < n_samples; ++i) {
            const double t = static_cast<double>(i) * dt;
            out[pad + i] = p.peak_pressure * (1.0 - t * inv_tau) * exp_val;
            exp_val *= r;  // geometric step: 1 mul instead of exp()
        }

        return out;
    }

    // ── Shaped low-boom (X-59 style) ────────────────────────────────────────
    //
    // Gaussian-enveloped chirp: smooth, low-amplitude sonic boom signature
    // b(t) = P_peak · exp(−(t−tc)²/(2σ²)) · sin(2π·f(t)·t)
    // where f(t) = f0 + (f1−f0)·t/T  (linear chirp)

    [[nodiscard]] static std::vector<double> generate_shaped_boom(const BoomParams& p) {
        const double sr = p.sample_rate;
        const double T = p.duration_ms * 0.001;
        const std::size_t T_samples = static_cast<std::size_t>(T * sr + 0.5);
        const std::size_t pad = T_samples / 5;
        const std::size_t total = T_samples + 2 * pad;

        std::vector<double> out(total, 0.0);

        const double tc = T * 0.5;                        // center time
        const double sigma = T * 0.2;                     // Gaussian width
        const double inv_2sigma2 = 1.0 / (2.0 * sigma * sigma);
        const double f0 = p.shaped_chirp_f0;
        const double chirp_rate = (p.shaped_chirp_f1 - f0) / T;
        const double dt = 1.0 / sr;

        for (std::size_t i = 0; i < T_samples; ++i) {
            const double t = static_cast<double>(i) * dt;
            const double dt_c = t - tc;
            // Gaussian envelope — exp via direct call (only used in generation, not hot path)
            const double envelope = std::exp(-dt_c * dt_c * inv_2sigma2);
            // Instantaneous frequency chirp
            const double freq = f0 + 0.5 * chirp_rate * t;
            double s, c;
            fast_sincos(TWO_PI * freq * t, s, c);
            out[pad + i] = p.peak_pressure * envelope * s;
        }

        return out;
    }

    // Windowed-sinc fractional delay, with zero extension and 65 taps.
    // Positive delay means the second sensor receives the transient later.
    static std::vector<double> fractional_delay(const std::vector<double>& signal,
                                                 double delay) {
        if (!std::isfinite(delay) || std::abs(delay)>double(signal.size()))
            throw std::invalid_argument("Delay must lie within the record");
        auto integer=static_cast<std::ptrdiff_t>(std::floor(delay));
        double fraction=delay-double(integer);
        std::vector<double> output(signal.size(),0.0);
        double taps[65],sum=0;
        for (int k=-32;k<=32;++k) {
            double x=k-fraction;
            double sinc=std::abs(x)<1e-12 ? 1.0 : std::sin(PI*x)/(PI*x);
            taps[k+32]=sinc*.5*(1+std::cos(PI*x/33));sum+=taps[k+32];
        }
        for (std::size_t i=0;i<signal.size();++i)
            for (int k=-32;k<=32;++k) {
                auto src=static_cast<std::ptrdiff_t>(i)-integer-k;
                if (src>=0 && src<static_cast<std::ptrdiff_t>(signal.size()))
                    output[i]+=signal[src]*taps[k+32]/sum;
            }
        return output;
    }

    static std::pair<std::vector<double>,std::vector<double>>
    generate_station_pair(const BoomParams& p) {
        auto first=generate_nwave(p);
        auto second=fractional_delay(first,p.station_delay_samples);
        return {std::move(first),std::move(second)};
    }

    static std::pair<std::vector<double>,std::vector<double>>
    generate_friedlander_pair(const BoomParams& p) {
        auto first=generate_friedlander(p);
        auto second=fractional_delay(first,p.station_delay_samples);
        return {std::move(first),std::move(second)};
    }
};
} // namespace dqlct
