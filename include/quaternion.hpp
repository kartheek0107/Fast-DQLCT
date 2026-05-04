#pragma once
// =============================================================================
// quaternion.hpp — HPC Quaternion algebra for DQLCT pipeline
//
// Provides:
//   - Quaternion struct (AoS, 32-byte aligned)
//   - QuaternionArray (SoA layout for SIMD batch operations)
//   - Specialized mul_exp_j: 8 muls instead of 16 for Hamilton × exp_j kernel
//   - Full operator set, norm, conjugate, normalize, exp_i/exp_j
// =============================================================================

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <format>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#include "simd_math.hpp"

namespace dqlct {

// ── AoS Quaternion (single value) ───────────────────────────────────────────

/// Quaternion q = w + xi + yj + zk.  32-byte aligned for SIMD loads.
struct alignas(32) Quaternion {
    double w = 0.0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    constexpr Quaternion() noexcept = default;
    constexpr Quaternion(double w_, double x_, double y_, double z_) noexcept
        : w(w_), x(x_), y(y_), z(z_) {}

    // ── Arithmetic ──────────────────────────────────────────────────────────

    // Addition
    constexpr Quaternion& operator+=(const Quaternion& o) noexcept {
        w += o.w; x += o.x; y += o.y; z += o.z;
        return *this;
    }
    friend constexpr Quaternion operator+(const Quaternion& a, const Quaternion& b) noexcept {
        return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z};
    }

    // Subtraction
    constexpr Quaternion& operator-=(const Quaternion& o) noexcept {
        w -= o.w; x -= o.x; y -= o.y; z -= o.z;
        return *this;
    }
    friend constexpr Quaternion operator-(const Quaternion& a, const Quaternion& b) noexcept {
        return {a.w - b.w, a.x - b.x, a.y - b.y, a.z - b.z};
    }

    // Scalar multiplication
    constexpr Quaternion& operator*=(double s) noexcept {
        w *= s; x *= s; y *= s; z *= s;
        return *this;
    }
    friend constexpr Quaternion operator*(const Quaternion& q, double s) noexcept {
        return {q.w * s, q.x * s, q.y * s, q.z * s};
    }
    friend constexpr Quaternion operator*(double s, const Quaternion& q) noexcept {
        return q * s;
    }

    // Hamilton product (general)
    constexpr Quaternion& operator*=(const Quaternion& o) noexcept {
        double nw = w*o.w - x*o.x - y*o.y - z*o.z;
        double nx = w*o.x + x*o.w + y*o.z - z*o.y;
        double ny = w*o.y - x*o.z + y*o.w + z*o.x;
        double nz = w*o.z + x*o.y - y*o.x + z*o.w;
        w = nw; x = nx; y = ny; z = nz;
        return *this;
    }
    friend constexpr Quaternion operator*(const Quaternion& a, const Quaternion& b) noexcept {
        return {
            a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
            a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
            a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
            a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w
        };
    }

    // ── Norms & transformations ─────────────────────────────────────────────

    [[nodiscard]] constexpr Quaternion conjugate() const noexcept {
        return {w, -x, -y, -z};
    }

    [[nodiscard]] constexpr double norm_squared() const noexcept {
        return w*w + x*x + y*y + z*z;
    }

    [[nodiscard]] double norm() const noexcept {
        return std::sqrt(norm_squared());
    }

    [[nodiscard]] double abs() const noexcept { return norm(); }

    [[nodiscard]] Quaternion normalize() const noexcept {
        double nsq = norm_squared();
        if (nsq < 1e-30) return {0.0, 0.0, 0.0, 0.0};
        double inv = 1.0 / std::sqrt(nsq);
        return {w * inv, x * inv, y * inv, z * inv};
    }

    // ── Exponentials ────────────────────────────────────────────────────────

    /// exp(j·θ) = cos(θ) + j·sin(θ)  →  (cosθ, 0, sinθ, 0)
    [[nodiscard]] static Quaternion exp_j(double theta) noexcept {
        double s, c;
        fast_sincos(theta, s, c);
        return {c, 0.0, s, 0.0};
    }

    /// exp(i·θ) = cos(θ) + i·sin(θ)  →  (cosθ, sinθ, 0, 0)
    [[nodiscard]] static Quaternion exp_i(double theta) noexcept {
        double s, c;
        fast_sincos(theta, s, c);
        return {c, s, 0.0, 0.0};
    }

    // ── Specialized: q * exp_j(θ)  ──────────────────────────────────────────
    //
    // Since exp_j(θ) = (cosθ, 0, sinθ, 0), the Hamilton product simplifies:
    //   result.w =  q.w·cosθ - q.y·sinθ        (2 muls, 1 sub)
    //   result.x =  q.x·cosθ - q.z·sinθ        (2 muls, 1 add)
    //   result.y =  q.w·sinθ + q.y·cosθ        (2 muls, 1 add)
    //   result.z = q.x·sinθ + q.z·cosθ        (2 muls, 1 add)
    //
    // Total: 8 muls + 4 add/sub  vs  16 muls + 12 add/sub for general product.

    /// Compute this * exp_j(θ) using the optimised 8-mul kernel.
    [[nodiscard]] Quaternion mul_exp_j(double theta) const noexcept {
        double s, c;
        fast_sincos(theta, s, c);
        return {
             w*c - y*s,
             x*c - z*s,
             w*s + y*c,
            x*s + z*c
        };
    }

    /// Compute this * exp_j(-θ) = this * conj(exp_j(θ))  (for inverse transform)
    [[nodiscard]] Quaternion mul_exp_j_conj(double theta) const noexcept {
        double s, c;
        fast_sincos(theta, s, c);
        // exp_j(-θ) = (cosθ, 0, -sinθ, 0)
        return {
             w*c + y*s,
             x*c + z*s,
            -w*s + y*c,
            -x*s + z*c
        };
    }

    // ── Conversion ──────────────────────────────────────────────────────────

    [[nodiscard]] constexpr std::array<double, 4> to_array() const noexcept {
        return {w, x, y, z};
    }

    friend std::ostream& operator<<(std::ostream& os, const Quaternion& q) {
        return os << std::format("{:.6f} + {:.6f}i + {:.6f}j + {:.6f}k",
                                 q.w, q.x, q.y, q.z);
    }
};

// ── SoA QuaternionArray (batch container) ───────────────────────────────────
//
// Stores w[], x[], y[], z[] as separate contiguous aligned arrays.
// This layout enables SIMD vectorisation of batch operations (norms, mul_exp_j,
// accumulation) where the compiler can process 4 doubles per AVX2 instruction.

class QuaternionArray {
public:
    QuaternionArray() noexcept = default;

    /// Construct with given size, zero-initialised.
    explicit QuaternionArray(std::size_t n)
        : n_(n),
          w_(aligned_alloc_array<double>(n)),
          x_(aligned_alloc_array<double>(n)),
          y_(aligned_alloc_array<double>(n)),
          z_(aligned_alloc_array<double>(n))
    {}

    /// Construct from a vector of AoS Quaternions.
    explicit QuaternionArray(std::span<const Quaternion> qs)
        : QuaternionArray(qs.size())
    {
        for (std::size_t i = 0; i < n_; ++i) {
            w_[i] = qs[i].w;
            x_[i] = qs[i].x;
            y_[i] = qs[i].y;
            z_[i] = qs[i].z;
        }
    }

    // ── Accessors ───────────────────────────────────────────────────────────

    [[nodiscard]] std::size_t size() const noexcept { return n_; }
    [[nodiscard]] bool empty() const noexcept { return n_ == 0; }

    [[nodiscard]] double* w() noexcept { return w_.get(); }
    [[nodiscard]] double* x() noexcept { return x_.get(); }
    [[nodiscard]] double* y() noexcept { return y_.get(); }
    [[nodiscard]] double* z() noexcept { return z_.get(); }

    [[nodiscard]] const double* w() const noexcept { return w_.get(); }
    [[nodiscard]] const double* x() const noexcept { return x_.get(); }
    [[nodiscard]] const double* y() const noexcept { return y_.get(); }
    [[nodiscard]] const double* z() const noexcept { return z_.get(); }

    /// Get single element as AoS Quaternion.
    [[nodiscard]] Quaternion operator[](std::size_t i) const noexcept {
        return {w_[i], x_[i], y_[i], z_[i]};
    }

    /// Set single element.
    void set(std::size_t i, const Quaternion& q) noexcept {
        w_[i] = q.w; x_[i] = q.x; y_[i] = q.y; z_[i] = q.z;
    }

    /// Set single element from components.
    void set(std::size_t i, double wv, double xv, double yv, double zv) noexcept {
        w_[i] = wv; x_[i] = xv; y_[i] = yv; z_[i] = zv;
    }

    // ── Batch operations (SIMD-friendly) ────────────────────────────────────

    /// Compute |q[i]|² for all elements into output array.
    void norm_squared_batch(double* __restrict__ out) const noexcept {
        vector_norm_sq_4(w_.get(), x_.get(), y_.get(), z_.get(), out, n_);
    }

    /// Compute |q[i]| for all elements into output array.
    void norm_batch(double* __restrict__ out) const noexcept {
        vector_norm_sq_4(w_.get(), x_.get(), y_.get(), z_.get(), out, n_);
        vector_sqrt(out, out, n_);
    }

    /// Total energy: Σ |q[i]|²
    [[nodiscard]] double total_energy() const noexcept {
        double e = 0.0;
        const double* pw = w_.get();
        const double* px = x_.get();
        const double* py = y_.get();
        const double* pz = z_.get();
        #pragma omp simd reduction(+:e)
        for (std::size_t i = 0; i < n_; ++i) {
            e += pw[i]*pw[i] + px[i]*px[i] + py[i]*py[i] + pz[i]*pz[i];
        }
        return e;
    }

    /// Convert back to vector of AoS Quaternions.
    [[nodiscard]] std::vector<Quaternion> to_aos() const {
        std::vector<Quaternion> out(n_);
        for (std::size_t i = 0; i < n_; ++i) {
            out[i] = {w_[i], x_[i], y_[i], z_[i]};
        }
        return out;
    }

    /// Deep copy.
    [[nodiscard]] QuaternionArray clone() const {
        QuaternionArray copy(n_);
        std::memcpy(copy.w_.get(), w_.get(), n_ * sizeof(double));
        std::memcpy(copy.x_.get(), x_.get(), n_ * sizeof(double));
        std::memcpy(copy.y_.get(), y_.get(), n_ * sizeof(double));
        std::memcpy(copy.z_.get(), z_.get(), n_ * sizeof(double));
        return copy;
    }

private:
    std::size_t n_ = 0;
    AlignedPtr<double> w_{};
    AlignedPtr<double> x_{};
    AlignedPtr<double> y_{};
    AlignedPtr<double> z_{};
};

// ── Utility: create QuaternionArray from raw doubles ────────────────────────

/// Create from interleaved [w,x,y,z, w,x,y,z, ...] data.
[[nodiscard]] inline QuaternionArray create_quaternion_array_interleaved(
    const double* data, std::size_t n_quats)
{
    QuaternionArray arr(n_quats);
    for (std::size_t i = 0; i < n_quats; ++i) {
        arr.set(i, data[4*i], data[4*i+1], data[4*i+2], data[4*i+3]);
    }
    return arr;
}

/// Create from real-valued signal (w = data[i], x = y = z = 0).
[[nodiscard]] inline QuaternionArray create_real_quaternion_array(
    const double* data, std::size_t n)
{
    QuaternionArray arr(n);
    std::memcpy(arr.w(), data, n * sizeof(double));
    // x, y, z are already zero from construction
    return arr;
}

/// Extract components into 4 separate vectors.
inline void quaternion_array_to_components(
    const QuaternionArray& arr,
    std::vector<double>& w_out,
    std::vector<double>& x_out,
    std::vector<double>& y_out,
    std::vector<double>& z_out)
{
    std::size_t n = arr.size();
    w_out.resize(n); x_out.resize(n); y_out.resize(n); z_out.resize(n);
    std::memcpy(w_out.data(), arr.w(), n * sizeof(double));
    std::memcpy(x_out.data(), arr.x(), n * sizeof(double));
    std::memcpy(y_out.data(), arr.y(), n * sizeof(double));
    std::memcpy(z_out.data(), arr.z(), n * sizeof(double));
}

} // namespace dqlct