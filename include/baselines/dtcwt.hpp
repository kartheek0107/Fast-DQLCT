#pragma once
// Standard 1D DTCWT: near_sym_a at level 1, Kingsbury qshift_a thereafter.
// C++ implementation of dtcwt 0.14.0's symmetric-extension filter bank.
// Adapted from Rich Wareham, Nick Kingsbury and Cian Shaffrey's implementation:
// https://github.com/rjw57/dtcwt (see third_party/dtcwt-LICENSE.txt).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace dqlct::baselines {
class DTCWTDenoise {
    using Vec = std::vector<double>;
    int levels_;
    static constexpr std::array<double, 5> h0o{-0.05, 0.25, 0.6, 0.25, -0.05};
    static constexpr std::array<double, 7> g0o{-0.010714285714285713, -0.05357142857142857, 0.26071428571428573, 0.6071428571428571, 0.26071428571428573, -0.05357142857142857, -0.010714285714285713};
    static constexpr std::array<double, 7> h1o{0.010714285714285713, -0.05357142857142857, -0.26071428571428573, 0.6071428571428571, -0.26071428571428573, -0.05357142857142857, 0.010714285714285713};
    static constexpr std::array<double, 5> g1o{-0.05, -0.25, 0.6, -0.25, -0.05};
    static constexpr std::array<double, 10> h0a{0.051130405283831656, -0.013975370246888838, -0.10983605166597087, 0.26383956105893763, 0.7666284677930372, 0.5636557101270515, 0.0008736226952170968, -0.1002312195074762, -0.0016896812725281543, -0.006181881892116438};
    static constexpr std::array<double, 10> h0b{-0.006181881892116438, -0.0016896812725281543, -0.1002312195074762, 0.0008736226952170968, 0.5636557101270515, 0.7666284677930372, 0.26383956105893763, -0.10983605166597087, -0.013975370246888838, 0.051130405283831656};
    static constexpr std::array<double, 10> g0a{-0.006181881892116438, -0.0016896812725281543, -0.1002312195074762, 0.0008736226952170968, 0.5636557101270515, 0.7666284677930372, 0.26383956105893763, -0.10983605166597087, -0.013975370246888838, 0.051130405283831656};
    static constexpr std::array<double, 10> g0b{0.051130405283831656, -0.013975370246888838, -0.10983605166597087, 0.26383956105893763, 0.7666284677930372, 0.5636557101270515, 0.0008736226952170968, -0.1002312195074762, -0.0016896812725281543, -0.006181881892116438};
    static constexpr std::array<double, 10> h1a{-0.006181881892116438, 0.0016896812725281543, -0.1002312195074762, -0.0008736226952170968, 0.5636557101270515, -0.7666284677930372, 0.26383956105893763, 0.10983605166597087, -0.013975370246888838, -0.051130405283831656};
    static constexpr std::array<double, 10> h1b{-0.051130405283831656, -0.013975370246888838, 0.10983605166597087, 0.26383956105893763, -0.7666284677930372, 0.5636557101270515, -0.0008736226952170968, -0.1002312195074762, 0.0016896812725281543, -0.006181881892116438};
    static constexpr std::array<double, 10> g1a{-0.051130405283831656, -0.013975370246888838, 0.10983605166597087, 0.26383956105893763, -0.7666284677930372, 0.5636557101270515, -0.0008736226952170968, -0.1002312195074762, 0.0016896812725281543, -0.006181881892116438};
    static constexpr std::array<double, 10> g1b{-0.006181881892116438, 0.0016896812725281543, -0.1002312195074762, -0.0008736226952170968, 0.5636557101270515, -0.7666284677930372, 0.26383956105893763, 0.10983605166597087, -0.013975370246888838, -0.051130405283831656};

    // Half-sample symmetric extension, including when filters exceed the signal.
    static double sample(const Vec& x, std::ptrdiff_t i) {
        auto n = static_cast<std::ptrdiff_t>(x.size());
        i = ((i % (2*n)) + 2*n) % (2*n);
        return x[static_cast<std::size_t>(i < n ? i : 2*n-1-i)];
    }
    template<std::size_t M>
    static Vec filter(const Vec& x, const std::array<double, M>& h) {
        Vec y(x.size(), 0.0);
        for (std::size_t i=0; i<x.size(); ++i)
            for (std::size_t k=0; k<M; ++k)
                y[i] += h[k]*sample(x, static_cast<std::ptrdiff_t>(i+M/2)-static_cast<std::ptrdiff_t>(k));
        return y;
    }
    static Vec down(const Vec& x, const std::array<double,10>& ha,
                    const std::array<double,10>& hb) {
        Vec y(x.size()/2, 0.0);
        double dot=0;
        for (int k=0; k<10; ++k) dot+=ha[k]*hb[k];
        int a=dot>0 ? 0 : 1, b=1-a;
        for (std::size_t j=0; j<x.size()/4; ++j)
            for (int k=0; k<5; ++k) {
                auto i=static_cast<std::ptrdiff_t>(4*j)-4*k;
                y[2*j+a] += ha[2*k]*sample(x,i+10)+ha[2*k+1]*sample(x,i+8);
                y[2*j+b] += hb[2*k]*sample(x,i+11)+hb[2*k+1]*sample(x,i+9);
            }
        return y;
    }
    static Vec up(const Vec& x, const std::array<double,10>& ha,
                  const std::array<double,10>& hb) {
        Vec y(2*x.size(), 0.0);
        double dot=0;
        for (int k=0; k<10; ++k) dot+=ha[k]*hb[k];
        for (std::size_t j=0; j<x.size()/2; ++j)
            for (int k=0; k<5; ++k) {
                auto i=static_cast<std::ptrdiff_t>(2*j)-2*k;
                double xa=sample(x,i+(dot>0 ? 5 : 4));
                double xb=sample(x,i+(dot>0 ? 4 : 5));
                y[4*j]   += ha[2*k]*xb;
                y[4*j+1] += hb[2*k]*xa;
                y[4*j+2] += ha[2*k+1]*xb;
                y[4*j+3] += hb[2*k+1]*xa;
            }
        return y;
    }
public:
    explicit DTCWTDenoise(int levels=4) : levels_(levels) {
        if (levels<1 || levels>20) throw std::invalid_argument("DTCWT levels must be 1..20");
    }
    [[nodiscard]] Vec denoise(const double* signal, std::size_t n,
                              double threshold=-1.0) const {
        if (!n) return {};
        Vec lo(signal,signal+n);
        if (n%2) lo.push_back(lo.back());
        std::vector<Vec> details;
        details.push_back(filter(lo,h1o));
        lo=filter(lo,h0o);
        for (int level=1; level<levels_; ++level) {
            if (lo.size()%4) {
                lo.insert(lo.begin(),lo.front());
                lo.push_back(lo.back());
            }
            details.push_back(down(lo,h1b,h1a));
            lo=down(lo,h0b,h0a);
        }
        if (threshold<0) {
            // Real/imaginary finest-band MAD and universal complex soft threshold.
            Vec abs_d=details.front();
            for (auto& v:abs_d) v=std::abs(v);
            auto mid=abs_d.begin()+abs_d.size()/2;
            std::nth_element(abs_d.begin(),mid,abs_d.end());
            double median=(*mid+*std::max_element(abs_d.begin(),mid))/2;
            threshold=median/0.6745*std::sqrt(2*std::log(static_cast<double>(n)));
        }
        for (auto& hi:details)
            for (std::size_t i=0; i<hi.size(); i+=2) {
                double mag=std::hypot(hi[i],hi[i+1]);
                double gain=mag>0 ? std::max(0.0,1-threshold/mag) : 0.0;
                hi[i]*=gain; hi[i+1]*=gain;
            }
        for (int level=levels_-1; level>=1; --level) {
            auto hi=up(details[level],g1b,g1a);
            lo=up(lo,g0b,g0a);
            for (std::size_t i=0; i<lo.size(); ++i) lo[i]+=hi[i];
            if (lo.size()!=details[level-1].size()) lo=Vec(lo.begin()+1,lo.end()-1);
        }
        auto hi=filter(details.front(),g1o);
        lo=filter(lo,g0o);
        lo.resize(n);
        for (std::size_t i=0; i<n; ++i) lo[i]+=hi[i];
        return lo;
    }
    [[nodiscard]] Vec denoise(const Vec& signal, double threshold=-1.0) const {
        return denoise(signal.data(),signal.size(),threshold);
    }
};
} // namespace dqlct::baselines
