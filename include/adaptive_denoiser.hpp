#pragma once
// Right-sided DQLCT with common chirp selection and matched scalar/QFT ablations.
#include "bivariate_encoder.hpp"
#include "dqlct_transform.hpp"
#include "soft_threshold.hpp"
#include <numeric>

namespace dqlct {
enum class DenoiseMode { Adaptive, StaticQFT, ScalarLCT, SoftThreshold };
struct DenoiseResult {
    std::vector<double> first, second, magnitude, gain;
    double chirp_beta=0, noise_sigma=0;
};

inline DenoiseResult denoise_pair(const double* first, const double* second,
                                  std::size_t n, DenoiseMode mode=DenoiseMode::Adaptive) {
    if (n<4) throw std::invalid_argument("Denoising requires at least four samples");
    const std::size_t L=next_pow2(n);
    std::vector<double> a(L,0), b(L,0);
    std::copy_n(first,n,a.begin()); std::copy_n(second,n,b.begin());
    BivariateQuaternionEncoder encoder(L);
    auto q=encoder.encode(a.data(),b.data(),L,false);
    DenoiseResult result;
    result.noise_sigma=SoftThreshold::estimate_noise_from_inputs(first,second,n);

    // beta = alpha n^2/(2 pi); all candidates use b=1, d=0, c=-1.
    // d=0 is nonsingular at alpha=0 and its output phase cannot affect norms.
    // Two complex FFTs evaluate the exact right-sided quaternion transform.
    FFTPlan plan(L);
    std::vector<double> fa(2*L), fb(2*L);
    auto concentration=[&](double beta) {
        for (std::size_t i=0;i<L;++i) {
            double phase=-PI*beta*double(i)*double(i)/(double(n)*double(n));
            double s,c;fast_sincos(phase,s,c);
            fa[2*i]=q.w()[i]*c-q.y()[i]*s;fa[2*i+1]=q.w()[i]*s+q.y()[i]*c;
            fb[2*i]=q.x()[i]*c-q.z()[i]*s;fb[2*i+1]=q.x()[i]*s+q.z()[i]*c;
        }
        plan.forward(fa.data());plan.forward(fb.data());
        double score=0;
        for (std::size_t i=0;i<L;++i) {
            double p=fa[2*i]*fa[2*i]+fa[2*i+1]*fa[2*i+1]
                    +fb[2*i]*fb[2*i]+fb[2*i+1]*fb[2*i+1];
            score+=p*p;
        }
        return score;
    };
    if (mode!=DenoiseMode::StaticQFT) {
        double base=concentration(0), best=base, beta=0;
        for (int candidate=-128;candidate<=128;candidate+=8) {
            if (candidate==0) continue;
            double score=concentration(candidate);
            if (score>best) {best=score;beta=candidate;}
        }
        double center=beta;
        for (int delta=-6;delta<=6;delta+=2) {
            double candidate=std::clamp(center+delta,-128.0,128.0);
            double score=concentration(candidate);
            if (score>best) {best=score;beta=candidate;}
        }
        // Fixed development-set guard against adapting to negligible changes.
        if (best>1.05*base) result.chirp_beta=beta;
    }
    double alpha=TWO_PI*result.chirp_beta/(double(n)*double(n));
    QLCT1D transform(L,-alpha,1,-1,0);
    auto spectrum=transform.direct_transform(q);
    std::vector<double> p1(L),p2(L);
    result.magnitude.resize(L);result.gain.resize(L);
    for (std::size_t i=0;i<L;++i) {
        p1[i]=spectrum.w()[i]*spectrum.w()[i]+spectrum.y()[i]*spectrum.y()[i];
        p2[i]=spectrum.x()[i]*spectrum.x()[i]+spectrum.z()[i]*spectrum.z()[i];
        result.magnitude[i]=std::sqrt(p1[i]+p2[i]);
    }
    // Analytic white-noise coefficient power is 4 sigma^2 per sensor in the
    // positive band. n/L accounts for zero padding. Use the same noise estimate,
    // three-bin neighborhood and factor 2 in the scalar and joint variants.
    // ponytail: this white-noise calibration is approximate under colored noise;
    // a frequency-dependent covariance model is the next step for that case.
    double noise=4*result.noise_sigma*result.noise_sigma*double(n)/double(L);
    auto gain=[&](double power, int channels) {
        return power>0 ? std::max(0.0,1-2*channels*noise/power) : 0.0;
    };
    for (std::size_t i=0;i<L;++i) {
        auto left=(i+L-1)%L, right=(i+1)%L;
        double avg1=(p1[left]+p1[i]+p1[right])/3;
        double avg2=(p2[left]+p2[i]+p2[right])/3;
        double g1,g2;
        if (mode==DenoiseMode::ScalarLCT) {g1=gain(avg1,1);g2=gain(avg2,1);}
        else if (mode==DenoiseMode::SoftThreshold) {
            double lambda=result.noise_sigma*std::sqrt(2*std::log(double(L)));
            g1=g2=std::max(0.0,1-lambda/(result.magnitude[i]+1e-30));
        } else {g1=g2=gain(avg1+avg2,2);}
        result.gain[i]=g1;
        spectrum.w()[i]*=g1;spectrum.y()[i]*=g1;
        spectrum.x()[i]*=g2;spectrum.z()[i]*=g2;
    }
    auto recon=transform.inverse_transform(spectrum);
    result.first.assign(recon.w(),recon.w()+n);
    result.second.assign(recon.x(),recon.x()+n);
    return result;
}
} // namespace dqlct
