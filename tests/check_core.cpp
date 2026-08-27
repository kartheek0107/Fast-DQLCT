#include "dqlct_transform.hpp"
#include "adaptive_denoiser.hpp"
#include "boom_generator.hpp"
#include "tdoa_estimator.hpp"
#include <stdexcept>
#include <iostream>
using namespace dqlct;
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
int main() {
    Quaternion q(1,2,3,4);
    require((q.mul_exp_j(.37)-q*Quaternion::exp_j(.37)).norm()<1e-12,"Right Hamilton product");
    require((q.mul_exp_j_conj(.37)-q*Quaternion::exp_j(-.37)).norm()<1e-12,"Inverse Hamilton product");
    {
        const double x[]{0,1,1,4,6}; // Absolute second differences: 1,3,1.
        const double scale=0.6745*std::sqrt(6.0);
        require(std::abs(SoftThreshold::estimate_noise_from_input(x,4)-2/scale)<1e-12,"Even-count noise median");
        require(std::abs(SoftThreshold::estimate_noise_from_input(x,5)-1/scale)<1e-12,"Odd-count noise median");
    }
    for (std::size_t n:{31,64}) {
        QuaternionArray x(n);
        for (std::size_t i=0;i<n;++i) x.set(i,{std::sin(.1*i),std::cos(.4*i),std::sin(.3*i),std::cos(.2*i)});
        QLCT1D t(n,.002,1,-1,0);
        auto y=t.direct_transform(x), z=t.inverse_transform(y);
        for (std::size_t m=0;m<n;++m) {
            Quaternion ref;
            for (std::size_t i=0;i<n;++i) ref+=x[i]*Quaternion::exp_j(.001*i*i-TWO_PI*i*m/n);
            ref*=1/std::sqrt(static_cast<double>(n));
            require((ref-y[m]).norm()<1e-10,"DQLCT vs Hamilton-sum oracle");
            require((x[m]-z[m]).norm()<1e-10,"DQLCT round trip");
        }
    }
    for (double delay:{-17.3,-1.,0.,.3,1.,17.3}) {
        BoomParams p; p.station_delay_samples=delay;
        auto [a,b]=BoomGenerator::generate_station_pair(p);
        for (bool phat:{false,true}) {
            TDOAEstimator t(phat); auto r=t.estimate(a,b,p.sample_rate);
            require(std::abs(r.delay_samples-delay)<.1,"Fractional delay sign/accuracy");
        }
    }
    for (bool down:{false,true}) {
        BoomParams p;p.shaped_chirp_f0=150;p.shaped_chirp_f1=950;
        if (down) std::swap(p.shaped_chirp_f0,p.shaped_chirp_f1);
        auto a=BoomGenerator::generate_shaped_boom(p);
        auto b=BoomGenerator::fractional_delay(a,17.3);
        auto r=denoise_pair(a.data(),b.data(),a.size());
        auto swapped=denoise_pair(b.data(),a.data(),a.size());
        double beta=(p.shaped_chirp_f1-p.shaped_chirp_f0)/.04/(16000.*16000.)*a.size()*a.size();
        require(std::abs(r.chirp_beta-beta)<4,"Resolved chirp selected in sample units");
        require(r.chirp_beta==swapped.chirp_beta,"Sensor-symmetric parameter selection");
        for (std::size_t i=0;i<a.size();++i)
            require(std::abs(r.first[i]-swapped.second[i])<1e-9,"Joint shrinkage sensor symmetry");
    }
    {
        BoomParams p;auto [a,b]=BoomGenerator::generate_station_pair(p);
        auto adaptive=denoise_pair(a.data(),b.data(),a.size());
        auto fixed=denoise_pair(a.data(),b.data(),a.size(),DenoiseMode::StaticQFT);
        require(adaptive.chirp_beta==0,"N-wave Fourier fallback");
        for (std::size_t i=0;i<a.size();++i)
            require(std::abs(adaptive.first[i]-fixed.first[i])<1e-12,"Fallback equals static QFT");
    }
    std::cout<<"PASS: Hamilton oracle, non-power-of-two transforms, fractional TDOA, chirp selection, matched fallback\n";
}
