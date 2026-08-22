#include <chrono>
#include <cmath>
#include <format>
#include <iostream>

#include "quaternion.hpp"

using namespace dqlct;

int main() {
    const int iterations = 1'000'000;

    Quaternion q1(1.0, 2.0, 3.0, 4.0);
    Quaternion q2 = Quaternion(5.0, 6.0, 7.0, 8.0).normalize();

    auto start = std::chrono::high_resolution_clock::now();

    // Hamilton product benchmark
    Quaternion q_acc = q1;
    for (int i = 0; i < iterations; ++i) {
        q_acc *= q2;
    }

    // exp_j benchmark
    Quaternion q_exp(0,0,0,0);
    for (int i = 0; i < iterations; ++i) {
        q_exp += Quaternion::exp_j(0.1);
    }
    (void)q_exp;

    // mul_exp_j benchmark (specialised kernel)
    Quaternion q_mul = q1;
    for (int i = 0; i < iterations; ++i) {
        q_mul = q_mul.mul_exp_j(0.1);
    }

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = end - start;

    std::cout << "C++ Time: " << elapsed.count() << " ms (" << iterations << " ops each)\n";
    std::cout << "Hamilton result:  " << q_acc << "\n";
    std::cout << "mul_exp_j result: " << q_mul << "\n";
    return 0;
}