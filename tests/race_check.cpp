// Is ThreadSanitizer able to see the threads of OpenMP here? (chapter 7.1)
// Archer, a part of Clang's OpenMP runtime, tells the sanitizer where threads wait.
// Without it correct loops are reported too.
//   race_check ok     a correct parallel loop, a sum, and memory used again: no report
//   race_check race   every thread adds to one variable: has to be reported
// Without this, a job that sees nothing would look like one that finds nothing.

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const bool race = argc > 1 && std::strcmp(argv[1], "race") == 0;
    const int n = 100000;
    long long sum = 0;
    for (int round = 0; round < 20; ++round) {
        std::vector<int> v(static_cast<size_t>(n));
        int* p = v.data();
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) p[i] = i % 7;
        if (race) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i) sum += p[i];
        } else {
#pragma omp parallel for schedule(dynamic, 100) reduction(+ : sum)
            for (int i = 0; i < n; ++i) sum += p[i];
        }
    }
    std::printf("sum %lld\n", sum);
    return 0;
}
