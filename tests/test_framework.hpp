#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace test_fw {

struct TestCase {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back(TestCase{name, std::move(fn)});
    }
};

struct AssertionFailure : public std::runtime_error {
    explicit AssertionFailure(const std::string& msg) : std::runtime_error(msg) {}
};

#define TEST_CASE(name)                                                       \
    static void test_fn_##name();                                             \
    static ::test_fw::Registrar test_reg_##name(#name, test_fn_##name);       \
    static void test_fn_##name()

#define ASSERT_TRUE(cond)                                                     \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::ostringstream oss;                                           \
            oss << __FILE__ << ":" << __LINE__ << " ASSERT_TRUE(" #cond ") failed"; \
            throw ::test_fw::AssertionFailure(oss.str());                     \
        }                                                                     \
    } while (0)

#define ASSERT_EQ(a, b)                                                       \
    do {                                                                      \
        auto _va = (a);                                                       \
        auto _vb = (b);                                                       \
        if (!(_va == _vb)) {                                                  \
            std::ostringstream oss;                                           \
            oss << __FILE__ << ":" << __LINE__ << " ASSERT_EQ(" #a ", " #b ") failed: " \
                << _va << " != " << _vb;                                      \
            throw ::test_fw::AssertionFailure(oss.str());                     \
        }                                                                     \
    } while (0)

#define ASSERT_NEAR(a, b, tol)                                                \
    do {                                                                      \
        double _va = static_cast<double>(a);                                  \
        double _vb = static_cast<double>(b);                                  \
        if (std::isnan(_va) || std::isnan(_vb) || std::fabs(_va - _vb) > (tol)) { \
            std::ostringstream oss;                                           \
            oss << __FILE__ << ":" << __LINE__ << " ASSERT_NEAR(" #a ", " #b ") failed: " \
                << _va << " vs " << _vb << " (tol=" << (tol) << ")";          \
            throw ::test_fw::AssertionFailure(oss.str());                     \
        }                                                                     \
    } while (0)

inline int run_all(const char* suite_name) {
    int passed = 0;
    int failed = 0;
    std::printf("=== Running %s (%zu tests) ===\n", suite_name, registry().size());
    for (const auto& tc : registry()) {
        try {
            tc.fn();
            std::printf("  [PASS] %s\n", tc.name.c_str());
            passed++;
        } catch (const std::exception& e) {
            std::printf("  [FAIL] %s: %s\n", tc.name.c_str(), e.what());
            failed++;
        }
    }
    std::printf("=== %s Summary: %d/%d passed ===\n", suite_name, passed, passed + failed);
    return failed == 0 ? 0 : 1;
}

} // namespace test_fw
