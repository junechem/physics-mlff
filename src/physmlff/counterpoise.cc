// Loops of counterpoise.py over grid points: potentials of Gaussian fitting functions, exchange, and force terms.
//
// The potential of a contracted Gaussian r^l Y_lm(r) sum_p c_p exp(-a_p r^2) is Y_lm r^l R(r) with
//     R(r) = sum_p c_p (2 pi / a_p) sqrt(t) t^l F_l(t a_p r^2),
// where F_l is the Boys function, t = 1 for the operator 1/r and t = w^2 / (w^2 + a_p) for erf(w r)/r.
// Arrays are stored as [function][point] unless stated otherwise.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace {

constexpr int ORDERS = 13;       // l up to 8, plus four orders for the Taylor expansion
constexpr double SPACING = 0.01;
constexpr double X_MAX = 40.0;
constexpr int NODES = 4001;

void boys_exact(double x, double* f, int m) {
    const double e = std::exp(-x);
    if (x > X_MAX - 1e-9) {
        f[0] = 0.5 * std::sqrt(M_PI / x);
        for (int l = 0; l < m; l++) f[l + 1] = ((2 * l + 1) * f[l] - e) / (2 * x);
        return;
    }
    double term = 1.0 / (2 * m + 1), sum = term;
    for (int k = 1; k < 400 && term > 1e-17 * sum; k++) {
        term *= 2 * x / (2 * m + 2 * k + 1);
        sum += term;
    }
    f[m] = e * sum;
    for (int l = m; l > 0; l--) f[l - 1] = (2 * x * f[l] + e) / (2 * l - 1);
}

const std::vector<double>& boys_table() {
    static const std::vector<double> table = [] {
        std::vector<double> t(size_t(NODES) * ORDERS);
        for (int i = 0; i < NODES; i++) boys_exact(i * SPACING, &t[size_t(i) * ORDERS], ORDERS - 1);
        return t;
    }();
    return table;
}

inline double boys(const double* table, int l, double x) {
    if (x >= X_MAX - SPACING) {
        const double e = std::exp(-x);
        double f = 0.5 * std::sqrt(M_PI / x);
        for (int k = 0; k < l; k++) f = ((2 * k + 1) * f - e) / (2 * x);
        return f;
    }
    const int i = int(x / SPACING + 0.5);
    const double d = i * SPACING - x;
    const double* t = table + size_t(i) * ORDERS + l;
    return t[0] + d * (t[1] + d * (0.5 * t[2] + d * (t[3] / 6 + d * t[4] / 24)));
}

}  // namespace

extern "C" {

// R(r) of every shell on every point, or (dR/dr)/r if derivative is 1. omega = 0 stands for the operator 1/r.
void radial(int derivative, int n_shells, const int* l, const int* start, const double* exponent,
            const double* coefficient, const double* center, double omega, int n_points, const double* point,
            double* out) {
    const double* table = boys_table().data();
#pragma omp parallel for schedule(dynamic, 4)
    for (int s = 0; s < n_shells; s++) {
        double* o = out + size_t(s) * n_points;
        std::fill(o, o + n_points, 0.0);
        for (int p = start[s]; p < start[s + 1]; p++) {
            const double a = exponent[p];
            const double t = omega > 0 ? omega * omega / (omega * omega + a) : 1.0;
            double factor = coefficient[p] * 2 * M_PI / a * std::sqrt(t) * std::pow(t, l[s]);
            if (derivative) factor *= -2 * t * a;
            for (int g = 0; g < n_points; g++) {
                const double x = point[3 * g] - center[3 * s];
                const double y = point[3 * g + 1] - center[3 * s + 1];
                const double z = point[3 * g + 2] - center[3 * s + 2];
                o[g] += factor * boys(table, l[s] + derivative, t * a * (x * x + y * y + z * z));
            }
        }
    }
}

// Potentials for 1/r (coulomb) and for full/r + longrange erf(w r)/r (exchange), and sum_g coulomb * density.
void fitting_potentials(int n_points, int n, const int* angular, const int* shell, const double* harmonic,
                        const double* r_full, const double* r_long, double full, double longrange,
                        const double* density, float* coulomb, float* exchange, double* projection) {
#pragma omp parallel for schedule(static)
    for (int f = 0; f < n; f++) {
        const double* s = harmonic + size_t(angular[f]) * n_points;
        const double* c = r_full + size_t(shell[f]) * n_points;
        const double* e = r_long + size_t(shell[f]) * n_points;
        float* vc = coulomb + size_t(f) * n_points;
        float* vk = exchange + size_t(f) * n_points;
        double sum = 0;
        for (int g = 0; g < n_points; g++) {
            const double v = s[g] * c[g];
            sum += v * density[g];
            vc[g] = float(v);
            vk[g] = float(full * v + longrange * s[g] * e[g]);
        }
        projection[f] = sum;
    }
}

// Coulomb potential of the density sum_f weight_f f(r), added to out[point].
void coulomb_potential(int n_points, int n, const int* angular, const int* shell, const double* harmonic,
                       const double* r_full, const double* weight, double* out) {
#pragma omp parallel
    {
        std::vector<double> sum(n_points, 0.0);
#pragma omp for schedule(static)
        for (int f = 0; f < n; f++) {
            const double* s = harmonic + size_t(angular[f]) * n_points;
            const double* c = r_full + size_t(shell[f]) * n_points;
            for (int g = 0; g < n_points; g++) sum[g] += weight[f] * s[g] * c[g];
        }
#pragma omp critical
        for (int g = 0; g < n_points; g++) out[g] += sum[g];
    }
}

// weight * psi_i * psi_j for all pairs i <= j; psi[point][orbital].
void orbital_pairs(int n_points, int n, const double* weight, const double* psi, float* out) {
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < n; i++) {
        size_t pair = size_t(i) * n - size_t(i) * (i - 1) / 2;
        for (int j = i; j < n; j++, pair++) {
            float* o = out + pair * n_points;
            for (int g = 0; g < n_points; g++) o[g] = float(weight[g] * psi[size_t(g) * n + i] * psi[size_t(g) * n + j]);
        }
    }
}

// out[point][i] -= sum_j v_ij psi_j, with v given for the pairs i <= j.
void subtract_exchange(int n_points, int n, const float* v, const double* psi, double* out) {
    constexpr int CHUNK = 64;
#pragma omp parallel for schedule(static)
    for (int first = 0; first < n_points; first += CHUNK) {
        const int last = std::min(n_points, first + CHUNK);
        size_t pair = 0;
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++, pair++) {
                const float* q = v + pair * n_points;
                for (int g = first; g < last; g++) {
                    const size_t row = size_t(g) * n;
                    out[row + i] -= q[g] * psi[row + j];
                    if (i != j) out[row + j] -= q[g] * psi[row + i];
                }
            }
        }
    }
}

// out[f][xyz] = sum_g [(w_f n(g) - w0_f n0(g)) grad V_f + u_f(g) grad X_f], with V the Coulomb and X the exchange
// potential. harmonic[4][angular][point]: value and gradient; r[angular][xyz][point]; d_*: (dR/dr)/r.
void fitting_gradient(int n_points, int n, int n_angular, const int* angular, const int* shell,
                      const double* harmonic, const double* r, const double* r_full, const double* r_long,
                      const double* d_full, const double* d_long, double full, double longrange,
                      const double* weight, const double* density, const double* weight0, const double* density0,
                      const float* u, double* out) {
    const size_t stride = size_t(n_angular) * n_points;
#pragma omp parallel for schedule(static)
    for (int f = 0; f < n; f++) {
        const size_t a = size_t(angular[f]) * n_points, s = size_t(shell[f]) * n_points;
        const double* rr = r + 3 * a;
        double x = 0, y = 0, z = 0;
        for (int g = 0; g < n_points; g++) {
            const double k = u[size_t(f) * n_points + g];
            const double c = weight[f] * density[g] - weight0[f] * density0[g] + full * k;
            const double value = c * r_full[s + g] + longrange * k * r_long[s + g];
            const double slope = (c * d_full[s + g] + longrange * k * d_long[s + g]) * harmonic[a + g];
            x += value * harmonic[stride + a + g] + slope * rr[g];
            y += value * harmonic[2 * stride + a + g] + slope * rr[n_points + g];
            z += value * harmonic[3 * stride + a + g] + slope * rr[2 * n_points + g];
        }
        out[3 * f] = x;
        out[3 * f + 1] = y;
        out[3 * f + 2] = z;
    }
}

}  // extern "C"
