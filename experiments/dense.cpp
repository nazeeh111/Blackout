// Proposal search, never an authority for a claimed gap. Verify the chosen
// matrix and every deletion with experiments/dense.py and verify_extensions.py.
#include <stdio.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
using namespace std;
uint32_t s = 17523418;
int rnd(int k) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s % k;
}
using mat = int[3][3];
int mix(int m, int i) { return (m >> i) & 1 ? -1 : 1; }
int classical(mat& a, int& mx, int& my) {
  int top = -2000;
  for (int x = 0; x < 8; x += 2) {
    int y = 0, score = 0;
    for (int j = 0; j < 3; j++) {
      int t = a[0][j] + mix(x, 1) * a[1][j] + mix(x, 2) * a[2][j];
      if (t < 0) y |= 1 << j;
      score += abs(t);
    }
    if (score > top) {
      top = score;
      mx = x;
      my = y;
    }
  }
  return top;
}
// An unbalanced four-cycle can improve only when the weakest edge
// exceeds the series conductance of the other three. Clear denominators.
bool square(mat& a) {
  for (int i = 0; i < 3; i++)
    for (int h = i + 1; h < 3; h++)
      for (int j = 0; j < 3; j++)
        for (int k = j + 1; k < 3; k++) {
          int x = a[i][j], y = a[i][k], z = a[h][j], w = a[h][k];
          if (x * y * z * w < 0) {
            int b = abs(y * z * w), c = abs(x * z * w), d = abs(x * y * w),
                e = abs(x * y * z);
            if (max(max(b, c), max(d, e)) * 2 < b + c + d + e) return false;
          }
        }
  return true;
}
// With two local settings, the other side can optimize each inner
// product analytically. Reject a gain implied by the endpoint derivative.
bool rect(mat& a) {
  for (int t = 0; t < 2; t++)
    for (int i = 0; i < 3; i++)
      for (int h = i + 1; h < 3; h++) {
        int r = 0, S[3], P[3], A[3], B[3];
        for (int j = 0; j < 3; j++) {
          int u = t ? a[j][i] : a[i][j], v = t ? a[j][h] : a[h][j];
          S[j] = u * v > 0 ? 1 : -1;
          P[j] = u * v;
          A[j] = abs(u);
          B[j] = abs(v);
          r += S[j] * min(A[j], B[j]);
        }
        double q = 0;
        for (int j = 0; j < 3; j++) {
          int den = S[j] * r > 0 ? A[j] + B[j] : abs(A[j] - B[j]);
          if (den == 0 || r == 0) return false;
          q += ((r > 0 ? 1. : -1.) * P[j]) / den;
        }
        if (q < -1e-10) return false;
      }
  return true;
}
// Test for a negative direction in the grounded signed Laplacian.
bool openQ(mat& a, int x, int y) {
  double L[6][6] = {};
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {
      int w = a[i][j] * mix(x, i) * mix(y, j);
      L[i][i] += w;
      L[j + 3][j + 3] += w;
      L[i][j + 3] = -w;
    }
  for (int k = 0; k < 5; k++) {
    double u = L[k][k];
    if (u < -1e-8) return true;
    if (u < 1e-8) {
      for (int j = k + 1; j < 5; j++)
        if (fabs(L[k][j]) > 1e-8) return true;
      continue;
    }
    for (int i = k + 1; i < 5; i++)
      for (int j = i; j < 5; j++) L[i][j] -= L[k][i] * L[k][j] / u;
  }
  return false;
}
// A cheap single-restart ranking heuristic over physical spin angles.
double val(mat& a, int C, int W) {
  double v[3] = {2.3, -.91, .4}, u[3] = {};
  for (int p = 0; p < 55; p++)
    for (int t = 0; t < 2; t++)
      for (int i = 0; i < 3; i++) {
        double x = 0, y = 0;
        for (int j = 0; j < 3; j++) {
          double theta = t ? u[j] : v[j];
          int w = t ? a[j][i] : a[i][j];
          x += w * cos(theta);
          y += w * sin(theta);
        }
        if (t)
          v[i] = atan2(y, x);
        else
          u[i] = atan2(y, x);
      }
  double s = 0;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) s += cos(u[i] - v[j]) * a[i][j];
  return .5 * (s - C) / W;
}
void show(mat& a, const char* kind, int p, double val) {
  printf("%s %i %.13f ", kind, p, val);
  for (auto& r : a)
    for (int v : r) printf("%i,", v);
  puts("");
  fflush(stdout);
}

// The fast floating tests only propose candidates. Every claim is recertified
// by exact rational arithmetic outside this program.
#include <array>
#include <set>
#include <tuple>
#include <vector>
using Genome = std::array<int, 9>;
using Candidate = std::pair<double, Genome>;
std::set<Candidate> leaders;
int feasible = 0;
double record = 0;
void evaluate(Genome v, int step) {
  mat a;
  int W = 0;
  for (int k = 0; k < 9; k++) {
    if (v[k] == 0 || abs(v[k]) > 99) return;
    W += abs(v[k]);
    a[k / 3][k % 3] = v[k];
  }
  int x, y, X, Y, c = classical(a, x, y);
  a[0][0] *= -1;
  int d = classical(a, X, Y);
  if (c != d || !square(a) || !rect(a)) return;
  bool b = openQ(a, X, Y);
  a[0][0] *= -1;
  if (!square(a) || !rect(a) || b == openQ(a, x, y)) return;
  feasible++;
  if (b) {
    a[0][0] *= -1;
    v[0] *= -1;
  }
  const double delta = val(a, c, W);
  if (delta <= 0) return;
  if (delta > record) {
    record = delta;
    show(a, "best", step, delta);
  }
  leaders.insert({delta, v});
  if (leaders.size() > 96) leaders.erase(leaders.begin());
}
int main() {
  constexpr int pool[] = {1,  1,  2,  2,  3,  4,  5,  6,  8,  9,  10,
                          11, 12, 14, 16, 18, 22, 25, 32, 40, 48, 64};
  for (int p = 0; p < 6000000; p++) {
    Genome v;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) {
        int w = pool[rnd(22)];
        v[3 * i + j] = w * ((i && j && rnd(2)) ? -1 : 1);
      }
    evaluate(v, p);
  }
  if (leaders.empty()) return 2;
  printf("proposal filter passed %i\n", feasible);
  for (int step = 1; step < 401; step++) {
    vector<Candidate> choices(leaders.begin(), leaders.end());
    for (int p = 0; p < 1400; p++) {
      Genome v = choices[rnd(choices.size())].second;
      if (rnd(40) == 0) {
        int scale = rnd(5) + 2;
        for (auto& x : v) x *= scale;
      }
      int r = rnd(10), size = r < 5 ? 1 : r < 8 ? 2 : r < 9 ? 4 : 7;
      int delta = rnd(3) ? 1 + rnd(4) : 1 + rnd(20);
      for (int j = 0; j < size; j++) {
        int k = rnd(9);
        if (!rnd(8))
          v[k] = (v[k] < 0 ? -1 : 1) * (1 + rnd(16));
        else
          v[k] += delta * (rnd(2) ? 1 : -1);
      }
      evaluate(v, -step);
    }
  }
  printf("feasible visits %d\n", feasible);
  return 0;
}
