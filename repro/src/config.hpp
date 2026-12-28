// certvec: helpers of the timing programs: text form of an index configuration, median, choice of cores.
// key=value pairs joined by ':'   nlist, rot, nb, head, nib=a,b,...   ("default" changes nothing)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "index.hpp"
#include <sched.h>

namespace cv {

struct Config { BuildOpt o; };

inline std::vector<std::string> split(const std::string& s, char by) {
  std::vector<std::string> r;
  for (size_t a = 0; a <= s.size();) { const size_t b = std::min(s.find(by, a), s.size()); r.push_back(s.substr(a, b - a)); a = b + 1; }
  return r;
}

inline Config parse_config(const std::string& text) {
  Config c;
  if (text == "default") return c;
  for (const std::string& item : split(text, ':')) {
    const size_t q = item.find('=');
    if (q == std::string::npos) throw std::invalid_argument("expected key=value, got " + item);
    const std::string key = item.substr(0, q), val = item.substr(q + 1);
    if (key == "nib") { c.o.nib.clear(); for (const std::string& v : split(val, ',')) c.o.nib.push_back(std::stoi(v)); }
    else if (key == "nlist") c.o.nlist = std::stoi(val);
    else if (key == "rot") c.o.rot = std::stoi(val);
    else if (key == "nb") c.o.nb = std::stoi(val);
    else if (key == "head") c.o.head = std::stoi(val);
    else throw std::invalid_argument("unknown configuration key " + key);
  }
  return c;
}

inline double median(std::vector<double> v) { std::sort(v.begin(), v.end()); const size_t n = v.size(); return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2; }

// Some machines mix fast and slow cores. pin(t) keeps this thread, and the threads it starts from now on, on the cores with the
// highest clock limit if there are at least t of them. pin(0) allows all cores that were allowed at the start. Without clock
// information nothing changes.
inline void pin(int threads) {
  static const cpu_set_t all = [] { cpu_set_t s; CPU_ZERO(&s); (void)sched_getaffinity(0, sizeof s, &s); return s; }();
  cpu_set_t use = all;
  if (threads > 0) {
    long best = 0;
    cpu_set_t top;
    CPU_ZERO(&top);
    for (int c = 0; c < CPU_SETSIZE; ++c) {
      if (!CPU_ISSET(c, &all)) continue;
      std::FILE* f = std::fopen(("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq").c_str(), "r");
      long hz = 0;
      if (f) { if (std::fscanf(f, "%ld", &hz) != 1) hz = 0; std::fclose(f); }
      if (hz > best) { best = hz; CPU_ZERO(&top); }
      if (hz == best && hz > 0) CPU_SET(c, &top);
    }
    if (CPU_COUNT(&top) >= threads) use = top;
  }
  (void)sched_setaffinity(0, sizeof use, &use);
}

}  // namespace cv
