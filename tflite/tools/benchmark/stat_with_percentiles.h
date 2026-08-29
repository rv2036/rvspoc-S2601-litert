/* Copyright 2026 The LiteRT Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_TOOLS_BENCHMARK_STAT_WITH_PERCENTILES_H_
#define TENSORFLOW_LITE_TOOLS_BENCHMARK_STAT_WITH_PERCENTILES_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <ostream>
#include <vector>

namespace tensorflow {

// Statistics accumulator used by benchmark_model. Keeping the samples allows
// latency percentiles to be reported without making assumptions about their
// distribution. Percentile() uses the nearest-rank definition.
template <typename ValueType>
class StatWithPercentiles {
 public:
  void UpdateStat(ValueType value) {
    samples_.push_back(value);
    sum_ += static_cast<long double>(value);
    squared_sum_ += static_cast<long double>(value) * value;
  }

  void Reset() {
    samples_.clear();
    sum_ = 0;
    squared_sum_ = 0;
  }

  size_t count() const { return samples_.size(); }
  ValueType sum() const { return static_cast<ValueType>(sum_); }
  ValueType first() const { return samples_.empty() ? ValueType{} : samples_[0]; }
  ValueType newest() const {
    return samples_.empty() ? ValueType{} : samples_.back();
  }
  ValueType min() const {
    return samples_.empty()
               ? ValueType{}
               : *std::min_element(samples_.begin(), samples_.end());
  }
  ValueType max() const {
    return samples_.empty()
               ? ValueType{}
               : *std::max_element(samples_.begin(), samples_.end());
  }
  double avg() const {
    return samples_.empty() ? 0.0
                            : static_cast<double>(sum_ / samples_.size());
  }
  double variance() const {
    if (samples_.empty()) return 0.0;
    const long double mean = sum_ / samples_.size();
    const long double result = squared_sum_ / samples_.size() - mean * mean;
    return static_cast<double>(std::max(0.0L, result));
  }
  double std_deviation() const { return std::sqrt(variance()); }

  ValueType Percentile(double percentile) const {
    if (samples_.empty()) return ValueType{};
    std::vector<ValueType> sorted(samples_);
    std::sort(sorted.begin(), sorted.end());
    const double bounded = std::min(100.0, std::max(0.0, percentile));
    const size_t rank = static_cast<size_t>(
        std::ceil((bounded / 100.0) * static_cast<double>(sorted.size())));
    return sorted[rank == 0 ? 0 : rank - 1];
  }
  ValueType percentile(double percentile) const {
    return Percentile(percentile);
  }

  void OutputToStream(std::ostream* stream) const {
    const double mean = avg();
    const ValueType p95 = Percentile(95.0);
    *stream << "count=" << count() << ", first=" << first()
            << ", curr=" << newest() << ", min=" << min()
            << ", max=" << max() << ", avg=" << mean
            << ", std=" << std_deviation()
            << ", p50=" << Percentile(50.0) << ", p95=" << p95
            << ", p95/avg="
            << (mean == 0.0 ? 0.0 : static_cast<double>(p95) / mean);
  }

 private:
  std::vector<ValueType> samples_;
  long double sum_ = 0;
  long double squared_sum_ = 0;
};

}  // namespace tensorflow

#endif  // TENSORFLOW_LITE_TOOLS_BENCHMARK_STAT_WITH_PERCENTILES_H_
