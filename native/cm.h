// Integer bitwise context-mixing stage that sits on top of the network's byte
// distribution. Predictor::probability() turns the network's float sum tree into
// 16-bit bit probabilities (one noinline copy shared by encoder and decoder);
// everything after that is integer arithmetic with embedded tables. No libm calls.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "cm_tables.h"

namespace cm {

// Stretch units (1/256 nat) -> P(1) in [1, 65535].
inline int squash(int stretched) {
    stretched = std::clamp(stretched, -kStretchLimit, kStretchLimit);
    return kSquash[stretched + kStretchLimit];
}

// P(1) in [0, 65535] -> stretch units.
inline int stretch(int probability) {
    return kStretch[probability];
}

inline std::uint32_t hash32(std::uint32_t first, std::uint32_t second) {
    std::uint32_t hash = first * 0x9E3779B1u ^ (second + 0x7F4A7C15u) * 0x85EBCA77u;
    hash ^= hash >> 15;
    hash *= 0xC2B2AE3Du;
    hash ^= hash >> 13;
    return hash;
}

// Adaptive bit probability with count-based rate 1/(count + 0.5), count capped at
// kCounterLimit, plus the last up-to-7 bits seen in this slot.
struct Counter {
    std::uint16_t probability = 32768;
    std::uint8_t count = 0;
    std::uint8_t history = 1;  // bit history behind a leading-1 marker
};

constexpr int kCounterLimit = 255;

struct Reciprocals {
    std::array<std::int32_t, kCounterLimit + 1> value{};

    constexpr Reciprocals() {
        for (int count = 0; count <= kCounterLimit; ++count) {
            value[count] = (2 * 65536) / (2 * count + 1);
        }
    }
};

inline constexpr Reciprocals kReciprocals{};

inline void update_history(Counter& counter, int bit) {
    const int length = 31 - __builtin_clz(static_cast<unsigned>(counter.history));
    const int bits = counter.history & ((1 << length) - 1);
    if (length < 7) {
        counter.history = static_cast<std::uint8_t>((1 << (length + 1)) | (bits << 1) | bit);
    } else {
        counter.history = static_cast<std::uint8_t>(128 | (((bits << 1) | bit) & 127));
    }
}

inline void update_counter(Counter& counter, int bit) {
    if (counter.count < kCounterLimit) {
        ++counter.count;
    }
    const int target = bit ? 65535 : 1;
    const std::int64_t difference = target - counter.probability;
    const int step = static_cast<int>((difference * kReciprocals.value[counter.count]) >> 16);
    counter.probability =
        static_cast<std::uint16_t>(std::clamp(counter.probability + step, 1, 65535));
}

// Hashed table of 2^bits counters.
struct CounterTable {
    std::vector<Counter> slots;
    std::uint32_t mask;

    explicit CounterTable(int bits)
        : slots(std::size_t{1} << bits), mask((1u << bits) - 1) {}

    Counter& at(std::uint32_t hash) {
        return slots[hash & mask];
    }
};

// Gated linear mixer: one weight set per selector value, weights in Q16, inputs in
// stretch units, constant learning rate.
template <int kInputCount>
struct Mixer {
    std::vector<std::int32_t> weights;
    int set_count;
    int learning_rate;  // rate * 2^24
    int selected = 0;
    int probability = 32768;

    Mixer(int sets, int rate)
        : weights(static_cast<std::size_t>(sets) * kInputCount, 0),
          set_count(sets),
          learning_rate(rate) {}

    // Returns the mixed prediction in stretch units.
    int mix(const std::int32_t* inputs, int selector) {
        selected = selector;
        const std::int32_t* set = &weights[static_cast<std::size_t>(selected) * kInputCount];
        std::int64_t dot = 0;
        for (int index = 0; index < kInputCount; ++index) {
            dot += static_cast<std::int64_t>(set[index]) * inputs[index];
        }
        const int stretched = static_cast<int>(
            std::clamp<std::int64_t>(dot >> 16, -kStretchLimit, kStretchLimit)
        );
        probability = squash(stretched);
        return stretched;
    }

    void update(const std::int32_t* inputs, int bit) {
        const std::int64_t error = (static_cast<std::int64_t>(bit) << 16) - probability;  // Q16
        std::int32_t* set = &weights[static_cast<std::size_t>(selected) * kInputCount];
        // dw (Q16) = rate * error/65536 * input/256 * 65536 = rate * error * input / 256.
        // The clamp keeps weights far from int32 overflow (|w| <= 256.0 in Q16).
        for (int index = 0; index < kInputCount; ++index) {
            const std::int64_t updated =
                set[index] + ((error * inputs[index] * learning_rate) >> 32);
            set[index] = static_cast<std::int32_t>(
                std::clamp<std::int64_t>(updated, -(1 << 24), 1 << 24)
            );
        }
    }
};

// Secondary estimation: 33-bucket interpolation over stretch(p) per context, Q16
// entries. Buckets are 0.5 nat (128 stretch units) wide.
struct AdaptiveProbabilityMap {
    static constexpr int kBuckets = 33;
    std::vector<std::int32_t> entries;
    int rate;  // rate * 2^16
    int index = 0;
    int lower_weight = 0;

    AdaptiveProbabilityMap(int contexts, int rate_q16)
        : entries(static_cast<std::size_t>(contexts) * kBuckets), rate(rate_q16) {
        for (int context = 0; context < contexts; ++context) {
            for (int bucket = 0; bucket < kBuckets; ++bucket) {
                const std::size_t entry = static_cast<std::size_t>(context) * kBuckets + bucket;
                entries[entry] = squash((bucket - 16) * 128);
            }
        }
    }

    int refine(int stretched, int context) {
        const int position = std::clamp(stretched + 16 * 128, 0, 32 * 128 - 1);
        lower_weight = 128 - (position & 127);
        index = context * kBuckets + (position >> 7);
        const int upper_weight = 128 - lower_weight;
        const int probability =
            (entries[index] * lower_weight + entries[index + 1] * upper_weight) >> 7;
        return std::clamp(probability, 1, 65535);
    }

    void update(int bit) {
        const int target = bit ? 65535 : 0;
        const std::int64_t lower_error = target - entries[index];
        const std::int64_t upper_error = target - entries[index + 1];
        entries[index] += static_cast<int>((lower_error * rate * lower_weight) >> 23);
        entries[index + 1] += static_cast<int>((upper_error * rate * (128 - lower_weight)) >> 23);
    }
};

// Match model over the whole lane seen so far: a hashed index of the last
// `min_length` bytes points at the byte that followed them last time.
struct MatchModel {
    int min_length;
    int index_bits;
    std::vector<std::int32_t> index;
    std::int32_t pointer = -1;  // position of the predicted byte, or -1
    int length = 0;

    MatchModel(int minimum_length, int bits)
        : min_length(minimum_length), index_bits(bits), index(std::size_t{1} << bits, -1) {}

    int expected_byte(const std::uint8_t* data) const {
        return pointer >= 0 ? data[pointer] : -1;
    }

    void update(const std::uint8_t* data, std::int32_t position) {
        const std::uint8_t byte = data[position];
        if (pointer >= 0) {
            if (data[pointer] == byte) {
                ++pointer;
                ++length;
            } else {
                pointer = -1;
                length = 0;
            }
        }
        if (position + 1 < min_length) {
            return;
        }
        std::uint32_t hash = 0;
        for (int back = 0; back < min_length; ++back) {
            hash = hash32(hash, data[position - back]);
        }
        hash &= (1u << index_bits) - 1;
        if (pointer < 0 && index[hash] >= 0) {
            const std::int32_t candidate = index[hash];
            int verified = 0;
            while (verified < 400 && candidate - 1 - verified >= 0
                   && data[candidate - 1 - verified] == data[position - verified]) {
                ++verified;
            }
            if (verified >= min_length) {
                pointer = candidate;
                length = verified;
            }
        }
        index[hash] = position + 1;
    }

    // Match length quantised to 0..31.
    int length_bucket() const {
        if (length == 0) {
            return 0;
        }
        if (length < 16) {
            return length;
        }
        if (length < 32) {
            return 16 + (length - 16) / 4;
        }
        if (length < 64) {
            return 20 + (length - 32) / 8;
        }
        return std::min(24 + (length - 64) / 32, 31);
    }
};

// Binary arithmetic coder (carryless, 32-bit range), P(1) as 16 bits.
struct Encoder {
    std::uint32_t low = 0;
    std::uint32_t high = 0xFFFFFFFFu;
    std::vector<std::uint8_t> out;

    void encode(int bit, int probability) {
        const std::uint32_t middle = low + static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(high - low) * probability) >> 16
        );
        if (bit) {
            high = middle;
        } else {
            low = middle + 1;
        }
        while (((low ^ high) & 0xFF000000u) == 0) {
            out.push_back(static_cast<std::uint8_t>(high >> 24));
            low <<= 8;
            high = (high << 8) | 255;
        }
    }

    std::vector<std::uint8_t> finish() {
        for (int index = 0; index < 4; ++index) {
            out.push_back(static_cast<std::uint8_t>(low >> 24));
            low <<= 8;
        }
        return std::move(out);
    }
};

struct Decoder {
    std::uint32_t low = 0;
    std::uint32_t high = 0xFFFFFFFFu;
    std::uint32_t code = 0;
    const std::uint8_t* next_byte;
    const std::uint8_t* end;

    Decoder(const std::uint8_t* payload, std::size_t payload_bytes)
        : next_byte(payload), end(payload + payload_bytes) {
        for (int index = 0; index < 4; ++index) {
            code = (code << 8) | read_byte();
        }
    }

    // Past the end of the payload the coder reads zeros.
    int read_byte() {
        return next_byte < end ? *next_byte++ : 0;
    }

    int decode(int probability) {
        const std::uint32_t middle = low + static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(high - low) * probability) >> 16
        );
        const int bit = code <= middle;
        if (bit) {
            high = middle;
        } else {
            low = middle + 1;
        }
        while (((low ^ high) & 0xFF000000u) == 0) {
            low <<= 8;
            high = (high << 8) | 255;
            code = (code << 8) | read_byte();
        }
        return bit;
    }
};

// The predictor. Per byte: set_network(tree) with the network's 511-node
// probability-sum tree (float, node k has children 2k and 2k+1, leaves 256..511),
// then for each of the 8 bits: probability() -> code the bit -> update(bit); then
// end_byte().
class Predictor {
  public:
    static constexpr int kOrders = 6;                  // orders 1..6
    static constexpr int kContexts = kOrders + 3;      // + word, sparse, word pair
    // bias, view 1 (2), view 2 (2), contexts (3 each), order 0, match models (2 each)
    static constexpr int kInputs = 1 + 2 + 2 + 3 * kContexts + 1 + 4;
    static constexpr int kMixers = 4;

    explicit Predictor(int table_bits)
        : order0_(8),
          short_match_(5, table_bits),
          long_match_(12, table_bits),
          short_match_counters_(6),
          long_match_counters_(6),
          mixers_{
              Mixer<kInputs>(256 * 4, kLearningRate),
              Mixer<kInputs>(2048, kLearningRate),
              Mixer<kInputs>(256 * 16, kLearningRate),
              Mixer<kInputs>(1024, kLearningRate),
          },
          apm_partial_(256, kApmRate),
          apm_order1_(65536, kApmRate),
          apm_match_(256 * 32, kApmRate),
          apm_order2_(65536, kApmRate) {
        for (int context = 0; context < kContexts; ++context) {
            context_counters_.emplace_back(table_bits);
            history_counters_.emplace_back(8);
        }
        // Every mixer starts as "trust the network": weight 1.0 on view 1's stretch.
        for (auto& mixer : mixers_) {
            for (int set = 0; set < mixer.set_count; ++set) {
                mixer.weights[static_cast<std::size_t>(set) * kInputs + 1] = 65536;
            }
        }
    }

    void set_data(const std::uint8_t* data) {
        data_ = data;
    }

    // tree: float probability sums; the caller guarantees positive leaves.
    void set_network(
        const float* tree,
        int argmax,
        float max_probability,
        const float* second_tree = nullptr
    ) {
        tree_ = tree;
        second_tree_ = second_tree;
        argmax_ = argmax;
        confidence_bucket_ = max_probability < 0.3f ? 0
            : max_probability < 0.5f ? 1
            : max_probability < 0.7f ? 2
            : max_probability < 0.85f ? 3
            : max_probability < 0.95f ? 4
            : max_probability < 0.99f ? 5
            : 6;
        partial_ = 1;
        bit_position_ = 7;
        short_expected_ = short_match_.expected_byte(data_);
        long_expected_ = long_match_.expected_byte(data_);
        short_length_bucket_ = short_match_.length_bucket();
        long_length_bucket_ = long_match_.length_bucket();
        int context = 0;
        for (int order = 1; order <= kOrders; ++order) {
            const std::uint64_t value = history_ & ((1ull << (8 * order)) - 1);
            const std::uint32_t low = static_cast<std::uint32_t>(value);
            const std::uint32_t high = static_cast<std::uint32_t>(value >> 32);
            context_hashes_[context++] = hash32(hash32(low, high), 100 + order);
        }
        context_hashes_[context++] = hash32(word_, 0xABC);
        const std::uint32_t sparse = static_cast<std::uint32_t>(history_ & 0xFF00FF00u);
        context_hashes_[context++] = hash32(sparse, 0x51);
        context_hashes_[context++] = hash32(hash32(word_, previous_word_), 0x77);
    }

    // P(next bit = 1) in [1, 65535]. noinline: the float network probabilities
    // computed here must come from one compiled copy shared by encoder and decoder.
    [[gnu::noinline]] int probability() {
        const int bit_position = bit_position_;
        const int partial = partial_;
        int input = 0;
        inputs_[input++] = 77;  // bias (0.3 nat)
        add_network_inputs(tree_, partial, input);
        if (second_tree_ != nullptr) {
            add_network_inputs(second_tree_, partial, input);
        } else {
            inputs_[input++] = 0;
            inputs_[input++] = 0;
        }
        int confident = 0;
        for (int context = 0; context < kContexts; ++context) {
            const std::uint32_t slot = hash32(context_hashes_[context], partial);
            Counter& counter = context_counters_[context].at(slot);
            used_counters_[context] = &counter;
            if (counter.count != 0) {
                ++confident;
                inputs_[input++] = stretch(counter.probability);
                inputs_[input++] = (counter.probability - 32768) >> 7;
            } else {
                inputs_[input++] = 0;
                inputs_[input++] = 0;
            }
            Counter& history_counter = history_counters_[context].at(counter.history);
            used_history_counters_[context] = &history_counter;
            inputs_[input++] = stretch(history_counter.probability);
        }
        order0_counter_ = &order0_.at(partial);
        inputs_[input++] = stretch(order0_counter_->probability);
        short_match_counter_ = add_match_inputs(
            short_expected_, short_length_bucket_, short_match_counters_,
            bit_position, partial, input
        );
        long_match_counter_ = add_match_inputs(
            long_expected_, long_length_bucket_, long_match_counters_,
            bit_position, partial, input
        );
        const int match_state = short_match_counter_ == nullptr ? 0
            : short_length_bucket_ < 8 ? 1
            : short_length_bucket_ < 16 ? 2
            : 3;
        const int network_agrees = ((argmax_ + 256) >> (bit_position + 1)) == partial ? 1 : 0;
        const int both_match =
            short_match_counter_ != nullptr && long_match_counter_ != nullptr ? 1 : 0;
        const int selectors[kMixers] = {
            partial + 256 * match_state,
            static_cast<int>((history_ & 0xFF) * 8 + (7 - bit_position)),
            partial + 256 * confidence_bucket_ + 256 * 8 * network_agrees,
            std::min(confident, 15) * 64 + std::min(short_length_bucket_, 31) * 2 + both_match,
        };
        int sum = 0;
        for (int mixer = 0; mixer < kMixers; ++mixer) {
            sum += mixers_[mixer].mix(inputs_.data(), selectors[mixer]);
        }
        const int mixed = sum / kMixers;
        const int order1_context = static_cast<int>((history_ & 0xFF) << 8 | partial);
        const int match_context = partial * 32 + std::min(short_length_bucket_, 31);
        const std::uint32_t last_two = static_cast<std::uint32_t>(history_ & 0xFFFF);
        const int order2_context = static_cast<int>(hash32(last_two, partial) & 0xFFFF);
        const int refined_partial = stretch(apm_partial_.refine(mixed, partial));
        const int refined_order1 = stretch(apm_order1_.refine(mixed, order1_context));
        const int refined_match = stretch(apm_match_.refine(mixed, match_context));
        const int refined_order2 = stretch(apm_order2_.refine(mixed, order2_context));
        const int average = (2 * mixed + refined_partial + 2 * refined_order1
                             + refined_match + 2 * refined_order2) / 8;
        return std::clamp(squash(average), 1, 65535);
    }

    void update(int bit) {
        for (auto& mixer : mixers_) {
            mixer.update(inputs_.data(), bit);
        }
        apm_partial_.update(bit);
        apm_order1_.update(bit);
        apm_match_.update(bit);
        apm_order2_.update(bit);
        for (int context = 0; context < kContexts; ++context) {
            update_counter(*used_history_counters_[context], bit);
            update_counter(*used_counters_[context], bit);
            update_history(*used_counters_[context], bit);
        }
        update_counter(*order0_counter_, bit);
        if (short_match_counter_ != nullptr) {
            update_counter(*short_match_counter_, bit);
        }
        if (long_match_counter_ != nullptr) {
            update_counter(*long_match_counter_, bit);
        }
        partial_ = partial_ * 2 + bit;
        --bit_position_;
    }

    // After the 8th bit: `data` must hold the byte at `position`.
    void end_byte(const std::uint8_t* data, std::int32_t position) {
        const std::uint8_t byte = data[position];
        history_ = history_ << 8 | byte;
        const bool letter = (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z');
        if (letter) {
            word_ = hash32(word_, byte | 32);
        } else if (word_ != 0) {
            previous_word_ = word_;
            word_ = 0;
        }
        short_match_.update(data, position);
        long_match_.update(data, position);
    }

  private:
    static constexpr int kLearningRate = 167772;  // 0.01 * 2^24 (see Mixer::update)
    static constexpr int kApmRate = 655;          // 0.01 * 2^16

    // Network bit probability for this partial byte, as stretch and a signed square.
    void add_network_inputs(const float* tree, int partial, int& input) {
        const float one = tree[2 * partial + 1];
        const float total = tree[partial];
        const int probability = std::clamp(static_cast<int>(one / total * 65536.0f), 1, 65535);
        const int stretched = stretch(probability);
        inputs_[input++] = stretched;
        const int signed_square = (stretched * std::abs(stretched)) / 2560;
        inputs_[input++] = std::clamp(signed_square, -kStretchLimit, kStretchLimit);
    }

    // Inputs from one match model while its predicted byte still agrees with the
    // bits coded so far; returns the counter to update, or nullptr.
    Counter* add_match_inputs(int expected, int length_bucket, CounterTable& counters,
                              int bit_position, int partial, int& input) {
        if (expected < 0 || ((expected + 256) >> (bit_position + 1)) != partial) {
            inputs_[input++] = 0;
            inputs_[input++] = 0;
            return nullptr;
        }
        const int expected_bit = (expected >> bit_position) & 1;
        Counter* counter = &counters.at(length_bucket * 2 + expected_bit);
        inputs_[input++] = stretch(counter->probability);
        inputs_[input++] = expected_bit ? 256 : -256;
        return counter;
    }

    std::vector<CounterTable> context_counters_;
    std::vector<CounterTable> history_counters_;  // indexed by each context slot's bit history
    CounterTable order0_;
    MatchModel short_match_;
    MatchModel long_match_;
    CounterTable short_match_counters_;
    CounterTable long_match_counters_;
    std::array<Mixer<kInputs>, kMixers> mixers_;
    AdaptiveProbabilityMap apm_partial_;
    AdaptiveProbabilityMap apm_order1_;
    AdaptiveProbabilityMap apm_match_;
    AdaptiveProbabilityMap apm_order2_;

    std::array<std::int32_t, kInputs> inputs_{};
    std::array<std::uint32_t, kContexts> context_hashes_{};
    std::array<Counter*, kContexts> used_counters_{};
    std::array<Counter*, kContexts> used_history_counters_{};
    Counter* order0_counter_ = nullptr;
    Counter* short_match_counter_ = nullptr;
    Counter* long_match_counter_ = nullptr;

    const float* tree_ = nullptr;
    const float* second_tree_ = nullptr;
    const std::uint8_t* data_ = nullptr;
    int argmax_ = 0;
    int confidence_bucket_ = 0;
    int partial_ = 1;       // bits of the current byte so far, behind a leading 1
    int bit_position_ = 7;  // 7 = most significant bit
    int short_expected_ = -1;
    int long_expected_ = -1;
    int short_length_bucket_ = 0;
    int long_length_bucket_ = 0;
    std::uint64_t history_ = 0;  // last 8 bytes
    std::uint32_t word_ = 0;
    std::uint32_t previous_word_ = 0;
};

}  // namespace cm
