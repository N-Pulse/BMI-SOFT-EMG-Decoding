// Measure the actual firmware entry point. All timing and I/O stay outside inference.
#include "decoder.h"
#include <algorithm>
#include <chrono>
#include <cstdint>

using Window = std::uint16_t[Decoder::kChannelCount][Decoder::kSamplesPerWindow];
using Logits = std::int32_t[Decoder::kClassCount];

extern "C" int RunTrials(const Window *windows, const std::int32_t *lengths,
                         int trials, Logits *scores, std::int64_t *durations)
{
    if (!Decoder::Init())
        return -1;
    int predictions = 0;
    for (int trial = 0; trial < trials; ++trial)
    {
        Decoder::Reset();
        for (int step = 0; step < lengths[trial]; ++step)
        {
            Decoder::Result result{};
            const auto start = std::chrono::steady_clock::now();
            const auto status = Decoder::Decode(*windows++, result);
            const auto end = std::chrono::steady_clock::now();
            if (step + 1 < static_cast<int>(Decoder::kSequenceLength))
            {
                if (status != Decoder::Status::WarmingUp)
                    return -2;
                continue;
            }
            if (status != Decoder::Status::PredictionReady)
                return -3;
            const auto *logits = Decoder::LastLogits();
            const auto index = std::max_element(logits, logits + Decoder::kClassCount) - logits;
            if (result.class_index != index || result.one_hot_mask != (1U << index))
                return -4;
            std::copy_n(logits, Decoder::kClassCount, scores[predictions]);
            durations[predictions++] =
                std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }
    }
    Decoder::Deinit();
    return predictions;
}
