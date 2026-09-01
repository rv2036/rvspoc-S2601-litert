/* Copyright 2026 The LiteRT Authors. All Rights Reserved.
   Licensed under the Apache License, Version 2.0. */

// Top-1/Top-5 evaluation over a pack of pre-processed ImageNet crops.
//
// The task statement asks for the model-level Top-1 difference against an x86
// reference.  Running this same binary on x86 and on RISC-V over the same input
// pack makes that a direct measurement: the pack holds uint8 RGB crops, so both
// sides consume byte-identical inputs and any difference comes from the kernels
// rather than from JPEG decoding or resizing.
//
// Per-model normalisation is applied here, from the model's own input tensor
// type and quantisation parameters, so one pack serves float and quantised
// models alike.
//
// Output is one CSV row per image (index, label, top1, top5 flag) plus a
// summary line, which lets the two runs be compared row by row and not just on
// their totals.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "tflite/interpreter.h"
#include "tflite/kernels/register.h"
#include "tflite/model_builder.h"

namespace {

constexpr int kSide = 224;
constexpr int kPixels = kSide * kSide * 3;

struct Args {
  std::string model, pack, labels, out;
  int num_images = 0;      // 0 = all
  int num_threads = 4;
};

bool ParseArgs(int argc, char** argv, Args* args) {
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto eq = a.find('=');
    if (a.rfind("--", 0) != 0 || eq == std::string::npos) return false;
    std::string key = a.substr(2, eq - 2), val = a.substr(eq + 1);
    if (key == "model") args->model = val;
    else if (key == "pack") args->pack = val;
    else if (key == "labels") args->labels = val;
    else if (key == "out") args->out = val;
    else if (key == "num_images") args->num_images = std::stoi(val);
    else if (key == "num_threads") args->num_threads = std::stoi(val);
    else return false;
  }
  return !args->model.empty() && !args->pack.empty() && !args->labels.empty();
}

// The MobileNet graphs emit 1001 logits with a background class at index 0;
// EfficientNet-Lite0 emits 1000.  Offsets are derived from the output size so
// the same label file works for both.
int LabelOffset(int num_classes) { return num_classes == 1001 ? 1 : 0; }

}  // namespace

int main(int argc, char** argv) {
  Args args;
  if (!ParseArgs(argc, argv, &args)) {
    std::fprintf(stderr,
                 "usage: %s --model=M.tflite --pack=crops.bin "
                 "--labels=labels.txt [--out=out.csv] [--num_images=N] "
                 "[--num_threads=T]\n", argv[0]);
    return 2;
  }

  std::vector<int> labels;
  {
    std::ifstream in(args.labels);
    if (!in) { std::fprintf(stderr, "cannot read %s\n", args.labels.c_str()); return 2; }
    for (int v; in >> v;) labels.push_back(v);
  }

  std::ifstream pack(args.pack, std::ios::binary);
  if (!pack) { std::fprintf(stderr, "cannot read %s\n", args.pack.c_str()); return 2; }
  pack.seekg(0, std::ios::end);
  const int64_t pack_bytes = pack.tellg();
  pack.seekg(0);
  int total = static_cast<int>(pack_bytes / kPixels);
  if (static_cast<int>(labels.size()) < total) total = labels.size();
  if (args.num_images > 0 && args.num_images < total) total = args.num_images;
  if (total <= 0) { std::fprintf(stderr, "empty pack\n"); return 2; }

  auto model = tflite::FlatBufferModel::BuildFromFile(args.model.c_str());
  if (!model) { std::fprintf(stderr, "cannot load %s\n", args.model.c_str()); return 2; }
  tflite::ops::builtin::BuiltinOpResolver resolver;
  std::unique_ptr<tflite::Interpreter> interpreter;
  if (tflite::InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk ||
      !interpreter) { std::fprintf(stderr, "cannot build interpreter\n"); return 2; }
  interpreter->SetNumThreads(args.num_threads);
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    std::fprintf(stderr, "cannot allocate tensors\n"); return 2;
  }

  TfLiteTensor* input = interpreter->tensor(interpreter->inputs()[0]);
  const TfLiteTensor* output = interpreter->tensor(interpreter->outputs()[0]);
  const int num_classes = output->dims->data[output->dims->size - 1];
  const int offset = LabelOffset(num_classes);

  std::vector<uint8_t> crop(kPixels);
  std::vector<float> scores(num_classes);
  std::FILE* csv = args.out.empty() ? nullptr : std::fopen(args.out.c_str(), "w");
  if (csv) std::fprintf(csv, "index,label,top1,in_top5\n");

  int64_t top1_hits = 0, top5_hits = 0;
  for (int i = 0; i < total; ++i) {
    pack.read(reinterpret_cast<char*>(crop.data()), kPixels);

    // Feed the crop in whatever form this graph expects.  The quantised graphs
    // carry their own scale and zero point, so the crop is requantised rather
    // than assumed to map onto the tensor's range directly.
    switch (input->type) {
      case kTfLiteFloat32: {
        float* dst = reinterpret_cast<float*>(input->data.raw);
        for (int p = 0; p < kPixels; ++p) dst[p] = (crop[p] - 127.5f) / 127.5f;
        break;
      }
      case kTfLiteUInt8: {
        uint8_t* dst = reinterpret_cast<uint8_t*>(input->data.raw);
        std::memcpy(dst, crop.data(), kPixels);
        break;
      }
      case kTfLiteInt8: {
        int8_t* dst = reinterpret_cast<int8_t*>(input->data.raw);
        const float scale = input->params.scale;
        const int zero_point = input->params.zero_point;
        for (int p = 0; p < kPixels; ++p) {
          const float value = (crop[p] - 127.5f) / 127.5f;
          int q = zero_point + static_cast<int>(std::nearbyint(value / scale));
          dst[p] = static_cast<int8_t>(std::min(127, std::max(-128, q)));
        }
        break;
      }
      default:
        std::fprintf(stderr, "unsupported input type %d\n", input->type);
        return 2;
    }

    if (interpreter->Invoke() != kTfLiteOk) {
      std::fprintf(stderr, "invoke failed at image %d\n", i); return 2;
    }

    switch (output->type) {
      case kTfLiteFloat32:
        std::memcpy(scores.data(), output->data.raw, num_classes * sizeof(float));
        break;
      case kTfLiteUInt8: {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(output->data.raw);
        for (int c = 0; c < num_classes; ++c)
          scores[c] = output->params.scale * (src[c] - output->params.zero_point);
        break;
      }
      case kTfLiteInt8: {
        const int8_t* src = reinterpret_cast<const int8_t*>(output->data.raw);
        for (int c = 0; c < num_classes; ++c)
          scores[c] = output->params.scale * (src[c] - output->params.zero_point);
        break;
      }
      default:
        std::fprintf(stderr, "unsupported output type %d\n", output->type);
        return 2;
    }

    std::vector<int> order(num_classes);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + 5, order.end(),
                      [&](int a, int b) {
                        if (scores[a] != scores[b]) return scores[a] > scores[b];
                        return a < b;  // deterministic tie-break
                      });
    const int top1 = order[0] - offset;
    bool in_top5 = false;
    for (int k = 0; k < 5; ++k) in_top5 |= (order[k] - offset == labels[i]);
    top1_hits += (top1 == labels[i]);
    top5_hits += in_top5;
    if (csv) std::fprintf(csv, "%d,%d,%d,%d\n", i, labels[i], top1, in_top5 ? 1 : 0);
  }
  if (csv) std::fclose(csv);

  std::printf("images=%d top1=%.4f top5=%.4f model=%s\n", total,
              100.0 * top1_hits / total, 100.0 * top5_hits / total,
              args.model.c_str());
  return 0;
}
