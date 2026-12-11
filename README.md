# cpp-tensorrt-inference

Real-time [RF-DETR](https://github.com/roboflow/rf-detr) object detection in C++ with TensorRT on NVIDIA Jetson Orin.

https://github.com/user-attachments/assets/d056b45c-a0d9-421f-a8cf-4a33ce3d7887

Footage: [Dubang Chang on Pexels](https://www.pexels.com/video/busy-urban-street-scene-in-oakland-california-28775145/) (Pexels License), 1920x1080 version

## Overview

This project runs the COCO-pretrained RF-DETR object detection models (nano, small, medium, large) as TensorRT
engines from C++. At runtime the only dependencies are TensorRT, the CUDA runtime, OpenCV and yaml-cpp.

Python is only used offline, to export the model to ONNX and analyze benchmark data. 

Architecture:

```mermaid
flowchart TB
    video["Video file"] -->|cv::VideoCapture| app["main.cpp / orin_benchmark"]
    config["config/default.yaml"] -->|loadConfig| app
    app -->|frame| pre

    subgraph model ["RFDETRModel"]
        pre["preprocess_ (CPU)<br/>resize, normalize, BGR→RGB, NCHW"]
        post["postprocess_ (CPU)<br/>best class, threshold, cxcywh → xyxy"]
    end

    subgraph trt ["TRTInfer"]
        h2d["H2D copy<br/>(skipped with zero-copy input)"] --> enqueue["CUDA graph launch<br/>(captured enqueueV3)"] --> d2h["D2H copy"]
    end

    engine[".engine file"] -.->|loaded at startup| enqueue
    pre -->|writes pinned input buffer| h2d
    d2h -->|views into pinned output buffers| post
    post -->|detections| app
```

## Design Decisions

- TRTInfer loads any single-input engine. Each model owns a TRTInfer and adds its own pre/postprocessing on top.
- Input size, query count and class count are read from the engine. The engine acts as a source of truth, and enables validation at load-time.
- The engine is built with `trtexec` instead of the Python `rfdetr` package TensorRT export. TensorRT engines must match the TensorRT the C++ binary links against. The TensorRT and CUDA wheels that 
`pip` installs alongside `rfdetr` are newer and aren't compatible with TensorRT 10.3 on JetPack 6.2.
- TRTInfer owns a pinned host buffer for every I/O tensor. Preprocessing writes straight into the input buffer through a `cv::Mat` header, and outputs are non-owning views into the output buffers, so nothing is allocated per frame. By default the input is zero-copy: TensorRT reads it directly from mapped pinned memory, as the Orin's CPU and GPU share DRAM.
- The engine's kernels are captured into a CUDA graph at startup and replayed with a single launch per frame (`use_cuda_graph`, on by default). Tensor addresses are fixed at capture time, which the preallocated buffers already guarantee.
- Per-stage timing: CPU wall-clock for each stage, with CUDA events for the copies and inference.
- No detector interface for now, as it added complexity without a second implementation to justify it.

## Benchmarks

A benchmark executable and sweep script are provided in `benchmark/`. 

Full results, including per-stage p95/p99, can be found here: [`benchmark/results/2026-12-10_1427_cuda_graph/`](benchmark/results/2026-12-10_1427_cuda_graph/)

### Benchmark Environment
- Jetson AGX Orin Developer Kit
- MAXN power mode
- `jetson_clocks` enabled
- JetPack 6.2 (L4T R36.5)
- TensorRT 10.3
- Batch size 1
- 1920x1080 input video
- 5000 measured frames after 100 warm-up frames per engine
- 60 seconds of cooldown time between runs
- No IDE or other heavy desktop apps running on the Orin

No thermal throttling was observed, with a max GPU temperature of 65 °C during runs, measured with `tegrastats`.

FPS is detector throughput (`1000 / mean latency`). This includes preprocessing, inference and
postprocessing, but not video decoding and display.

| Model | Input | Precision | FPS | Mean (ms) | Median (ms) | p95 (ms) | p99 (ms) | Detections/frame |
|---|---|---|---|---|---|---|---|---|
| nano | 384 | FP16 | 191.8 | 5.21 | 5.18 | 5.30 | 6.26 | 22.4 |
| nano | 384 | FP32 | 103.1 | 9.70 | 9.65 | 9.73 | 12.08 | 22.4 |
| small | 512 | FP16 | 122.5 | 8.16 | 8.06 | 8.82 | 10.91 | 23.7 |
| small | 512 | FP32 | 65.0 | 15.39 | 15.37 | 15.44 | 15.54 | 23.7 |
| medium | 576 | FP16 | 106.1 | 9.43 | 9.41 | 9.47 | 10.09 | 25.6 |
| medium | 576 | FP32 | 47.9 | 20.86 | 20.84 | 20.92 | 21.03 | 25.6 |
| large | 704 | FP16 | 75.0 | 13.34 | 13.29 | 13.85 | 13.96 | 27.8 |
| large | 704 | FP32 | 31.1 | 32.12 | 32.08 | 32.18 | 32.73 | 27.9 |

Median per-stage time (ms):

| Model | Precision | Preprocess | H2D | TensorRT | D2H | Postprocess |
|---|---|---|---|---|---|---|
| nano | FP16 | 1.91 | 0.01 | 2.97 | 0.01 | 0.20 |
| large | FP16 | 3.85 | 0.01 | 9.14 | 0.01 | 0.20 |

CPU preprocessing accounts for ~29–37% of FP16 frame time, which makes GPU preprocessing the biggest optimization on the roadmap.

FP16 and FP32 engines produce within 0.1 detections
per frame on this video, but accuracy (mAP) has not been validated yet.

## Performance notes

### Reusing pinned I/O buffers: +25% FPS on large FP16

Preprocessing previously returned a new input blob every frame, and TensorRT outputs were copied
into pageable `std::vector`s for postprocessing. Moving to preallocated pinned buffers owned by
`TRTInfer` changed (large FP16, stage times are medians in ms):

| | Preprocess | H2D | D2H | Mean latency | FPS |
|---|---|---|---|---|---|
| Per-frame blob, pageable buffers | 6.31 | 0.59 | 0.09 | 18.23 | 54.9 |
| Preallocated pinned buffers | 3.86 | 0.22 | 0.01 | 14.52 | 68.9 |

Most of the gain came from preprocessing rather than the copies:

- **Page faults.** The new blob's memory was handed back to the OS after each frame, so every frame
  resulted in ~1,700 minor page faults, measured with `getrusage`. At ~1.4 µs each, that accounts for the ~2.4 ms preprocessing difference. Preallocated pinned memory stays mapped, so faults only happen once at startup.
- **Pinned copies.** Copies to or from pageable memory went through a driver-owned pinned staging buffer, causing an extra CPU copy. Pinned memory skips the pageable->pinned copy. The old D2H time was mostly that fixed staging overhead, hence the 9× drop.

Results: [before](benchmark/results/2026-12-09_1708_unpinned_host_buffers/),
[after](benchmark/results/2026-12-09_1901_pinned_host_buffers/).

### Zero-copy input: no latency change, one less buffer

`zero_copy_input` enables the input to live in mapped pinned memory. TensorRT reads it
directly, saving both an H2D copy and a device input buffer allocation. Compared with pinned buffers plus a
copy (large FP16, stage times are medians in ms):

| | H2D | TensorRT | Median latency | p99 latency |
|---|---|---|---|---|
| Pinned + copy | 0.22 | 10.10 | 14.47 | 15.49 |
| Zero-copy | 0.01 | 10.28 | 14.44 | 15.10 |

The copy time becomes negligible, but TensorRT gets slower by about the same amount: the first operation reads
the input through the host mapping, which is slower than reading GPU-only memory, even though both
are in the same DRAM. Latency is within run-to-run noise across all models, and detections are
identical frame by frame. The gain is memory: the input exists once instead of twice (~6 MB for
large).

The CPU and GPU now share the input buffer for the whole of inference, so the CPU must not write
the next frame until `infer()` returns. It currently synchronizes the stream before returning.
Overlapping preprocessing with inference would need double buffering.

Results: [pinned](benchmark/results/2026-12-09_1901_pinned_host_buffers/),
[zero-copy](benchmark/results/2026-12-09_2217_zero_copy_input/).

### CUDA graphs: ~1–1.5 ms less per frame

Without a graph, `enqueueV3` launches each of the engine's kernels from the CPU every frame. With
`use_cuda_graph`, they're captured once at startup and replayed with a single `cudaGraphLaunch`
(FP16, stage times are medians in ms):

| Model | TensorRT, enqueueV3 | TensorRT, graph | FPS, enqueueV3 | FPS, graph |
|---|---|---|---|---|
| nano | 4.02 | 2.97 | 159.9 | 191.8 (+20%) |
| small | 6.15 | 5.22 | 110.2 | 122.5 (+11%) |
| medium | 7.15 | 6.17 | 95.9 | 106.1 (+11%) |
| large | 10.28 | 9.14 | 69.1 | 75.0 (+9%) |

The saving is roughly constant (0.9–1.1 ms FP16, 1.3–1.6 ms FP32) regardless of model size,
because it's CPU-side launch overhead rather than GPU work. Small models gain the most relative
to their frame time. Detections are unchanged.

Capture runs after a warm-up `enqueueV3`, since TensorRT does lazy setup on its first call that
can't be captured. The graph holds the tensor addresses from capture time, so the I/O buffers
must never be reallocated. The copies stay outside the graph.

Results: [enqueueV3](benchmark/results/2026-12-09_2217_zero_copy_input/),
[graph](benchmark/results/2026-12-10_1427_cuda_graph/).

### Measurement: keep the Orin idle

Early graph sweeps showed p99 regressions of up to 40% (large FP32: 45.8 ms vs 32.7 ms) while
medians matched to within 0.03 ms. The slow frames came in bursts and slowed CPU preprocessing as
well as GPU compute, which a CUDA graph can't cause. The source was VS Code running on the Orin.
With it closed, the tails were clean.

## Getting started

### Requirements

- Jetson Orin with JetPack 6.2 (CUDA 12.6, TensorRT 10.3 and OpenCV 4.8)
- CMake 3.17+ and yaml-cpp: `sudo apt install cmake libyaml-cpp-dev`
- `trtexec` on your `PATH`: `export PATH="/usr/src/tensorrt/bin:$PATH"`

### 1. Export a TensorRT engine

```bash
python3 -m venv models/.venv
source models/.venv/bin/activate
pip install -r models/requirements.txt

python models/export_rfdetr_tensorrt.py --size nano --precision fp16
```

This downloads the pretrained weights, exports `models/output/rfdetr-nano.onnx`, and builds
`models/output/rfdetr-nano-fp16.engine` with `trtexec`. 

Model sizes are `nano`, `small`, `medium` and `large`. Precisions are `fp16` and `fp32`.

Existing exported ONNX files are reused. Delete them to re-export, for example after upgrading `rfdetr`.

### 2. Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

### 3. Run

Download the [clip](https://www.pexels.com/video/busy-urban-street-scene-in-oakland-california-28775145/) at 1920x1080 resolution into `data/pexels-oakland-street.mp4`.

Verify the checksum is `7d48d07b436a7d05808db98b24bdc7f2d388359ec7b8d255dbcb64370beaac53` with `sha256sum data/pexels-oakland-street.mp4`.

Set `engine_path` and `input_source` in [`config/default.yaml`](config/default.yaml), then:

```bash
./build/orin_detector config/default.yaml
```

Relative paths in the config are resolved against the config file's directory. Class names come from 
[`config/coco_classes.yaml`](config/coco_classes.yaml), which is
generated by `models/export_rfdetr_pretrained_classes.py`. The keys are COCO category IDs
(1–90, with gaps), which match the pretrained `rfdetr` model weights' output class indices.

### 4. Benchmark

```bash
sudo jetson_clocks
python3 benchmark/benchmark.py              # only runs on existing engines in models/output/
```

Results are saved to `benchmark/results/<timestamp>/`. 

To benchmark a single engine directly, modify `config/default.yaml` with the desired engine, and then run:

```bash
./build/orin_benchmark config/default.yaml <num_frames> <warmup_frames> <out.csv>
```

## Project layout

```
include/, src/
  infer/        TRTInfer: engine loading, GPU buffers, CUDA stream, inference
  models/       RFDETRModel pre/postprocessing
  utils/        config and class-name loading, CUDA_CHECK, ScopedTimer
  main.cpp      demo: runs the detector on a video and draws the detections
benchmark/      headless benchmark executable, benchmark sweep script, results
models/         ONNX/engine and class-name export scripts
config/         default config and COCO class names
```

## Roadmap

Next:
- Unit tests for postprocessing (GoogleTest) and CI
- Top-K postprocessing over (query, class) pairs, matching the reference implementation
- Output validation against the Python `rfdetr` reference (FP32 and FP16)

Later:
- CUDA preprocessing kernel (~29–37% of FP16 frame time today)
- SORT-style multi-object tracker
- ROS 2 node and end-to-end camera-to-detection latency
- mAP evaluation

## Related work

- [roboflow/rf-detr](https://github.com/roboflow/rf-detr): the model, training code and Python
  inference

## License

MIT, see [LICENSE](LICENSE). RF-DETR is developed by Roboflow; check the
[rf-detr repository](https://github.com/roboflow/rf-detr) for the license of the code and of
each pretrained model.
