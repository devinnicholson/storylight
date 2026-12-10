# Storylight

Storylight turns a reader’s description into a plan for an illustration. On an NVIDIA Jetson Orin Nano, a quantized Gemma 3 1B reads a passage and proposes the setting, the main subject and its action, and a supporting detail. Try changing who carries the lantern and see whether the plan follows the edit.

## Try it on a Jetson

Use a Jetson with Python 3.11 or newer and a running Jetson-compatible Ollama installation. Run these commands on the board. The first setup downloads the model and Python packages.

```sh
git clone https://github.com/devinnicholson/storylight.git
cd storylight
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install .
ollama pull gemma3:1b-it-q4_K_M
storylight "A silver whale swims through a flooded library, carrying a tiny lantern while books open into schools of bright fish."
```

Read the **Setting**, **Focus**, and **Accent** lines. Does the whale still carry the lantern? **Planning** times the local request and validation. A first request can include model loading. Run `ollama ps` just after inference to inspect GPU placement.

## From a reader to a projector

In the full installation, a microphone on the workbench captures speech and local Whisper transcribes it. The Jetson checks scene details before a cloud renderer receives a visual prompt. The projector keeps the last accepted illustration visible while new artwork is being generated. If the reader corrects a detail, an older result should never replace the corrected scene.

This checkout isolates the inference step. The command takes typed text and prints the plan on the Jetson. Gemma proposes visual details, then Storylight checks their structure, grounding in the passage, and recognized private information. A rejected plan stops there. Those checks can miss details, so use fictional passages on stream.

## Measure your board

```sh
storylight-benchmark --contract standard --case-id whale_library --output report.json
```

The benchmark warms the model, then records planning time, token counts, the scene fields, and which expected details survived. It exits with a failure if the timing or automatic content checks fail. Inspect the plan yourself as well. Omit `--case-id whale_library` to run all five passages.

## What the Gemma 4 experiments found

These experiments ran on an NVIDIA L4. The Jetson command above uses Gemma 3.

| Question | Observation on the L4 |
| --- | --- |
| Can an adapter preserve more scene details? | A Gemma 4 E2B QLoRA adapter raised strict positive matches from 64/96 to 81/96. Correct refusals fell from 28/32 to 25/32, so the candidate stayed experimental. |
| Can decoding finish sooner? | Dynamic prefill and compiled decoding cut median resident extraction from 2.85 s to 1.09 s. All 128 measured output pairs matched token for token. |

The timing excludes image generation, model loading, tokenization, and output decoding. The reports describe the evaluation sets, limitations, and implementation. [Adapter evaluation](docs/benchmarks/gemma-4-qlora-scene-planner.md) · [Compiled decoding](docs/benchmarks/compiled-scene-extraction.md) · [Compiler cache reuse](docs/benchmarks/compiler-cache-reuse.md)

The [cache transfer code](research/gemma4/cache_bridge.py) shows how the experiment handled full-attention and sliding-window layers. The [measurement summary](research/gemma4/results.json) records the hardware and evaluation conditions.

## Read the code

Start with the [single-passage command](src/storylight/demo.py), follow the request into the [structured planner](src/storylight/live_scene_planner.py), then inspect the [grounding checks](src/storylight/live_scene_grounding.py). To run the offline tests, install `python -m pip install '.[test]'` and run `python -m pytest`.

Storylight code is distributed under [Apache 2.0](LICENSE). Gemma weights use [Google’s model terms](https://ai.google.dev/gemma/terms).
