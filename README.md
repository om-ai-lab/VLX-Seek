<p align="center">
  <img src="assets/logo-small.png" alt="VLX-Seek logo" width="180">
</p>

<h1 align="center">VLX-Seek</h1>

<h3 align="center">Fine-Grained Perception VLM: From Coordinate Generation to Region Reference</h3>

<p align="center">
  <a href="https://om-ai.com/en/vlx/seek/">Model overview</a> ·
  <a href="https://platform.om-ai.com/?utm_source=github&amp;utm_medium=readme&amp;utm_campaign=vlx-seek">Try online</a> ·
  <a href="https://github.com/om-ai-lab/VLX-Seek">GitHub</a> ·
  <a href="https://om-ai-lab.github.io/2026_11_18_vlx_seek_1_6_en.html">Blog</a>
</p>

<p align="center">
  English | <a href="README_zh.md">中文</a>
</p>

<p align="center">
  <a href="https://x.com/OmAI_lab">
    <img alt="X" src="https://img.shields.io/badge/%F0%9F%93%A3%20X-Follow%20%40OmAI_lab-000000">
  </a>
  <a href="https://www.youtube.com/@OmAILab_global">
    <img alt="YouTube" src="https://img.shields.io/badge/%F0%9F%93%A3%20YouTube-Subscribe%20%40OmAI%20lab-FF0000">
  </a>
  <a href="https://discord.gg/SEVNjyXPef ">
    <img alt="Discord" src="https://img.shields.io/badge/%F0%9F%93%A3%20Discord-Join%20%40OmAI%20lab-5865F2">
  </a>
  <br>
  <a href="https://om-ai-lab.github.io/2026_07_06_vlx_seek_1_5_en.html">
    <img alt="VLX-Seek 1.5 blog" src="https://img.shields.io/badge/%F0%9F%93%9D%20VLX--Seek%201.5-Read%20Blog-2563eb">
  </a>
  <a href="https://huggingface.co/blog/om-ai-lab/vlx-seek">
    <img alt="Hugging Face blog" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Read%20Blog-f9d54a">
  </a>
  <a href="https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B">
    <img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-f9d54a">
  </a>
    <a href="https://modelscope.cn/models/Om_AI_Lab/VLX-Seek-1.5-10B">
    <img alt="ModelScope model" src="https://img.shields.io/badge/ModelScope-Model-624aff?logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAEjElEQVR4nO2XS4gcVRSGv3OruqenZ3pmMsnE4GgYjRI34iIqQiJmEVEiZKcgLtSAkIVIBJEsfGyCgggBiaAZRFz4iBHcKAERQTCgEIMQXYgGnxknmYQ4z3RXdd3j4tzq6pmpSbLIuMqBovpW1T3%2Ff%2F%2FzuLdl905VroJ1nEjhTiW8cYADRSECLwpO0UhxVwN8sUm48mExzvnkI1FZBQK5ALKIBiioyLLPV0GBEsuj3LlLILoaChgCEEACkJnkiRHCsSo5QIi7oXSrnudnnguoEJfNX6kuSkJYvKMIv3qKRSuoKHhBnHaeIUaolEAUlYN4vzKBRfNdICBGS8PdQ2d1ooKiBQHnIPNQ64VnXoKBoQCo5qfdhoP74ewEVKrLVRKBpAUbN8GefUENtXscwz%2BnhbdeUzIFEcEHGeKcVNKCNDX2o2PQGFi%2BsjLggoFJ31ODG8fKZIFWE9qZEMUQ9wAOYlWIKzC6EaIYqjXwmQGlKUyfN%2BdZBu30MnkgkCQwNQk%2BKDc4LFQrxvrmzbbyJIFzZ6DtIW41YdNt8PBu%2BOUn6O2DatUmT03AK88Vq04SI1umgnqo9sDkX%2FDy03k4lRcOCCProV6He7ZDOxXGNisfHBL%2BOKXE3kOtDj%2BegPfegOuuhzvuNiJe4eJCAeiuoGh9ZnOyTFEV1NvkmQvw4dswOw1P7IVaDdR35UAUQW%2FdkjAHErHnixpZKKGV4xCqACGKtFMJzgm1mpImEEWCqmVo7By0LsJ9D8LtW0y6dw7A%2FCxkbVNBvWXynn2wdgTEwZF34Yfv7N3WHfDQI0Zw4k849Lrhpi14c7%2FxWjOiPP%2Bq8W%2BsgWNfgnNCLGJAQ2vtaifw929wdtJyIYoLNcZugeH1Nh4YKprP0LCVHxjRXCXvhd9%2FVVpN4aZblU2bBQGaqZK17XeMLm48UWwZn6WQuYJA%2Fi63VgvmZqxXpGn5NwBZKmQp%2BEyQwKxWKUIrjz%2BgOjQMW7aanC6CDTfY6s9PweeH7UPn4K57od5vPWPDqCUqwNysVUy115Lt%2B2MWukoVdj0K%2FQNGePK0JZP3cPwbmJ%2BDOIph%2BgIcPWIr72vAwY8N6NwZOPpJkXxfHw2Ac%2FDiAbhzm42%2F%2BgzG34fGoI37GqBtI7B9J%2FQ3lLOTsPcxIcsUcdBbs8XGqP3oHzQC9ToszFs1zM6YzPnm0tdvMRZn%2FSC3StU6Z2MQ0sTmZG275magXheaC0p%2FQ8m8IKJ4b9u1RUytfn1m8rjIroFB2LHLQNTDiW%2Fh4ryF4%2BRxqxQR%2BPmkfZ%2B0TO5t95ufuAL1vtyfBAxFXEhfucR27DNYsw52P1s8P%2FUUzP5r%2Ff6LT02xPPNrdWjOw7oN8OTeriTMitZuFg4q0q1Al0mQ2q2wJecEe2rFvqAaAJaeAykqrN5X4qRbgTAmSeDwOPT0hmeBtPfWRpd1xm6w2Crno3E6pxPFQjY7DeoV6exmpoAs%2FV%2BgCs2F5c7BWrVcZj%2Fw3uYvNXE2f6nb8hA0KO33Prs0OBQVtczUyHVOaktDsAjoCo9epaZXRjQPxf%2Fyv%2BASdo3ANQL%2FAa137d%2Fln%2BVMAAAAAElFTkSuQmCC">
  </a>
  <a href="https://om-agent.com/#/front">
    <img alt="Try VLX-Seek" src="https://img.shields.io/badge/%F0%9F%9A%80%20Demo-Try%20Now-16a34a">
  </a>
</p>

<p align="center"><sub>Overview video: VLX-Seek for edge multimodal fine-grained perception</sub></p>

https://github.com/user-attachments/assets/b5d04508-18f5-4096-8dd5-0349e1dd8e4b

<p align="center">📺 HD version: <a href="https://www.youtube.com/watch?v=VoTLjBgCAKk">Watch on YouTube</a></p>

VLX-Seek is a fine-grained perception vision-language model for edge-side embodied vision. It is designed for scenarios where a model must not only understand what is in an image, but also identify where the relevant objects are, which instance is being referred to, and when a target does not exist.

Instead of asking the language model to directly generate bounding-box coordinates, VLX-Seek reformulates localization as region retrieval and region reference. Candidate regions are encoded as addressable region tokens, and the language model answers by selecting, comparing, and referring to those regions.

> [!TIP]
>
> **🚀 Try [VLX-Seek](https://om-agent.com/)** and explore how it understands, locates, and reasons about the visual world.

## Community

Join the VLX community to connect with developers, explore applications, share feedback, and shape the future of multimodal AI.

<table align="center">
  <thead>
    <tr>
      <th><div align="center">Official WeChat</div></th>
      <th><div align="center">Discord Community</div></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <img src="assets/WeChat_261222.png" alt="VLX official WeChat QR code" width="220">
      </td>
      <td align="center">
        <a href="https://discord.gg/SEVNjyXPef">
          <img src="assets/Discord_261023.png" alt="VLX Discord community QR code" width="220">
        </a>
      </td>
    </tr>
  </tbody>
</table>

For technical support, partnerships, and community inquiries, contact us at **[marketing@hzlh.com](mailto:marketing@hzlh.com)**.

## Updates

- **[2026-07-23]** 🔥🔥🔥 The inference code and model weights for **VLX-Seek 1.5-10B** are now open source. Checkpoint: [om-ai-lab/VLX-Seek-1.5-10B](https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B).
- **[2026-07-06]** [VLX-Seek 1.5](https://om-ai-lab.github.io/2026_07_06_vlx_seek_1_5_en.html) is released, bringing stronger fine-grained perception, faster inference, and improved rejection of absent targets for embodied scenarios.



## Overview
<p align="center">
  <img src="assets/vlx_seek_model_flow_realistic_visual_sources.png" alt="VLX-Seek overview: visual sources, region proposals, region tokens, and grounded output" width="88%">
</p>
Modern VLMs are strong at global scene understanding. They can describe images, answer visual questions, follow complex instructions, and perform multimodal reasoning. However, fine-grained perception requires a different level of visual grounding:

- **Precise localization:** where the target is and how its boundary should be separated from nearby objects.
- **Instance distinction:** which object instance matches a language description.
- **Multi-object reasoning:** how many targets exist and which regions should be returned.
- **Open-vocabulary rejection:** when no region matches the query, the model should say so instead of hallucinating a box.

Many VLMs handle localization by generating coordinates such as `[x1, y1, x2, y2]`. This format is brittle for language models. Coordinates are long numeric sequences, multiple objects multiply the output length, and small formatting or ordering errors can make the result invalid or inaccurate. Meanwhile, traditional coordinate generation requires more output tokens, lengthens the decoding path, and lowers inference efficiency.

VLX-Seek changes the task from:

```text
image + text query -> generate coordinate numbers -> parse boxes
```

to:

```text
image + region tokens + text query -> retrieve matching regions -> grounded answer
```

This makes localization closer to what LLMs already do well: compare, select, refer, explain, and reason over explicit entities.

## Open-Source Models

VLX-Seek 1.5 is planned as a family of 0.6B, 3B, and 10B models. This repository releases the inference code and model weights for the **10B** model.

| Model | Checkpoint | Status |
| --- | --- | --- |
| VLX-Seek 1.5-10B | [om-ai-lab/VLX-Seek-1.5-10B](https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B) | Released |



### What's New in VLX-Seek 1.5

- **Stronger embodied perception:** expanded drone-view, surveillance-view, robot-view, and other embodied-scene training data.
- **Upgraded visual stack:** a stronger auxiliary vision tower and VLM backbone improve fine-grained region understanding and complex target detection.
- **Faster inference:** a faster proposal pipeline and more Linear Attention layers reduce inference and memory cost.
- **Fewer hallucinated detections:** hard-negative rejection training and an explicit `None` format help the model reject requested targets that are absent.

See the [VLX-Seek 1.5 blog](https://om-ai-lab.github.io/2026_07_06_vlx_seek_1_5_en.html) for architecture details, benchmark results, and qualitative examples.

## Requirements

- Python 3.10+
- PyTorch (NVIDIA CUDA GPU, Ascend NPU, or Apple Silicon MPS recommended). Install the build matching your platform.
- Inference has been tested on Linux (CUDA/NPU) and macOS (Apple Silicon MPS).

## Installation

### Local Installation

```bash
git clone https://github.com/om-ai-lab/VLX-Seek.git
cd VLX-Seek
pip install -r requirements.txt
```

### Apple Silicon Installation (macOS)

MPS is available only on the macOS host. Docker containers cannot access the
host's MPS drivers, so run installation and inference directly in a macOS terminal.

Use `pip install -r requirements_mac.txt` and select `--device mps` or
`VLX_SEEK_BACKEND=apple`. For Miniforge setup and installation with Tsinghua
mirrors, see the [macOS inference guide](docs/inference.md#apple-silicon-macos).

### Docker Installation

For driver requirements, platform-specific images, and `docker run` commands, see the guides below:

- [NVIDIA x86 GPUs (A100, RTX 4090, etc.)](docs/inference.md#docker-inference-on-nvidia-x86-eg-a100)
- [Jetson T5000](docs/inference.md#t5000-docker-run)
- [NVIDIA Spark GB10](docs/inference.md#gb10-docker-run)
- [Ascend 310P (aarch64)](docs/inference.md#docker-inference-on-ascend-310p-aarch64)
- [Ascend 910B (aarch64), with NPU FLA support](docs/inference.md#docker-inference-on-ascend-910b-aarch64)

Set `VLX_SEEK_BACKEND=nvidia` or `ascend` to select hardware, or leave it as `auto` (default). See [hardware selection](docs/inference.md#hardware-selection) for details.

## Model Weights

The VLX-Seek 1.5-10B checkpoint is hosted on Hugging Face: [om-ai-lab/VLX-Seek-1.5-10B](https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B).

### Load from Hugging Face

The VLX-Seek main model can be loaded directly without a manual download:

```bash
python inference.py \
  --model-path om-ai-lab/VLX-Seek-1.5-10B \
  --image-path demo/demo_image.jpg \
  --task detection \
  --text "orange; apple"
```

The first run will download and cache the VLX-Seek weights from Hugging Face. Make sure you have cloned this repository and installed the dependencies first, since the model architecture is provided by the local `vlx_seek` package.

For detection, grounding, and other proposal-dependent tasks, if `--bbox-list` is not provided, the recommend region detector checkpoint is automatically downloaded from Hugging Face to the default path `resources/` when needed. You can also override the path with `--detector-checkpoint`, or pass `--bbox-list` to skip the detector entirely.

In Python, you can also load the model with:

```python
from vlx_seek_worker import VLXSeekWorker

worker = VLXSeekWorker("om-ai-lab/VLX-Seek-1.5-10B")
```

### Download Locally

Alternatively, download the checkpoint and the region detector checkpoint into the following layout:

```text
resources/
├── VLX-Seek-1.5-10B/
└── wedetect_base_uni.pth
```

Download links:

- VLX-Seek 1.5-10B: [om-ai-lab/VLX-Seek-1.5-10B](https://huggingface.co/om-ai-lab/VLX-Seek-1.5-10B)
- Region detector checkpoint: [WeDetect](https://huggingface.co/fushh7/WeDetect)

Both paths can be overridden with `--model-path` and `--detector-checkpoint`.

### Region Proposal Model

> **Note:** Due to company policy, we are unable to release the internally trained OPN referenced in our blog. Instead, this repository integrates the open-source, lightweight **WeDetect-Base-Uni** detector as an alternative for generating proposal bounding boxes.

You may also use any object detector of your choice. Convert its proposals to pixel-coordinate boxes in `[x1, y1, x2, y2]` format and pass them with `--bbox-list`. The built-in region detector is only loaded when `--bbox-list` is omitted.

## Quick Start

Run open-vocabulary detection with automatically generated proposals:

```bash
python inference.py \
  --image-path demo/demo_image.jpg \
  --task detection \
  --text "orange; apple"
```

Run general visual question answering without region proposals:

```bash
python inference.py \
  --image-path demo/demo_image.jpg \
  --task vqa \
  --text "What fruits are in the image?"
```

Detection results are printed as JSON and visualized to `<image_stem>_result.png` by default. See the **[complete inference guide](docs/inference.md)** for all tasks, custom proposals, generation options, output fields, and the Python API.

## VLX-Seek 1.5 Representative Examples

The following examples demonstrate VLX-Seek 1.5's fine-grained perception and object localization across different device viewpoints. (<font color="#7c3aed"><strong><em>Click an image to view the full-resolution result and detection details</em></strong></font>)

<table align="center" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse">
  <tbody>
    <tr>
      <td width="43%" align="center" style="padding:0 2px">
        <a href="assets/seek1.5-seek1.5-water bottles that are not on the cardboard box.png"><img src="assets/seek1.5-seek1.5-water bottles that are not on the cardboard box.png" alt="Robot viewpoint: water bottles that are not on the cardboard box" width="100%" style="display:block"></a>
      </td>
      <td width="57%" align="center" style="padding:0 2px">
        <a href="assets/seek1.5-seek1.5-person riding electric bike.png"><img src="assets/seek1.5-seek1.5-person riding electric bike.png" alt="Drone viewpoint: person riding an electric bike" width="100%" style="display:block"></a>
      </td>
    </tr>
    <tr>
      <td width="43%" align="center" style="padding:0 2px">
        <a href="assets/seek1.5-seek1.5-pedestrian.png"><img src="assets/seek1.5-seek1.5-pedestrian.png" alt="Drone viewpoint: pedestrian" width="100%" style="display:block"></a>
      </td>
      <td width="57%" align="center" style="padding:0 2px">
        <a href="assets/seek1.5-seek1.5-car on the road.png"><img src="assets/seek1.5-seek1.5-car on the road.png" alt="Drone viewpoint: cars on the road" width="100%" style="display:block"></a>
      </td>
    </tr>
  </tbody>
</table>

## Problem Setting

Embodied and edge-side visual systems need stable spatial anchors. Monitoring cameras, drones, robots, robot dogs, mobile devices, and inspection systems often need to know not only "what is visible", but also:

- where the object is
- which instance the instruction refers to
- whether the target is still present
- whether the requested object is absent
- whether the target can be found quickly and efficiently

For these devices, fine-grained grounding is not just an offline benchmark. A monitoring camera may need to locate a person entering a restricted area, a drone may need to find a small target from an aerial view, a robot may need to grasp or avoid a specific object, and a robot dog may need to follow, inspect, or navigate around a referenced target under limited compute and power budgets.

VLX-Seek focuses on a core question:

> How can VLMs acquire fine-grained localization capabilities, improve reasoning efficiency, and avoid requiring language models to generate fragile coordinate strings?

VLX-Seek’s answer is:

> Turn visual regions into entities that the language model can address and refer to.

## Region Reference

VLX-Seek models candidate visual regions as addressable region tokens. Conceptually, these can be understood as region indices such as `<region0>`, `<region1>`, and `<region2>`; in the model's actual special-token format, they are serialized as `<obj0>`, `<obj1>`, and `<obj2>`. Both forms refer to the same idea: each token corresponds to a candidate visual region in the image.

When a user asks "Find the people wearing red", the model does not need to write four numeric coordinates from scratch. It can inspect the candidate region tokens, identify the regions that best match the description, and output the corresponding `<obj*>` region references.

For example:

```text
<ground>people wearing red</ground><objects><obj2><obj5></objects>.
```

Here, `<obj2><obj5>` is the model's concrete special-token output for the selected candidate regions. After generation, the system can use these region indices to quickly look up the corresponding input proposals and map them back to actual bbox coordinates. This output is compact, easier to parse, and better aligned with language-model behavior than long coordinate sequences. It is also faster to decode: for multiple targets, VLX-Seek only needs to emit short region IDs instead of full `[x1, y1, x2, y2]` coordinate tuples for every object. The same mechanism can support open-vocabulary detection, referring expression comprehension, region captioning, region VQA, OCR, counting, and visual reasoning.

## Inference Pipeline

VLX-Seek uses a decoupled region-first pipeline.

### 1. Region Proposal

The system first recalls candidate foreground regions with a candidate region generation network. This stage is responsible for proposing possible object regions, not for making the final semantic decision.

The proposal module is decoupled from the VLM backbone. In practical deployments, it can be flexibly replaced by another detector, user-provided boxes, or visual prompts.

### 2. Hybrid Fine-Grained Region Encoder

Candidate boxes are geometric hints; by themselves they do not tell the language model what is inside each region. VLX-Seek therefore uses a Hybrid Fine-Grained Region Encoder (HFRE) to convert each candidate region into a region-level visual representation.

HFRE combines two complementary visual pathways:

- **Semantic pathway:** preserves the base VLM's visual-language alignment and high-level image understanding.
- **Detail pathway:** provides higher-resolution local details, spatial structure, boundaries, textures, and small-object cues.

SimpleFP adds multi-scale visual features for ViT-style representations, helping the model handle both large objects and small local targets. Region features are then projected into the LLM embedding space through a region-language connector, so each candidate box becomes a readable and referable region token.

### 3. Token-Based Reasoning

After region encoding, the model receives global image tokens, text tokens, and numbered region tokens. The LLM can then perform language-conditioned retrieval over the candidate regions and produce grounded output by referencing region IDs.

This makes the inference path clear:

1. Recall candidate regions.
2. Encode each region as a token.
3. Match language queries to region tokens.
4. Output region references and natural-language reasoning.

Because the final grounded answer is expressed as region references, the language model spends fewer output tokens on localization. This matters on edge-side embodied systems, where faster decoding can reduce response latency for interactive perception, navigation, inspection, and human-robot interaction.

## Supported Capabilities

VLX-Seek supports a broad set of region-centric perception tasks:

- **Open-vocabulary detection:** find targets described by flexible text labels.
- **Referring expression comprehension:** identify the instance that matches a complex description.
- **Region OCR:** read text from selected visual regions.
- **Region captioning:** describe selected areas in detail.
- **Object counting:** count instances by detecting and aggregating regions.
- **Visual region reasoning:** use explicit regions as evidence for multi-step answers.
- **General VQA:** answer free-form questions about the full image without requiring proposals.

## Training Strategy

VLX-Seek uses a two-stage training strategy to add fine-grained perception while preserving the VLM's general capability.

### 1. Region-Language Alignment

The first stage teaches the model how region tokens correspond to visual regions. The main VLM backbone is largely frozen, while HFRE, the region-language connector, and newly added special tokens are trained to align region features with the LLM embedding space.

This stage establishes the basic ability to read a region token as a visual entity.

### 2. Perception Instruction Tuning

The second stage introduces richer perception instructions, including detection, referring expression comprehension, region captioning, region reasoning, counting, and OCR.

Two risks are handled during this stage:

- **Catastrophic forgetting:** general VLM instruction data is mixed in to preserve broad image understanding, VQA, captioning, and reasoning ability.
- **Hallucinated localization:** negative and rejection samples teach the model to answer that no matching target exists instead of forcing a region output.

The goal is not only to teach the model how to find objects, but also when not to find them.

## Results Comparison

The following figures report results for the original VLX-Seek 3B model. For VLX-Seek 1.5-3B and 1.5-10B results across general recognition, drone scenarios, embodied spatial reasoning, and object hallucination, see the [VLX-Seek 1.5 blog](https://om-ai-lab.github.io/2026_07_06_vlx_seek_1_5_en.html).

<table align="center">
  <tr>
    <td width="50%" align="center">
      <img src="assets/result-ms-coco.png" alt="VLX-Seek results on MSCOCO val2017 detection benchmark" width="100%">
    </td>
    <td width="50%" align="center">
      <img src="assets/result-odinw13.png" alt="VLX-Seek results on ODinW13 open-vocabulary detection benchmark" width="100%">
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="assets/result-refcoco.png" alt="VLX-Seek results on RefCOCO, RefCOCO+, and RefCOCOg referring expression comprehension benchmarks" width="100%">
    </td>
    <td width="50%" align="center">
      <img src="assets/result-pixmo-count.png" alt="VLX-Seek results on PixMo Count object counting benchmark" width="100%">
    </td>
  </tr>
</table>

## Why VLX-Seek

- Compared with a general VLM, VLX-Seek explicitly models candidate visual regions and can ground answers to object instances.

- Compared with a traditional detector, VLX-Seek can use natural language, open-vocabulary semantics, and visual reasoning rather than only predicting closed-set categories.

- Compared with coordinate-generation VLMs, VLX-Seek avoids long numeric box outputs and uses shorter, more stable region references, which can reduce decoding cost and improve response speed in multi-object scenarios.

- Compared with simply attaching a detector head, VLX-Seek makes regions internal visual-language entities that can participate in reasoning, comparison, dialogue, and explanation.

## Citation

If you use VLX-Seek in your research, please cite this project:

```bibtex
@misc{omailab2026vlxseek,
  author       = {{Om AI Lab}},
  title        = {{VLX-Seek}: Fine-Grained Perception VLM: From Coordinate Generation to Region Reference},
  year         = {2026},
  howpublished = {\url{https://github.com/om-ai-lab/VLX-Seek}},
  url          = {https://github.com/om-ai-lab/VLX-Seek}
}
```

## Technology Lineage

Our team has spent years building in visual perception, with open-source projects such as [OmDet-Turbo](https://github.com/om-ai-lab/OmDet), [VLM-R1](https://github.com/om-ai-lab/VLM-R1), and [VLM-FO1](https://github.com/om-ai-lab/VLM-FO1) receiving strong attention and recognition from the community. VLX-Seek brings together and extends these accumulated strengths in open-vocabulary detection, region-level understanding, and fine-grained perception as one of the latest works in the VLX series, which will continue to evolve through future updates.
