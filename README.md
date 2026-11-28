# MOSS-Audio-Tokenizer

<br>

<p align="center">
  <img src="./images/OpenMOSS_Logo.png" height="70" align="middle" />
  &nbsp;&nbsp;&nbsp;&nbsp;
  <img src="./images/mosi-logo.png" height="50" align="middle" />
</p>

<div align="center">
  <a href="https://www.moss-ai.com/models/moss-tts"><img src="https://img.shields.io/badge/MOSS%20AI-Website-blue?logo=internet-explorer" alt="MOSS AI Website" /></a>
  <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer"><img src="https://img.shields.io/badge/Huggingface-Model-orange?logo=huggingface" alt="Hugging Face" /></a>
  <a href="https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer"><img src="https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white" alt="ModelScope" /></a>
  <a href="https://arxiv.org/abs/2602.10934"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?logo=arxiv&logoColor=white" alt="arXiv" /></a>
  <br>
  <a href="https://github.com/OpenMOSS/MOSS-Audio-Tokenizer"><img src="https://img.shields.io/badge/GitHub-Repo-000000?logo=github" alt="GitHub" /></a>
  <a href="https://x.com/Open_MOSS"><img src="https://img.shields.io/badge/Twitter-Follow-black?logo=x" alt="Twitter" /></a>
  <a href="https://discord.gg/fvm5TaWjU3"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord" alt="Discord" /></a>
</div>

## Introduction
This is the official repository for **MOSS-Audio-Tokenizer**, released by [MOSS AI](https://www.moss-ai.com/) and [OpenMOSS](https://openmoss.ai/), as presented in [MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models](https://arxiv.org/abs/2602.10934). **MOSS-Audio-Tokenizer** is a unified discrete audio tokenizer based on the **Cat** (**C**ausal **A**udio **T**okenizer with **T**ransformer) architecture. Scaling to 1.6 billion parameters, it functions as a unified discrete interface, delivering both lossless-quality reconstruction and high-level semantic alignment.

**Key Features:**

*   **Extreme Compression & Variable Bitrate**: It compresses 24kHz raw audio into a remarkably low frame rate of 12.5Hz. Utilizing a 32-layer Residual Vector Quantizer (RVQ), it supports high-fidelity reconstruction across a wide range of bitrates, from 0.125kbps to 4kbps.
*   **Pure Transformer Architecture**: The model features a "CNN-free" homogeneous architecture built entirely from Causal Transformer blocks. With 1.6B combined parameters (Encoder + Decoder), it ensures exceptional scalability and supports low-latency streaming inference.
*   **Large-Scale General Audio Training**: Trained on 3 million hours of diverse audio data, the model excels at encoding and reconstructing all audio domains, including speech, sound effects, and music.
*   **Unified Semantic-Acoustic Representation**: While achieving state-of-the-art reconstruction quality, Cat produces discrete tokens that are "semantic-rich," making them ideal for downstream tasks like speech understanding (ASR) and generation (TTS).
*   **Fully Trained From Scratch**: Cat does not rely on any pretrained encoders (such as HuBERT or Whisper) or distillation from teacher models. All representations are learned autonomously from raw data.
*   **End-to-End Joint Optimization**: All components—including the encoder, quantizer, decoder, discriminator, and a decoder-only LLM for semantic alignment—are optimized jointly in a single unified training pipeline.

**Summary:**
By combining a simple, scalable architecture with massive-scale data, the Cat architecture overcomes the bottlenecks of traditional audio tokenizers. It provides a robust, high-fidelity, and semantically grounded interface for the next generation of native audio foundation models.



This repository is the official implementation of MOSS-Audio-Tokenizer.

<br>
<p align="center">
    <img src="images/arch.png" width="95%"> <br>
    Architecture of MOSS-Audio-Tokenizer
</p>
<br>

## Quick Link
- [Introduction](#introduction)
- [Release](#release)
- [Model List](#model-list)
  - [MOSS-Audio-Tokenizer](#moss-audio-tokenizer)
  - [MOSS-TTS Family](#moss-tts-family)
- [HuggingFace (PyTorch)](#huggingface-pytorch)
  - [Installation](#installation)
  - [Usage](#usage)
- [ONNX Runtime](#onnx-runtime)
  - [Installation](#installation-1)
  - [Usage](#usage-1)
- [Quick Start](#quick-start)
  - [Loading Model (HuggingFace)](#loading-model-huggingface)
  - [Testing Model](#testing-model)
- [Evaluation Metrics](#evaluation-metrics)
  - [LibriSpeech Speech Metrics](#librispeech-speech-metrics-moss-audio-tokenizer-vs-open-source-tokenizers)
- [Citation](#citation)
- [License](#license)

## Release
- [2026/6/16] 📊 Released **MOSS-Audio-Tokenizer-Eval**, an objective reconstruction evaluation toolkit for audio tokenizers, neural codecs, audio VAEs, and vocoders. It supports MOSS-Audio-Tokenizer, MOSS-Audio-Tokenizer-v2, and MOSS-Audio-Tokenizer-Nano evaluation with configurable RVQ layers and standard reconstruction metrics. See the [MOSS-Audio-Tokenizer-Eval GitHub repository](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer-Eval.git) for details.
- [2026/6/7] 🚀 Released **MOSS-Audio-Tokenizer-v2**, the 48kHz stereo audio tokenizer used by the MOSS-TTS-Local-Transformer-v1.5 model. The model is available on [Hugging Face](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2), and [ModelScope](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer-v2).
- [2026/5/6] 🎉 Added **MLX Audio** support for **MOSS-TTS** and **MOSS-Audio-Tokenizer**. Visit the [MLX Audio GitHub repository](https://github.com/Blaizzy/mlx-audio) for details.
- [2026/4/27] 📊 Released the evaluation results for **MOSS-Audio-Tokenizer-Nano**. For details, please see the [MOSS-TTS-Nano evaluation metrics](https://github.com/OpenMOSS/MOSS-TTS-Nano#evaluation-metrics).
- [2026/4/13] 🚀 Released **MOSS-Audio-Tokenizer-Nano**, an ultra-lightweight ~20M-parameter audio tokenizer with native **48kHz stereo** input and output. The model is available on [Hugging Face](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano). For more details, please refer to the [MOSS-TTS-Nano GitHub repository](https://github.com/OpenMOSS/MOSS-TTS-Nano).
- [2026/3/4] 🚀 Added **ONNX Runtime** and **TensorRT** inference backends for MOSS-Audio-Tokenizer, enabling high-performance deployment without PyTorch dependency. See `onnx/` and `trt/` directories for details. We also provide conversion scripts (`onnx/export_onnx.py`) for community reference.
- [2026/2/12] 🌟 We released the technical report: **MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models**. Read the [paper](https://arxiv.org/abs/2602.10934).
- [2026/2/10] 🎉 Released **MOSS-TTS Family**. Please refer to our [website](https://www.moss-ai.com/models/moss-tts) for details; models and docs can be found in the [MOSS-TTS GitHub repository](https://github.com/OpenMOSS/MOSS-TTS).
- [2026/2/9] 🔥 We released code and checkpoints of MOSS-Audio-Tokenizer. Check out the [GitHub repository](https://github.com/OpenMOSS/MOSS-Audio-Tokenizer), [Hugging Face weights](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer), and [ModelScope weights](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer).

## Model List

> For MOSS‑TTS Family models and docs, visit the GitHub repos: https://github.com/OpenMOSS/MOSS-TTS and https://github.com/OpenMOSS/MOSS-TTS-Nano

### MOSS-Audio-Tokenizer
| Model | Sampling Rate | Channels | Hugging Face | ModelScope |
|:-----:|:-------------:|:--------:|:------------:|:----------:|
| **MOSS-Audio-Tokenizer** | 24kHz | 1 channel (mono) | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer) |
| **MOSS-Audio-Tokenizer (ONNX Runtime)** | 24kHz | 1 channel (mono) | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer-ONNX) |
| **MOSS-Audio-Tokenizer-v2** | 48kHz | 2 channels (stereo) | [![Hugging Face](https://img.shields.io/badge/Huggingface-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-v2) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer-v2) |
| **MOSS-Audio-Tokenizer-Nano** | 48kHz | 2 channels (stereo) | [![Hugging Face](https://img.shields.io/badge/Huggingface-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano) | [![ModelScope](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-Audio-Tokenizer-Nano) |


### MOSS-TTS Family
| Model | Hugging Face | ModelScope |
|:-----:|:---------------:|:----------:|
| **MOSS-TTS** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTS) |
| **MOSS-TTS-v1.5** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTS-v1.5) |
| **MOSS-TTS-Nano** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/collections/OpenMOSS-Team/MOSS-TTS-Nano) |
| **MOSS-TTS-Local-Transformer** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTS-Local-Transformer) |
| **MOSS-TTS-Local-Transformer-v1.5** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTS-Local-Transformer-v1.5) |
| **MOSS-TTSD** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTSD-v1.0) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTSD-v1.0) |
| **MOSS-TTS-Realtime** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Realtime) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-TTS-Realtime) |
| **MOSS-VoiceGenerator** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-VoiceGenerator) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-VoiceGenerator) |
| **MOSS-SoundEffect** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-SoundEffect) |
| **MOSS-SoundEffect-v2.0** | [![HF](https://img.shields.io/badge/HuggingFace-Model-orange?logo=huggingface)](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) | [![MS](https://img.shields.io/badge/ModelScope-Model-7B61FF?logo=modelscope&logoColor=white)](https://modelscope.cn/models/openmoss/MOSS-SoundEffect-v2.0) |

## HuggingFace (PyTorch)

### Installation

```bash
# Clone the repository
git clone https://github.com/OpenMOSS/MOSS-Audio-Tokenizer.git
cd MOSS-Audio-Tokenizer

# Install dependencies
conda create -n moss-audio-tokenizer python=3.10 -y
conda activate moss-audio-tokenizer
pip install -r requirements.txt
```

### Usage

#### Reconstruction

```python
import torch
from transformers import AutoModel
import torchaudio

repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()

wav, sr = torchaudio.load('demo/demo_gt.wav')
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
wav = wav.unsqueeze(0)
enc = model.encode(wav, return_dict=True)
print(f"enc.audio_codes.shape: {enc.audio_codes.shape}")
dec = model.decode(enc.audio_codes, return_dict=True)
print(f"dec.audio.shape: {dec.audio.shape}")
wav = dec.audio.squeeze(0)
torchaudio.save("demo/demo_rec.wav", wav, sample_rate=model.sampling_rate)

# Decode using only the first 8 layers of the RVQ
dec_rvq8 = model.decode(enc.audio_codes[:8], return_dict=True)
wav_rvq8 = dec_rvq8.audio.squeeze(0)
torchaudio.save("demo/demo_rec_rvq8.wav", wav_rvq8, sample_rate=model.sampling_rate)
```

#### MOSS-Audio-Tokenizer-v2 or MOSS-Audio-Tokenizer-Nano Reconstruction (48kHz Stereo)

```python
import torch
from transformers import AutoModel
import torchaudio

repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
# repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).to(device).eval()

wav, sr = torchaudio.load("demo/demo_gt.wav")
if sr != model.sampling_rate:
    wav = torchaudio.functional.resample(wav, sr, model.sampling_rate)
if wav.shape[0] == 1:
    wav = wav.repeat(model.config.number_channels, 1)
elif wav.shape[0] > model.config.number_channels:
    wav = wav[: model.config.number_channels]

input_length = wav.shape[-1]

with torch.inference_mode():
    enc = model.encode(wav.unsqueeze(0).to(device), return_dict=True)
    dec = model.decode(enc.audio_codes, return_dict=True)

audio = dec.audio[..., :input_length]
torchaudio.save("demo/demo_rec_v2.wav", audio.squeeze(0).cpu(), sample_rate=model.sampling_rate)
print(f"enc.audio_codes.shape: {enc.audio_codes.shape}")
```

#### Streaming

`MossAudioTokenizerModel.encode` and `MossAudioTokenizerModel.decode` support simple streaming via a `chunk_duration` argument.

- `chunk_duration` is expressed in seconds.
- It must be <= `MossAudioTokenizerConfig.causal_transformer_context_duration`.
- `chunk_duration * MossAudioTokenizerConfig.sampling_rate` must be divisible by `MossAudioTokenizerConfig.downsample_rate`.
- Streaming chunking only supports `batch_size=1`.

```python
import torch
from transformers import AutoModel

repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer"
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()
audio = torch.randn(1, 1, 3200)  # dummy waveform

# 0.08s @ 24kHz = 1920 samples, divisible by downsample_rate=1920
enc = model.encode(audio, return_dict=True, chunk_duration=0.08)
dec = model.decode(enc.audio_codes, return_dict=True, chunk_duration=0.08)
```

For MOSS-Audio-Tokenizer-v2 or MOSS-Audio-Tokenizer-Nano, use 48kHz stereo input and output:

```python
import torch
from transformers import AutoModel

repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
# repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).to(device).eval()
audio = torch.randn(1, 2, 48000 * 6, device=device)

with torch.inference_mode():
    enc = model.encode(audio, return_dict=True, chunk_duration=0.08)
    dec = model.decode(enc.audio_codes, return_dict=True, chunk_duration=0.08)
```

## ONNX Runtime

### Installation

```bash
# From repository root
mkdir weights
cd weights
git clone https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX
cd -

# CPU version
pip install onnxruntime librosa soundfile

# GPU version (CUDA/TensorRT)
pip install onnxruntime-gpu librosa soundfile
```

### Usage

```python
import sys
sys.path.append(".")
from pathlib import Path

import librosa
import soundfile as sf
from onnx.inference import OnnxAudioTokenizer

model = OnnxAudioTokenizer(
    encoder_path=Path("weights/MOSS-Audio-Tokenizer-ONNX/encoder.onnx"),
    decoder_path=Path("weights/MOSS-Audio-Tokenizer-ONNX/decoder.onnx"),
    n_quantizers=32,
    use_gpu=True,
)

wav, sr = sf.read("demo/demo_gt.wav")
if sr != model.sample_rate:
    wav = librosa.resample(wav, orig_sr=sr, target_sr=model.sample_rate)
if wav.ndim > 1:
    wav = wav.mean(axis=1)

# Encode: audio -> discrete codes
audio_codes = model.encode(wav, n_quantizers=32)
print(f"audio_codes.shape: {audio_codes.shape}")  # (T', 32)

# Decode: full 32 RVQ layers
reconstructed = model.decode(audio_codes, n_quantizers=32)
sf.write("demo/demo_rec_onnx.wav", reconstructed, model.sample_rate)

# Decode: only first 8 RVQ layers (lower bitrate)
reconstructed_rvq8 = model.decode(audio_codes, n_quantizers=8)
sf.write("demo/demo_rec_onnx_rvq8.wav", reconstructed_rvq8, model.sample_rate)
```

## Quick Start

### Loading Model (HuggingFace)
```python
from transformers import AutoModel
model = AutoModel.from_pretrained("OpenMOSS-Team/MOSS-Audio-Tokenizer", trust_remote_code=True).eval()
```

For the 48kHz stereo tokenizer MOSS-Audio-Tokenizer-v2 and MOSS-Audio-Tokenizer-Nano:

```python
from transformers import AutoModel
repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-v2"
# repo_id = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
model = AutoModel.from_pretrained(repo_id, trust_remote_code=True).eval()
```

### Testing Model

#### HuggingFace
```bash
conda activate moss-audio-tokenizer
cd MOSS-Audio-Tokenizer
python demo/test_reconstruction.py
```

#### ONNX Runtime
Run the ONNX code in the section above (ONNX Runtime -> Usage).

## Evaluation Metrics

The table below compares the reconstruction quality of open-source audio tokenizers with MOSS-Audio-Tokenizer on speech and audio/music data.

- Speech metrics are evaluated on LibriSpeech test-clean (English) and AISHELL-2 (Chinese), reported as EN/ZH.
- Audio metrics are evaluated on the AudioSet evaluation subset, while music metrics are evaluated on MUSDB, reported as audio/music.
- STFT-Dist. denotes the STFT distance.
- Higher is better for speech metrics, while lower is better for audio/music metrics (Mel-Loss, STFT-Dist.).
- Nvq denotes the number of quantizers.

<br>
<p align="center">
    <img src="images/reconstruct_comparison_table.png" width="95%"> <br>
    Reconstruction quality comparison of open-source audio tokenizers on speech and audio/music data.
</p>
<br>

### LibriSpeech Speech Metrics (MOSS-Audio-Tokenizer vs. Open-source Tokenizers)

The plots below compare our MOSS-Audio-Tokenizer model with other open-source speech tokenizers on the LibriSpeech dataset, evaluated with SIM, STOI, PESQ-NB, and PESQ-WB (higher is better).
We control the bps of the same model by adjusting the number of RVQ codebooks used during inference.

<br>
<p align="center">
    <img src="images/metrics_on_librispeech_test_clean.png" width="100%"> <br>
</p>
<br>



## Citation
If you use this code or result in your paper, please cite our work as:
```tex
@misc{gong2026mossaudiotokenizerscalingaudiotokenizers,
      title={MOSS-Audio-Tokenizer: Scaling Audio Tokenizers for Future Audio Foundation Models}, 
      author={Yitian Gong and Kuangwei Chen and Zhaoye Fei and Xiaogui Yang and Ke Chen and Yang Wang and Kexin Huang and Mingshu Chen and Ruixiao Li and Qingyuan Cheng and Shimin Li and Xipeng Qiu},
      year={2026},
      eprint={2602.10934},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2602.10934}, 
}
```


## License
MOSS-Audio-Tokenizer is released under the Apache 2.0 license.

## Star History
[![Star History Chart](https://api.star-history.com/svg?repos=OpenMOSS/MOSS-Audio-Tokenizer&type=date&legend=top-left)](https://www.star-history.com/#OpenMOSS/MOSS-Audio-Tokenizer&type=date&legend=top-left)
