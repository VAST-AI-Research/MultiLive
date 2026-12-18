# Third-Party Licenses and Attributions

MultiLive is licensed under the Apache License, Version 2.0 (see [`LICENSE`](LICENSE)) and builds upon the following open-source projects. Files derived from upstream repositories retain their original copyright headers and have been modified for MultiLive multi-view video distillation and inference.

---

## 1. NVIDIA FastGen (Apache-2.0)
- Source: https://github.com/NVlabs/FastGen
- Scope: Training framework, FSDP2 utilities, DMD2 base classes, and Wan network wrappers under `multilive/` and `train.py` (modified for MultiLive dual-teacher multi-view distillation, action conditioning, and standalone inference).
- License: Apache License, Version 2.0 (see [`LICENSE`](LICENSE)).

## 2. CompVis Latent Diffusion (MIT)
- Source: https://github.com/CompVis/latent-diffusion (`ldm/lr_scheduler.py`)
- Scope: `LambdaWarmUpCosineScheduler` and `LambdaWarmUpCosineScheduler2` in `multilive/utils/lr_scheduler.py`.
- License:

```text
MIT License

Copyright (c) 2022 Machine Vision and Learning Group, LMU Munich

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 3. PRoPE & Wan 2.1 / 2.2 (Apache-2.0)
- PRoPE: https://github.com/liruilong940607/prope (projective positional encoding concepts adapted in `multilive/networks/Wan/prope_processor.py`).
- Wan 2.1 / 2.2: https://github.com/Wan-Video/Wan2.1 (base video diffusion backbones, VAE, and T5 text encoders loaded via Diffusers).
