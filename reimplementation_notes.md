
## 5) Reimplementations and your environment

**Reimplementations:** I have no record of an earlier search in this session. I just searched and found  **no public code** , only paper mirrors ([arXiv](https://arxiv.org/abs/2102.01980v2), [PapersWithCode](https://cs.paperswithcode.com/paper/a-deep-learning-model-for-gas-storage), [sotaverified](https://sotaverified.org/papers/a-deep-learning-model-for-gas-storage), [MaRDI](https://portal.mardi4nfdi.de/wiki/Publication:2064630)). Even if code turned up, the Axpo data would not be in it. The closest public relative is the [Deep Hedging](https://github.com/hansbuehler/deephedging) code by Buehler et al. (another group in your seminar is presenting that paper).

**CUDA 13.3 vs `cu126`: it's not a problem.**

* `nvidia-smi` shows the **maximum** CUDA version your **driver** supports. Drivers are backward compatible.
* PyTorch's `cu126` wheel  **ships its own CUDA 12.6 runtime** . The CUDA toolkit you installed is never used by pip-installed PyTorch.
* Your RTX 2060 is supported by the cu126 builds. Slide 9 also says "the CUDA version may differ".

Recommended setup with `uv`, which can install the exact Python version:

```powershell
winget install astral-sh.uv
cd "C:\Users\patri\Desktop\CERI\CERI - Echange allemagne\LMU - Cours\FinMath"
uv venv --python 3.12.12 .venv
.venv\Scripts\activate
uv pip install numpy==2.0.2 scipy==1.16.3 matplotlib==3.10.0
uv pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print `2.9.0+cu126 True`.

Two practical notes:

* The model is tiny (about 1000 parameters, a batch of 64). A  **CPU may actually be as fast as your GPU** , because 351 sequential tiny steps are dominated by overhead. Write the code to run on either device; that also makes it easier for your teacher to run.
* From the slides: you present on **21 Dec** with Gabriel Weindauer, and the report (at least 8 pages), code ZIP and slides are due  **11 Dec, 23:59** . I saved these deadlines and the required versions to memory.

Once the environment is set up, tell me and we'll start with the price simulator.
