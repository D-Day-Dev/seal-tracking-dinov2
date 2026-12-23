# Changes from upstream FeatUp

This is a trimmed copy of [mhamilton723/FeatUp](https://github.com/mhamilton723/FeatUp) (MIT license, see `LICENSE`), modified so it installs and runs on machines without an NVIDIA GPU (tested on an Apple Silicon Mac).

1. **`setup.py`**: removed the `CUDAExtension` build. Only the C++ CPU extension is compiled.
2. **`featup/adaptive_conv_cuda/adaptive_conv.py`**:
   - the CUDA extension import is optional (`cuda_impl = None` when it is not built);
   - the CPU forward pass uses a vectorized PyTorch version (`_adaptive_conv_forward_cpu`) instead of the reference C++ loop. It gives the same output (checked with `torch.allclose` against the C++ version) and is over 100x faster: about 6 s instead of more than 10 minutes for one 448x448 image.
3. **`hubconf.py`**: pretrained weights are loaded with `map_location="cpu"`, because the checkpoint was saved on a GPU.
4. Removed the sample images, demo notebook, Gradio app and test script, which this project does not use.

Install with:

```bash
pip install --no-build-isolation ./third_party/FeatUp
```
