# DeepKLOX MoE example

This example builds the public DeepKLOX `moe` group for Xe3P/CRI and exposes
its softmax top-k routing operation. The Python wrapper calls an ABI3 Torch
dispatcher backed by DeepKLOX; the example C++ probe checks the XPU input.

From the `kernels` repository root, with `kernel-builder` from this workspace,
`patchelf` on PATH, and an Intel XPU environment active:

```sh
kernel-builder create-pyproject examples/kernels/deepklox-moe
cmake -S examples/kernels/deepklox-moe -B examples/kernels/deepklox-moe/cmake-build \
  -G Ninja -DGPU_LANG=SYCL -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build examples/kernels/deepklox-moe/cmake-build --target local_install
python3 -m pytest -q examples/kernels/deepklox-moe/tests/test_route.py
```

The MoE build links its ABI3 extension against `libdeepklox_core.so` and
packages that library and `libdeepklox_moe_gemm.so`, without DeepKLOX's `_C`.
Installed libraries have project-specific names so the MHA and MoE variants can
be imported together without loading each other's DeepKLOX libraries.
GPU execution requires a CRI-capable device; an EXI simulator cannot validate
the kernel's numerical results.