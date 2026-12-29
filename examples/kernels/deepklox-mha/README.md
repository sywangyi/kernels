# DeepKLOX MHA example

This example exercises the DeepKLOX provider with the public Xe3P/CRI MHA
varlen prefill kernel (BF16, head dimension 128, nonpaged). It needs an Intel XPU with CRI
support, a matching oneAPI/PyTorch XPU toolchain, and the dependencies listed
by the pinned DeepKLOX source. The local `xattention` Xe5 checkout is not a
substitute for this source.

Nix builds use the separately built DeepKLOX XPU package, specialized from
`[general.xpu.deepklox]` in `build.toml`. The local CMake workflow below still
builds DeepKLOX from source.

From the `kernels` repository root, with `kernel-builder` available from the
current workspace, `patchelf` on PATH, and the XPU environment active:

```sh
kernel-builder create-pyproject examples/kernels/deepklox-mha
cmake -S examples/kernels/deepklox-mha -B examples/kernels/deepklox-mha/cmake-build \
  -G Ninja -DGPU_LANG=SYCL -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build examples/kernels/deepklox-mha/cmake-build --target local_install
python3 -m pytest -q examples/kernels/deepklox-mha/tests/test_attention.py
```

The `local_install` target writes the extension, DeepKLOX package, and
`metadata.json` under `examples/kernels/deepklox-mha/build/<variant>/`. The
test loads that variant and compares the output with PyTorch attention. A
configured CMake project alone is not a usable variant.
The `python-files` and `libraries` lists in `build.toml` select the DeepKLOX
interfaces and native libraries installed alongside the `_C` extension. Each
new DeepKLOX kernel must declare its own interface files (including imported
helpers) and libraries. The generated `deepklox/__init__.py` loads the native
extension; import functions directly from their selected interface modules.
Reinstalling removes unchanged upstream files left by earlier whole-package
installs but preserves locally modified files.

The `[general.xpu.deepklox]` section selects the public source's CRI target,
MHA groups, head dimensions, dtypes, and varlen/paged specializations. Its
build folder keeps the standard XPU variant name without an architecture tag.
The XPU build metadata does not declare an architecture: a single binary may
support multiple devices. The loader does not reject EXI based on metadata;
DeepKLOX itself checks device support when its kernels run. Neither the build
nor the test can validate DeepKLOX numerics on EXI.