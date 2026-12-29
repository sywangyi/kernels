#include <torch/torch.h>

torch::Tensor deepklox_moe_probe(const torch::Tensor& input) {
  TORCH_CHECK(input.device().is_xpu(), "input must be on XPU");
  return input;
}