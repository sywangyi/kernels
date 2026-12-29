#include <torch/library.h>
#include <torch/torch.h>

#include <optional>

#include "registration.h"

torch::Tensor deepklox_moe_probe(const torch::Tensor& input);

namespace flash_xpu {
void moe_softmax_topk(at::Tensor&, at::Tensor&, at::Tensor&, int, bool,
                      const std::optional<at::Tensor>&);
}

void deepklox_moe_softmax_topk(at::Tensor weights, at::Tensor indices,
                              at::Tensor gating_output) {
  flash_xpu::moe_softmax_topk(weights, indices, gating_output, 0, true, std::nullopt);
}

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("probe(Tensor input) -> Tensor");
  ops.def("moe_softmax_topk(Tensor(a!) weights, Tensor(b!) indices, Tensor gating_output) -> ()");
  ops.impl("probe", torch::kXPU, &deepklox_moe_probe);
  ops.impl("moe_softmax_topk", torch::kXPU, &deepklox_moe_softmax_topk);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)