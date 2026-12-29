#include <torch/library.h>
#include <torch/torch.h>

#include <optional>
#include <tuple>

#include "registration.h"

torch::Tensor deepklox_probe(const torch::Tensor& input);

namespace flash_xpu {
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fwd_fa3(
    at::Tensor, at::Tensor, at::Tensor, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<int64_t>,
    std::optional<int64_t>, std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<at::Tensor>, std::optional<at::Tensor>,
    std::optional<at::Tensor>, std::optional<double>, std::optional<at::Tensor>,
    bool, int64_t, int64_t, int64_t, double, bool, std::optional<at::Tensor>,
    int64_t, std::optional<bool>, int64_t, bool);
}

torch::Tensor deepklox_mha_prefill(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const torch::Tensor& cu_seqlens_q, const torch::Tensor& cu_seqlens_k,
    int64_t max_seqlen_q, int64_t max_seqlen_k, bool causal) {
  auto [output, softmax_lse, output_accum, lse_accum] = flash_xpu::fwd_fa3(
      q, k, v, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      cu_seqlens_q, cu_seqlens_k, std::nullopt, std::nullopt, std::nullopt,
      max_seqlen_q, max_seqlen_k, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, std::nullopt, causal, -1, -1, 0, 0.0,
      true, std::nullopt, 0, std::nullopt, 0, false);
  return output;
}

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("probe(Tensor input) -> Tensor");
  ops.def("mha_prefill(Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, int max_seqlen_q, int max_seqlen_k, bool causal) -> Tensor");
  ops.impl("probe", torch::kXPU, &deepklox_probe);
  ops.impl("mha_prefill", torch::kXPU, &deepklox_mha_prefill);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)