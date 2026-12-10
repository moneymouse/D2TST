"""Fast synthetic correctness checks; these are not experiment results.

Run: python tests_model_variants.py --project-root /path/to/MulSTE
Requires torch and the imports required by that project's model module.
No real dataset, pretrained download, GPU or original-source edit is needed.
"""

import argparse
import hashlib
from pathlib import Path
from types import SimpleNamespace

import torch

from model_variants import (
    CachedEFR, PriorWeightedGAT, _load_original_module,
    _resize_node_embeddings, build_model, enable_fast_prediction,
)


def config():
    return SimpleNamespace(
        M=2, hidden_dim=4, input_dim=4,
        feature_seq_len=3, target_seq_len=2,
        selected_M_d=2, selected_M_s=2, selected_M_ab=2,
        m_args_list_d=[0, 1], m_args_list_s=[0, 1], m_args_list_ab=[0, 1],
    )


def source_kwargs(cfg):
    return dict(
        vars(cfg), fine_tuned_bert_path=None,
        with_or_without_interaction="with_interaction", with_or_without_event="with_event",
    )


def fake_cls(tokens):
    """Deterministic stand-in to test cache/backbone equivalence, not accuracy."""
    offsets = torch.arange(768, device=tokens.device, dtype=torch.float32) * 0.003
    return torch.sin(tokens[..., 0].float().unsqueeze(-1) * 0.1 + offsets)


class OnTheFlyEFR(CachedEFR):
    def forward(self, input_ids, attention_mask=None):
        daily, point = input_ids
        return super().forward((fake_cls(daily), fake_cls(point)), attention_mask)


def common_inputs(nodes=5):
    cfg = config()
    batch, steps = 2, cfg.feature_seq_len
    adj = torch.rand(cfg.M, nodes, nodes)
    adj /= adj.sum(-1, keepdim=True)
    return dict(
        adj=adj,
        inputs_d=torch.randn(batch, steps, nodes, 1),
        inputs_s=torch.randn(batch, steps, nodes, 1),
        inputs_outbreak=torch.randn(batch, steps, nodes, 1),
        with_or_without_interaction="with_interaction", with_or_without_event="with_event",
        daily_EFR=torch.randn(batch, steps, 768),
        daily_EFR_mask=torch.ones(batch, steps, 1),
        point_EFR=torch.randn(batch, steps, nodes, 768),
        point_EFR_mask=torch.ones(batch, steps, nodes, 1),
    )


def test_baseline_is_source_with_cached_features(project_root):
    cfg, nodes = config(), 5
    original, _ = _load_original_module(project_root)
    original.EFR_Bert = OnTheFlyEFR
    torch.manual_seed(938)
    source_model = original.MulSTE(**source_kwargs(cfg))
    _resize_node_embeddings(source_model, original, nodes)
    torch.manual_seed(938)
    cached_model = build_model(project_root, nodes, cfg)
    source_params, cached_params = source_model.state_dict(), cached_model.state_dict()
    assert source_params.keys() == cached_params.keys()
    for key in source_params:
        torch.testing.assert_close(source_params[key], cached_params[key], rtol=0, atol=0)
    inputs = common_inputs(nodes)
    inputs["daily_EFR"] = torch.randint(1, 20, (2, cfg.feature_seq_len, 4))
    inputs["point_EFR"] = torch.randint(1, 20, (2, cfg.feature_seq_len, nodes, 4))
    cached_inputs = dict(inputs)
    cached_inputs["daily_EFR"] = fake_cls(inputs["daily_EFR"])
    cached_inputs["point_EFR"] = fake_cls(inputs["point_EFR"])
    source_outputs = source_model(**inputs)
    cached_outputs = cached_model(**cached_inputs)
    for left, right in zip(source_outputs, cached_outputs):
        torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_gat_preserves_graph_support_and_weights():
    layer = PriorWeightedGAT(3, 2)
    with torch.no_grad():
        layer.attention_left.zero_()
        layer.attention_right.zero_()
    adj = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 4.0], [0.0, 0.0, 0.0]])
    x = torch.randn(2, 3, 3)
    attention = layer.attention_weights(adj, x @ layer.weights)
    expected = adj / adj.sum(-1, keepdim=True).clamp_min(1)
    torch.testing.assert_close(attention, expected.unsqueeze(0).expand(2, -1, -1))
    assert torch.count_nonzero(attention[:, ~adj.bool()]) == 0
    assert torch.isfinite(layer(adj, x)).all()
    try:
        layer(-torch.eye(3), x)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative graph weights must not be silently discarded")


class CountingPriorWeightedGAT(PriorWeightedGAT):
    def __init__(self, input_dim, output_dim):
        super().__init__(input_dim, output_dim)
        self.validation_calls = 0

    def _assert_finite_nonnegative(self, adj):
        self.validation_calls += 1
        super()._assert_finite_nonnegative(adj)


class UncachedPriorWeightedGAT(PriorWeightedGAT):
    def _validate_graph(self, adj):
        self._assert_finite_nonnegative(adj)


def test_gat_validation_cache_invalidation(include_cuda=False):
    layer = CountingPriorWeightedGAT(3, 2)
    x = torch.randn(2, 3, 3)
    graphs = torch.rand(2, 3, 3) + 0.1
    state_keys = set(layer.state_dict())
    layer(graphs[0], x)
    assert layer.validation_calls == 1
    # MGAC passes a newly created adj[m] view on every call. Its Python id
    # changes, while storage, layout and the shared version counter do not.
    for _ in range(3):
        layer(graphs[0], x)
    assert layer.validation_calls == 1
    assert layer._validated_graph_reference.data_ptr() == graphs[0].data_ptr()
    assert set(layer.state_dict()) == state_keys
    graphs[0, 0, 1] += 0.2
    layer(graphs[0], x)
    assert layer.validation_calls == 2
    # A different graph slice and a same-shaped clone must both miss the cache.
    layer(graphs[1], x)
    assert layer.validation_calls == 3
    clone = graphs[1].clone()
    layer(clone, x)
    assert layer.validation_calls == 4
    layer(clone.t(), x)
    assert layer.validation_calls == 5  # same pointer/shape, different stride
    try:
        layer(clone[:2, :2], x)
    except ValueError:
        pass
    else:
        raise AssertionError("A warm cache must not bypass the shape check")
    for invalid in (-1.0, float("nan"), float("inf")):
        # Warm on a fresh valid graph before mutating its shared parent in place.
        candidate = torch.ones(2, 3, 3)
        layer(candidate[0], x)
        candidate[0, 0, 0] = invalid
        try:
            layer(candidate[0], x)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Cached graph mutation to {invalid} escaped validation")
    # Changing dtype invalidates validation without adding persistent state.
    dtype_layer = CountingPriorWeightedGAT(3, 2)
    dtype_graph = torch.eye(3)
    dtype_layer(dtype_graph, x)
    dtype_layer.double()
    dtype_layer(dtype_graph.double(), x.double())
    assert dtype_layer.validation_calls == 2
    # Adjacencies participating in autograd are always checked.
    grad_graph = torch.eye(3).requires_grad_()
    grad_layer = CountingPriorWeightedGAT(3, 2)
    grad_layer(grad_graph, x)
    grad_layer(grad_graph, x)
    assert grad_layer.validation_calls == 2
    assert grad_layer._validated_graph_reference is None
    # Inference tensors have no readable version counter and must fall back.
    inference_layer = CountingPriorWeightedGAT(3, 2)
    with torch.inference_mode():
        inference_graph = torch.eye(3)
        inference_layer(inference_graph, x)
        inference_layer(inference_graph, x)
    assert inference_layer.validation_calls == 2
    assert inference_layer._validated_graph_reference is None
    restored = CountingPriorWeightedGAT(3, 2)
    restored.load_state_dict(layer.state_dict())
    assert restored._validated_graph_key is None
    assert restored._validated_graph_reference is None
    restored(graphs[0], x)
    assert restored.validation_calls == 1
    if include_cuda and torch.cuda.is_available():
        # Explicitly opt in: default synthetic tests never touch live GPUs.
        device_layer = CountingPriorWeightedGAT(3, 2)
        device_graph = torch.eye(3)
        device_layer(device_graph, x)
        device_layer.cuda()
        device_layer(device_graph.cuda(), x.cuda())
        assert device_layer.validation_calls == 2


def test_gat_cached_validation_output_and_gradient_equivalence():
    cached = CountingPriorWeightedGAT(3, 2)
    uncached = UncachedPriorWeightedGAT(3, 2)
    uncached.load_state_dict(cached.state_dict())
    graph = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 4.0], [0.0, 0.0, 0.0]])
    for mutation in (False, False, True):
        if mutation:
            graph[0, 1] = 0.0
            graph[1, 0] = 2.0
        cached.zero_grad(set_to_none=True)
        uncached.zero_grad(set_to_none=True)
        cached_x = torch.randn(2, 3, 3, requires_grad=True)
        uncached_x = cached_x.detach().clone().requires_grad_()
        actual, expected = cached(graph, cached_x), uncached(graph, uncached_x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        target = torch.randn_like(expected)
        (actual - target).square().mean().backward()
        (expected - target).square().mean().backward()
        torch.testing.assert_close(cached_x.grad, uncached_x.grad, rtol=1e-6, atol=1e-6)
        reference_parameters = dict(uncached.named_parameters())
        for name, parameter in cached.named_parameters():
            torch.testing.assert_close(
                parameter.grad, reference_parameters[name].grad, rtol=1e-6, atol=1e-6
            )
    assert cached.validation_calls == 2  # initial validation and after mutation
    # A trainable adjacency bypasses the cache, preserving its own gradients.
    cached.zero_grad(set_to_none=True)
    uncached.zero_grad(set_to_none=True)
    cached_graph = (torch.rand(3, 3) + 0.2).requires_grad_()
    reference_graph = cached_graph.detach().clone().requires_grad_()
    x = torch.randn(2, 3, 3)
    actual, expected = cached(cached_graph, x), uncached(reference_graph, x)
    actual.square().mean().backward()
    expected.square().mean().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(cached_graph.grad, reference_graph.grad, rtol=1e-6, atol=1e-6)


def test_variants_forward_backward_and_reload(project_root):
    cfg = config()
    for variant in ("baseline", "gat", "graph_lstm", "fusion_concat", "fusion_late"):
        torch.manual_seed(174)
        model = build_model(project_root, 5, cfg, variant)
        inputs = common_inputs()
        if variant.startswith("fusion_"):
            inputs["daily_EFR"] = torch.cat((inputs["daily_EFR"], torch.zeros(2, 3, 1)), -1)
            inputs["point_EFR"] = torch.randn(2, 3, 5, 2)
        counts, cells_seen, handles = {}, {}, []
        if variant == "graph_lstm":
            for name in ("mgacru_cell_d", "mgacru_cell_s", "mgacru_cell_ab"):
                counts[name], cells_seen[name] = 0, []

                def record(module, args, output, name=name):
                    counts[name] += 1
                    cells_seen[name].append(args[2][1].detach().clone())

                handles.append(getattr(model, name).register_forward_hook(record))
        outputs = model(**inputs)
        assert len(outputs) == 14
        assert outputs[0].shape == outputs[1].shape == (2, 2, 5, 1)
        assert all(torch.isfinite(value).all() for value in outputs)
        if variant == "graph_lstm":
            assert all(count == cfg.feature_seq_len for count in counts.values())
            for name, states in cells_seen.items():
                assert torch.count_nonzero(states[0]) == 0, name
                assert torch.count_nonzero(states[1]) > 0, name
            for handle in handles:
                handle.remove()
            # A new batch starts with fresh h,c; the module holds no stale state.
            again = model(**inputs)
            for first, second in zip(outputs, again):
                torch.testing.assert_close(first, second, rtol=0, atol=0)
        loss = outputs[0].square().mean() + outputs[1].square().mean()
        loss.backward()
        active_gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert active_gradients and all(torch.isfinite(g).all() for g in active_gradients)
        assert any(torch.count_nonzero(g) for g in active_gradients)
        if variant == "graph_lstm":
            assert model.mgacru_cell_ab.linear_gates.weights.grad.abs().sum() > 0
            assert model.mgacru_cell_ab.linear_candidate.weights.grad.abs().sum() > 0
        restored = build_model(project_root, 5, cfg, variant)
        restored.load_state_dict(model.state_dict())
        for before, after in zip(outputs, restored(**inputs)):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        print(f"PASS {variant}: forward, finite gradients, state_dict reload")


def test_zz_node_resize(project_root):
    cfg = config()
    for variant in ("baseline", "graph_lstm"):
        model = build_model(project_root, 71, cfg, variant)
        embeddings = [value for name, value in model.named_parameters() if name.endswith("full_node_embeddings")]
        assert embeddings and all(value.shape[0] == 71 for value in embeddings)


def test_fast_prediction_and_gradient_equivalence(project_root):
    """A prediction-only loss must preserve every active parameter gradient."""
    cfg = config()
    for variant in ("baseline", "gat", "graph_lstm", "fusion_concat", "fusion_late"):
        torch.manual_seed(608)
        original = build_model(project_root, 5, cfg, variant)
        accelerated = build_model(project_root, 5, cfg, variant)
        accelerated.load_state_dict(original.state_dict())
        old_parameters = {name: value.detach().clone() for name, value in accelerated.named_parameters()}
        enable_fast_prediction(accelerated)
        enable_fast_prediction(accelerated)  # idempotent, including graph_lstm
        assert original.state_dict().keys() == accelerated.state_dict().keys()
        for name, value in accelerated.named_parameters():
            torch.testing.assert_close(value, old_parameters[name], rtol=0, atol=0)
        inputs = common_inputs()
        if variant.startswith("fusion_"):
            flags = torch.randint(0, 2, (2, 3, 1)).float()
            inputs["daily_EFR"] = torch.cat((inputs["daily_EFR"], flags), dim=-1)
            inputs["point_EFR"] = torch.randn(2, 3, 5, 2)
        expected, actual = original(**inputs), accelerated(**inputs)
        for left, right in zip(expected[:2], actual[:2]):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-6)
        # Every full adaptive graph is only a function of node embeddings.
        for index in (3, 5, 7, 9, 11, 13):
            torch.testing.assert_close(expected[index], actual[index], rtol=0, atol=0)
        targets_d, targets_s = torch.randn_like(expected[0]), torch.randn_like(expected[1])
        original_loss = ((expected[0] - targets_d).square().mean()
                         + 0.7 * (expected[1] - targets_s).square().mean())
        fast_loss = ((actual[0] - targets_d).square().mean()
                     + 0.7 * (actual[1] - targets_s).square().mean())
        original_loss.backward()
        fast_loss.backward()
        fast_parameters = dict(accelerated.named_parameters())
        gradient_count = 0
        for name, parameter in original.named_parameters():
            fast_parameter = fast_parameters[name]
            assert (parameter.grad is None) == (fast_parameter.grad is None), name
            if parameter.grad is not None:
                torch.testing.assert_close(parameter.grad, fast_parameter.grad, rtol=1e-6, atol=1e-6)
                gradient_count += 1
        assert gradient_count > 0
        print(f"PASS {variant}: fast predictions and {gradient_count} gradients equivalent; static graphs identical")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--include-cuda-tests", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = args.project_root / "model" / "MulSTE_model.py"
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    test_baseline_is_source_with_cached_features(args.project_root)
    print("PASS baseline: exact source-forward equivalence using synthetic frozen CLS")
    test_gat_preserves_graph_support_and_weights()
    print("PASS GAT: weighted prior, absent edges, empty rows, negative-weight rejection")
    test_gat_validation_cache_invalidation(include_cuda=args.include_cuda_tests)
    print("PASS GAT validity cache: fresh views hit; mutations/layout/type changes miss; safe fallbacks")
    test_gat_cached_validation_output_and_gradient_equivalence()
    print("PASS GAT validity cache: outputs and gradients equal uncached validation")
    test_variants_forward_backward_and_reload(args.project_root)
    test_zz_node_resize(args.project_root)
    print("PASS ZZ: node embeddings resize to 71")
    test_fast_prediction_and_gradient_equivalence(args.project_root)
    assert original_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    print("PASS source model file unchanged; all synthetic checks passed")


if __name__ == "__main__":
    main()
