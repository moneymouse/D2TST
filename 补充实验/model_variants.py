"""Supplementary variants of the current MulSTE implementation.

This module reads model/MulSTE_model.py; it never edits that source file.
Save/reload state_dicts using build_model rather than pickling a model object.

The original forward signature and its 14-value output are retained. Inputs at
the daily_EFR / point_EFR positions are float features, not token IDs:

* baseline, gat, graph_lstm: [B,T,768] and [B,T,N,768], respectively;
* fusion_concat, fusion_late: [B,T,769] (news CLS + original shopping-festival
  flag) and [B,T,N,2] (training-set-standardized outbreak and risk).

Masks are accepted at the existing positions but cached/fusion modules ignore
them. News-only CLS features for fusion must use the same frozen encoder as
the baseline, and must not also contain festival/outbreak/risk template text.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class CachedEFR(nn.Module):
    """Exactly the trainable projection/addition part of the current EFR_Bert."""

    def __init__(self, hidden_dim, encoder_dim=768):
        super().__init__()
        self.encoder_dim = int(encoder_dim)
        self.linear_d = nn.Linear(self.encoder_dim, hidden_dim)
        self.linear_p = nn.Linear(self.encoder_dim, hidden_dim)

    def forward(self, input_ids, attention_mask=None):
        daily, point = input_ids
        if daily.shape[-1] != self.encoder_dim or point.shape[-1] != self.encoder_dim:
            raise ValueError("CachedEFR requires daily and point CLS feature width 768")
        if daily.ndim != 2 or point.ndim != 3 or daily.shape[0] != point.shape[0]:
            raise ValueError("CachedEFR expects daily [B,768], point [B,N,768]")
        return self.linear_p(point) + self.linear_d(daily).unsqueeze(1)


class FusionEFR(nn.Module):
    """Direct fusion with unchanged daily-to-station broadcast alignment.

    concat: concatenate news, category and numeric features then project.
    late: project the three branches independently, learn a global softmax
    weighting over branches and sum them. Neither variant changes the graph,
    recurrent, interaction or decoding components.
    """

    def __init__(self, hidden_dim, mode, festival_categories=2):
        super().__init__()
        if mode not in {"concat", "late"}:
            raise ValueError(mode)
        self.mode = mode
        self.festival_categories = int(festival_categories)
        self.news_linear = nn.Linear(768, hidden_dim)
        self.festival_embedding = nn.Embedding(self.festival_categories, hidden_dim)
        self.numeric_linear = nn.Linear(2, hidden_dim)
        if mode == "concat":
            self.fusion_linear = nn.Linear(3 * hidden_dim, hidden_dim)
        else:
            self.branch_logits = nn.Parameter(torch.zeros(3))

    def forward(self, input_ids, attention_mask=None):
        daily, point = input_ids
        if daily.ndim != 2 or daily.shape[-1] != 769:
            raise ValueError("FusionEFR daily features must be [B,769]: news CLS + festival flag")
        if point.ndim != 3 or point.shape[-1] != 2:
            raise ValueError("FusionEFR point features must be [B,N,2]: standardized outbreak, risk")
        # Invalid category values are deliberately not clamped or rounded away.
        category_float = daily[:, 768]
        category = category_float.long()
        if not torch.equal(category.to(category_float.dtype), category_float):
            raise ValueError("festival flag must contain integer category IDs")
        if torch.any(category < 0) or torch.any(category >= self.festival_categories):
            raise ValueError("festival flag is outside configured category range")
        count = point.shape[1]
        news = self.news_linear(daily[:, :768]).unsqueeze(1).expand(-1, count, -1)
        festival = self.festival_embedding(category).unsqueeze(1).expand(-1, count, -1)
        numeric = self.numeric_linear(point)
        if self.mode == "concat":
            return self.fusion_linear(torch.cat((news, festival, numeric), dim=-1))
        weights = F.softmax(self.branch_logits, dim=0)
        return weights[0] * news + weights[1] * festival + weights[2] * numeric


class PriorWeightedGAT(nn.Module):
    """Single-head additive GAT with the supplied weighted graph as a prior.

    alpha_ij is proportional to A_ij * exp(LeakyReLU(a_l W x_i + a_r W x_j)).
    Zero edges stay absent; no new self-loops are introduced. A completely
    empty adjacency row contributes zero before the bias, like the source GCN.
    Nonnegative weights are required rather than silently discarding signs.
    The return shape, ReLU and bias match the GCN that is being replaced.
    """

    def __init__(self, input_dim, output_dim, bias=0.0):
        super().__init__()
        self._input_dim = int(input_dim)
        self._output_dim = int(output_dim)
        self.weights = nn.Parameter(torch.empty(input_dim, output_dim))
        self.biases = nn.Parameter(torch.full((output_dim,), float(bias)))
        self.attention_left = nn.Parameter(torch.empty(output_dim))
        self.attention_right = nn.Parameter(torch.empty(output_dim))
        nn.init.xavier_uniform_(self.weights)
        nn.init.xavier_uniform_(self.attention_left.unsqueeze(0))
        nn.init.xavier_uniform_(self.attention_right.unsqueeze(0))
        # Ordinary attributes, not buffers: validity caching must not add
        # state_dict entries or change any attention arithmetic. Retaining the
        # tensor keeps its storage alive, preventing a pointer-reuse false hit.
        self._validated_graph_key = None
        self._validated_graph_reference = None

    @staticmethod
    def _graph_validation_key(adj):
        # Trainable graphs and inference tensors without version counters are
        # always checked. The experiment runner supplies an ordinary frozen
        # graph loaded once, with no external/.data writes bypassing PyTorch's
        # version counter. Such writes are deliberately unsupported here.
        if adj.requires_grad:
            return None
        try:
            return (
                adj.device, adj.dtype, tuple(adj.shape), tuple(adj.stride()),
                adj.data_ptr(), adj._version,
            )
        except RuntimeError:
            return None

    def _assert_finite_nonnegative(self, adj):
        if not torch.isfinite(adj).all() or torch.any(adj < 0):
            raise ValueError("PriorWeightedGAT requires finite nonnegative graph weights")

    def _validate_graph(self, adj):
        key = self._graph_validation_key(adj)
        if key is not None and key == self._validated_graph_key:
            return
        self._assert_finite_nonnegative(adj)
        self._validated_graph_key = key
        self._validated_graph_reference = adj if key is not None else None

    def attention_weights(self, adj, transformed):
        if adj.ndim != 2 or adj.shape != (transformed.shape[1], transformed.shape[1]):
            raise ValueError("GAT expects an [N,N] adjacency matching features [B,N,H]")
        self._validate_graph(adj)
        scores = F.leaky_relu(
            (transformed @ self.attention_left).unsqueeze(-1)
            + (transformed @ self.attention_right).unsqueeze(-2),
            negative_slope=0.2,
        )
        support = adj > 0
        log_prior = adj.clamp_min(torch.finfo(adj.dtype).tiny).log()
        scores = (scores + log_prior).masked_fill(~support, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1) * support
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)

    def forward(self, adj, X):
        transformed = X @ self.weights
        weights = self.attention_weights(adj, transformed)
        return F.relu(weights @ transformed + self.biases)


class GraphLSTMCell(nn.Module):
    """LSTM gates and candidate both use the source MGACRULinear operator.

    Inputs and (h,c) are explicit. There is no mutable state on the module.
    Outputs are (h_new, c_new, gate_attention, gate_graph, candidate_attention,
    candidate_graph). Graph-view selection and MGAC paths are unchanged.
    """

    def __init__(self, original, M, selected_M, m_args_list, input_dim, hidden_dim):
        super().__init__()
        self._hidden_dim = int(hidden_dim)
        self.linear_gates = original.MGACRULinear(
            M, selected_M, m_args_list, input_dim, hidden_dim, 3 * hidden_dim, bias=0.0
        )
        self.linear_candidate = original.MGACRULinear(
            M, selected_M, m_args_list, input_dim, hidden_dim, hidden_dim, bias=0.0
        )
        with torch.no_grad():
            self.linear_gates.biases[hidden_dim : 2 * hidden_dim].fill_(1.0)

    def forward(self, adj, inputs, state):
        hidden, cell = state
        gates, gate_attention, gate_graph = self.linear_gates(adj, inputs, hidden)
        candidate, candidate_attention, candidate_graph = self.linear_candidate(adj, inputs, hidden)
        input_gate, forget_gate, output_gate = gates.sigmoid().chunk(3, dim=-1)
        new_cell = forget_gate * cell + input_gate * candidate.tanh()
        new_hidden = output_gate * new_cell.tanh()
        return new_hidden, new_cell, gate_attention, gate_graph, candidate_attention, candidate_graph


def _graph_lstm_forward(
    self, adj, inputs_d, inputs_s, inputs_outbreak,
    with_or_without_interaction, with_or_without_event,
    daily_EFR, daily_EFR_mask, point_EFR, point_EFR_mask,
):
    """Source temporal path with explicit LSTM state and one transition/step.

    The source recurrent cells are evaluated twice per branch to obtain
    diagnostics; only the first call updates state. This implementation uses
    one returned tuple, so LSTM c cannot accidentally advance twice. Residual
    additions act on h (as in the source), while c is carried independently.
    EGIA modifies h only. Decoder uses the pre-EGIA branch outputs, matching
    the source decoder rather than silently switching to the fused states.
    """
    if with_or_without_event != "with_event" or with_or_without_interaction != "with_interaction":
        raise ValueError("Supplement graph_lstm supports the source full-model path only")
    batch, steps, nodes, _ = inputs_d.shape
    if steps != self._feature_seq_len:
        raise ValueError("feature sequence length does not match model configuration")
    hd = inputs_d.new_zeros(batch, nodes, self._hidden_dim)
    hs = inputs_s.new_zeros(batch, nodes, self._hidden_dim)
    he = inputs_outbreak.new_zeros(batch, nodes, self._hidden_dim)
    cd, cs, ce = torch.zeros_like(hd), torch.zeros_like(hs), torch.zeros_like(he)
    xd, xs = self.h_d_linear(inputs_d), self.h_s_linear(inputs_s)
    previous_embedding = None
    for i in range(steps):
        d_state = hd if i == 0 else xd[:, i - 1] + hd
        s_state = hs if i == 0 else xs[:, i - 1] + hs
        d_result = self.mgacru_cell_d(adj, xd[:, i], (d_state, cd))
        s_result = self.mgacru_cell_s(adj, xs[:, i], (s_state, cs))
        output_d, cd = d_result[:2]
        output_s, cs = s_result[:2]
        hd, hs = output_d, output_s
        embedding = self.EFR(
            input_ids=(daily_EFR[:, i], point_EFR[:, i]),
            attention_mask=(daily_EFR_mask[:, i], point_EFR_mask[:, i]),
        )
        e_state = he if i == 0 else previous_embedding + he
        e_result = self.mgacru_cell_ab(adj, embedding, (e_state, ce))
        output_e, ce = e_result[:2]
        he = output_e
        previous_embedding = embedding
        hd, hs = self.egia(he, hd, hs)
    event_d, event_s = self.event_fc(adj, output_e)
    prediction_d = self.output_d_fusion_linear(torch.cat((event_d, output_d), dim=-1))
    prediction_s = self.output_s_fusion_linear(torch.cat((event_s, output_s), dim=-1))
    prediction_d = prediction_d.unsqueeze(-1).permute(0, 2, 1, 3)
    prediction_s = prediction_s.unsqueeze(-1).permute(0, 2, 1, 3)
    return (prediction_d, prediction_s, *d_result[2:], *s_result[2:], *e_result[2:])


def _fast_gru_cell_forward(self, adj, inputs, hidden_state):
    """Compute exactly the source GRU prediction path, without diagnostic reruns.

    The original calls each linear three times, then its caller calls this
    entire cell twice. All modules are deterministic. Prediction uses only the
    first gate/candidate computations; retaining them preserves its gradients.
    Candidate diagnostics now describe the actual reset-gated hidden input,
    whereas the source separately evaluated them with the unreset input.
    """
    gate_result = self.linear1(adj, inputs, hidden_state)
    reset, update = gate_result[0].sigmoid().chunk(2, dim=-1)
    candidate_result = self.linear2(adj, inputs, reset * hidden_state)
    new_hidden = update * hidden_state + (1 - update) * candidate_result[0].tanh()
    return (
        new_hidden, new_hidden,
        gate_result[1], gate_result[2], candidate_result[1], candidate_result[2],
    )


def _fast_gru_forward(
    self, adj, inputs_d, inputs_s, inputs_outbreak,
    with_or_without_interaction, with_or_without_event,
    daily_EFR, daily_EFR_mask, point_EFR, point_EFR_mask,
):
    """Source prediction path, evaluating every recurrent transition once.

    This preserves source residual inputs, EGIA updates and pre-EGIA decoder
    outputs. Only diagnostic attention changes: it is now taken from the
    transition used for prediction, rather than an additional transition with
    an already updated hidden state. Static adaptive graph matrices do not
    depend on that hidden state and are identical to the source diagnostics.
    """
    if with_or_without_event != "with_event" or with_or_without_interaction != "with_interaction":
        raise ValueError("Fast prediction supports the source full-model path only")
    batch, steps, nodes, _ = inputs_d.shape
    if steps != self._feature_seq_len:
        raise ValueError("feature sequence length does not match model configuration")
    hd = inputs_d.new_zeros(batch, nodes, self._hidden_dim)
    hs = inputs_s.new_zeros(batch, nodes, self._hidden_dim)
    he = inputs_outbreak.new_zeros(batch, nodes, self._hidden_dim)
    xd, xs = self.h_d_linear(inputs_d), self.h_s_linear(inputs_s)
    previous_embedding = None
    for i in range(steps):
        d_state = hd if i == 0 else xd[:, i - 1] + hd
        s_state = hs if i == 0 else xs[:, i - 1] + hs
        d_result = self.mgacru_cell_d(adj, xd[:, i], d_state)
        s_result = self.mgacru_cell_s(adj, xs[:, i], s_state)
        output_d, hd = d_result[:2]
        output_s, hs = s_result[:2]
        embedding = self.EFR(
            input_ids=(daily_EFR[:, i], point_EFR[:, i]),
            attention_mask=(daily_EFR_mask[:, i], point_EFR_mask[:, i]),
        )
        e_state = he if i == 0 else previous_embedding + he
        e_result = self.mgacru_cell_ab(adj, embedding, e_state)
        output_e, he = e_result[:2]
        previous_embedding = embedding
        hd, hs = self.egia(he, hd, hs)
    event_d, event_s = self.event_fc(adj, output_e)
    prediction_d = self.output_d_fusion_linear(torch.cat((event_d, output_d), dim=-1))
    prediction_s = self.output_s_fusion_linear(torch.cat((event_s, output_s), dim=-1))
    prediction_d = prediction_d.unsqueeze(-1).permute(0, 2, 1, 3)
    prediction_s = prediction_s.unsqueeze(-1).permute(0, 2, 1, 3)
    return (prediction_d, prediction_s, *d_result[2:], *s_result[2:], *e_result[2:])


def enable_fast_prediction(model):
    """Opt in to removing redundant diagnostic-only source computations.

    This performs no parameter edit and keeps state_dict keys unchanged. It
    supports baseline, fusion and GAT; graph_lstm already uses one transition
    and is left as implemented. Predictions and prediction-loss gradients
    match the unaccelerated model. Do not assume that attention diagnostics
    match: they now come from the actual prediction transition. Full adaptive
    graph matrices remain identical because they depend only on parameters.

    Call this consistently for all compared variants before timing/training.
    Save the metadata alongside CSVs and reapply after build_model on reload.
    """
    if not hasattr(model, "supplement_metadata"):
        raise ValueError("enable_fast_prediction expects a model from build_model")
    metadata = model.supplement_metadata
    if metadata.get("fast_prediction", False):
        return model
    if metadata["variant"] == "graph_lstm":
        metadata["fast_prediction"] = True
        metadata["fast_prediction_method"] = "already_single_transition_lstm"
        return model
    if metadata["variant"] not in {"baseline", "gat", "fusion_concat", "fusion_late"}:
        raise ValueError("Unsupported variant for fast prediction")
    for cell_name in (
        "mgacru_cell_d", "mgacru_cell_d_inter", "mgacru_cell_s",
        "mgacru_cell_s_inter", "mgacru_cell_ab",
    ):
        cell = getattr(model, cell_name)
        if not hasattr(cell, "linear1") or not hasattr(cell, "linear2"):
            raise ValueError(f"{cell_name} is not a source MGACRUCell")
        cell.forward = MethodType(_fast_gru_cell_forward, cell)
    model.forward = MethodType(_fast_gru_forward, model)
    metadata.update(
        fast_prediction=True,
        fast_prediction_method="remove_diagnostic_only_repeated_calls",
        recurrent_diagnostics="actual_transition_gate_and_reset_candidate",
        diagnostic_attention_changed_from_source=True,
        static_adaptive_graph_unchanged=True,
    )
    return model


def _load_original_module(project_root):
    root = Path(project_root).resolve()
    path = root / "model" / "MulSTE_model.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    module_name = "_supplement_mulste_" + hashlib.sha256(str(path).encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # The model imports its bundled DeBERTa package via the project root.
    root_string = str(root)
    inserted = root_string not in sys.path
    if inserted:
        sys.path.insert(0, root_string)
    try:
        spec.loader.exec_module(module)
    finally:
        if inserted:
            sys.path.remove(root_string)
    return module, path


def _cfg_value(cfg, key, default):
    value = cfg.get(key, default) if hasattr(cfg, "get") else getattr(cfg, key, default)
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return value
    return value


def _resize_node_embeddings(model, original, num_nodes):
    for module in model.modules():
        if hasattr(module, "_num_nodes"):
            module._num_nodes = int(num_nodes)
        if isinstance(module, original.MGAC) and module.full_node_embeddings.shape[0] != num_nodes:
            # Instance-only adaptation: do not rewrite SH source constants.
            new = module.full_node_embeddings.new_empty(num_nodes, module._single_output_dim)
            nn.init.xavier_uniform_(new)
            module.full_node_embeddings = nn.Parameter(new)


def build_model(project_root, num_nodes, cfg, variant="baseline"):
    """Build one single-factor variant of the current SH MulSTE model.

    cfg accepts a SimpleNamespace or mapping. Uses the source param names:
    M, selected_M_{d,s,ab}, m_args_list_{d,s,ab}, input_dim, hidden_dim,
    feature_seq_len, target_seq_len. Optional festival_categories defaults to
    two, exactly matching the shopping-festival flag in the source template.
    Both SH=282 and ZZ=71 use the same source with instance-sized graphs.
    """
    aliases = {"graphLSTM": "graph_lstm", "lstm": "graph_lstm", "GAT": "gat"}
    variant = aliases.get(variant, variant)
    allowed = {"baseline", "gat", "graph_lstm", "fusion_concat", "fusion_late"}
    if variant not in allowed:
        raise ValueError(f"Unknown variant {variant!r}; expected {sorted(allowed)}")
    if int(num_nodes) < 1:
        raise ValueError("num_nodes must be positive")
    original, source_path = _load_original_module(project_root)
    kwargs = {
        "M": _cfg_value(cfg, "M", 4),
        "input_dim": _cfg_value(cfg, "input_dim", 64),
        "hidden_dim": _cfg_value(cfg, "hidden_dim", 64),
        "feature_seq_len": _cfg_value(cfg, "feature_seq_len", 7),
        "target_seq_len": _cfg_value(cfg, "target_seq_len", 7),
        "fine_tuned_bert_path": _cfg_value(cfg, "fine_tuned_bert_path", None),
        "with_or_without_interaction": "with_interaction",
        "with_or_without_event": "with_event",
    }
    for branch in ("d", "s", "ab"):
        views = list(_cfg_value(cfg, "m_args_list_" + branch, list(range(kwargs["M"]))))
        kwargs["m_args_list_" + branch] = views
        kwargs["selected_M_" + branch] = _cfg_value(cfg, "selected_M_" + branch, len(views))
    if kwargs["input_dim"] != kwargs["hidden_dim"]:
        raise ValueError("Source MulSTE projects inputs to hidden_dim; input_dim must match it")
    original_efr_class = original.EFR_Bert
    original.EFR_Bert = CachedEFR
    try:
        model = original.MulSTE(**kwargs)
    finally:
        original.EFR_Bert = original_efr_class
    _resize_node_embeddings(model, original, int(num_nodes))
    if variant.startswith("fusion_"):
        model.EFR = FusionEFR(
            kwargs["hidden_dim"], variant.removeprefix("fusion_"),
            _cfg_value(cfg, "festival_categories", 2),
        )
    elif variant == "gat":
        for module in model.modules():
            if isinstance(module, original.MGAC):
                module.GCNs = nn.ModuleList([
                    PriorWeightedGAT(gcn._input_dim, gcn._output_dim, gcn._bias_init_value)
                    for gcn in module.GCNs
                ])
    elif variant == "graph_lstm":
        for cell_name, branch in (
            ("mgacru_cell_d", "d"), ("mgacru_cell_d_inter", "d"),
            ("mgacru_cell_s", "s"), ("mgacru_cell_s_inter", "s"),
            ("mgacru_cell_ab", "ab"),
        ):
            setattr(model, cell_name, GraphLSTMCell(
                original, kwargs["M"], kwargs["selected_M_" + branch],
                kwargs["m_args_list_" + branch], kwargs["input_dim"], kwargs["hidden_dim"],
            ))
        _resize_node_embeddings(model, original, int(num_nodes))
        model.forward = MethodType(_graph_lstm_forward, model)
    model.supplement_metadata = {
        "variant": variant,
        "source": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "num_nodes": int(num_nodes),
        "frozen_encoder_cached": True,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "recurrent_diagnostics": (
            "single_transition_explicit_h_c" if variant == "graph_lstm"
            else "unchanged_source_repeated_diagnostic_calls"
        ),
        "gat_scope": "predefined_GCNs_only" if variant == "gat" else "not_applicable",
    }
    return model
