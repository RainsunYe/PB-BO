"""Parameter-centric PPA mean predictor and per-objective GP variance."""

import gpytorch
import torch
from torch import nn
from torch.nn import functional as F

from .data import NODE_FEATURES, RELATIONS


class TemplateASTEncoder(nn.Module):
    """Typed graph convolution with bidirectional parent-child and bundle edges."""

    def __init__(self, graphs, width=128):
        super().__init__()
        self.node_projections = nn.ModuleList()
        self.self_projections = nn.ModuleList(nn.Linear(width, width) for _ in NODE_FEATURES)
        self.message_projections = nn.ModuleDict()
        offsets = []
        for kind, key in enumerate(NODE_FEATURES):
            tensors = [torch.as_tensor(graph[key], dtype=torch.float32) for graph in graphs]
            features = torch.cat(tensors)
            self.node_projections.append(nn.Linear(features.shape[1], width))
            self.register_buffer(f"features_{kind}", features, persistent=False)
            lengths = torch.tensor([len(tensor) for tensor in tensors], dtype=torch.long)
            self.register_buffer(f"modules_{kind}", torch.arange(len(graphs)).repeat_interleave(lengths),
                                 persistent=False)
            offsets.append(torch.cat([torch.zeros(1, dtype=torch.long), lengths.cumsum(0)]))
        self.relations = []
        for name, (source, target) in RELATIONS.items():
            edge = torch.cat([
                torch.as_tensor(graph[name], dtype=torch.long).reshape(2, -1)
                + torch.stack([offsets[source][i], offsets[target][i]])[:, None]
                for i, graph in enumerate(graphs) if name in graph
            ] or [torch.empty(2, 0, dtype=torch.long)], dim=1)
            for direction, (src, dst), links in (
                ("forward", (source, target), edge),
                ("reverse", (target, source), edge.flip(0)),
            ):
                if links.shape[1] == 0:
                    continue
                relation = f"{name}_{direction}"
                self.relations.append((relation, src, dst))
                self.message_projections[relation] = nn.Linear(width, width, bias=False)
                degree = torch.bincount(links[1], minlength=int(offsets[dst][-1])).clamp(min=1)
                self.register_buffer(f"edge_{relation}", links, persistent=False)
                self.register_buffer(f"weight_{relation}", degree[links[1]].float().reciprocal(),
                                     persistent=False)
        self.readout = nn.Sequential(nn.Linear(width * len(NODE_FEATURES), width), nn.LayerNorm(width))
        self.num_graphs = len(graphs)

    def forward(self):
        nodes = [F.gelu(layer(getattr(self, f"features_{i}")))
                 for i, layer in enumerate(self.node_projections)]
        updated = [layer(values) for layer, values in zip(self.self_projections, nodes)]
        for name, source, target in self.relations:
            src_index, dst_index = getattr(self, f"edge_{name}")
            messages = self.message_projections[name](nodes[source])[src_index]
            weight = getattr(self, f"weight_{name}")
            updated[target] = updated[target].index_add(0, dst_index, messages * weight[:, None])
        pools = []
        for kind, values in enumerate(updated):
            modules = getattr(self, f"modules_{kind}")
            counts = torch.bincount(modules, minlength=self.num_graphs).clamp(min=1)
            pooled = values.new_zeros(self.num_graphs, values.shape[1])
            pools.append(pooled.index_add(0, modules, F.gelu(values)) / counts[:, None])
        return self.readout(torch.cat(pools, dim=-1))


class TextValueProjection(nn.Module):
    """Learn separate projections for BERT and the two numeric value channels."""

    def __init__(self):
        super().__init__()
        self.text = nn.Linear(128, 128)
        self.value = nn.Linear(2, 128, bias=False)
        self.output_norm = nn.LayerNorm(128)

    def forward(self, features):
        text = F.layer_norm(features[..., :128], (128,))
        ordered = 2 * features[..., 128] - 1
        log_scale = features[..., 129] / 4 - 1
        values = torch.stack((ordered, log_scale), dim=-1)
        return self.output_norm(self.text(text) + 0.5 * self.value(values))


class MeanPredictor(nn.Module):
    def __init__(self, data, latent_dim=8):
        super().__init__()
        self.ast = TemplateASTEncoder(data.graphs)
        self.register_buffer("allowed", data.mask, persistent=False)
        links = data.mask.float()
        self.register_buffer("module_links", links / links.sum(dim=0).clamp_min(1), persistent=False)
        self.ast_value_effect = nn.Parameter(torch.empty(26, 128))
        nn.init.xavier_uniform_(self.ast_value_effect)
        self.text_value = TextValueProjection()
        self.query = nn.Linear(128, 128, bias=False)
        self.key = nn.Linear(128, 128, bias=False)
        self.value = nn.Linear(128, 128, bias=False)
        self.null_hierarchy = nn.Parameter(torch.zeros(64))
        self.project = nn.Sequential(nn.Linear(320, 64), nn.LayerNorm(64), nn.GELU())
        self.pool_gate = nn.Linear(64, 1)
        self.shared = nn.Sequential(nn.Linear(128, 128), nn.LayerNorm(128), nn.GELU(),
                                    nn.Dropout(0.1), nn.Linear(128, 64), nn.GELU())
        self.encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, latent_dim))
            for _ in range(3)
        ])
        self.decoders = nn.ModuleList(nn.Linear(latent_dim, 1) for _ in range(3))

    def align(self, batch, ast=None):
        text = self.text_value(torch.cat([batch["text"], batch["value"]], dim=-1))
        if ast is None:
            ast = self.ast()
        # Inject configuration values through the same correspondence as attention.
        # A bounded modulation retains the template's structural contribution.
        centered_values = 2 * batch["value"][..., :1] - 1
        parameter_effect = centered_values * self.ast_value_effect
        module_effect = self.module_links.T @ parameter_effect
        conditioned_ast = ast * (1 + 0.5 * module_effect.tanh())
        scores = (self.query(text) @ self.key(conditioned_ast).transpose(-1, -2)) / (ast.shape[-1] ** 0.5)
        weights = scores.masked_fill(~self.allowed, -torch.inf).softmax(dim=-1)
        return text, weights @ self.value(conditioned_ast)

    def fuse(self, batch, text, ast):
        local = batch["local_wl"]
        has_local = local.ne(0).any(dim=-1, keepdim=True)
        local = torch.where(has_local, local, self.null_hierarchy)
        parameters = self.project(torch.cat([text, ast, local], dim=-1))
        pooled = (self.pool_gate(parameters).softmax(dim=1) * parameters).sum(dim=1)
        return self.shared(torch.cat([pooled, batch["global_wl"]], dim=-1))

    def task_outputs(self, shared):
        latent = [encoder(shared) for encoder in self.encoders]
        return torch.cat([head(x) for head, x in zip(self.decoders, latent)], dim=-1), latent

    def forward(self, batch, ast=None):
        text, graph = self.align(batch, ast)
        return self.task_outputs(self.fuse(batch, text, graph))


def alignment_loss(text, ast, discrete_value_ids, temperature=0.1):
    """Multi-positive InfoNCE, with both sums taken over the batch per parameter."""
    text = F.normalize(text.transpose(0, 1), dim=-1)
    ast = F.normalize(ast.transpose(0, 1), dim=-1)
    logits = (text @ ast.transpose(-1, -2)) / temperature
    values = discrete_value_ids.T
    positive = values[:, :, None].eq(values[:, None, :])
    total = torch.logsumexp(logits.flatten(1), dim=1)
    matched = torch.logsumexp(logits.masked_fill(~positive, -torch.inf).flatten(1), dim=1)
    return (total - matched).mean()


class ObjectiveGP(gpytorch.models.ExactGP):
    def __init__(self, x, y):
        likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(1e-4)
        )
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=x.shape[-1])
        )
        self.likelihood.initialize(noise=0.05)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def gp_loss(gps, features, targets):
    losses = []
    for i, (gp, x) in enumerate(zip(gps, features)):
        x, y = x.double(), targets[:, i].double()
        gp.set_train_data(inputs=x, targets=y, strict=False)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
        losses.append(-mll(gp(x), y))
    return torch.stack(losses).sum()


def fit_gps(features, targets, steps=200, states=None):
    gps = nn.ModuleList(ObjectiveGP(x.detach().double(), targets[:, i].double())
                        for i, x in enumerate(features)).to(device=features[0].device,
                                                              dtype=torch.float64)
    if states is not None:
        gps.load_state_dict(states)
    if steps:
        optim = torch.optim.Adam(gps.parameters(), lr=0.01)
        for _ in range(steps):
            optim.zero_grad(set_to_none=True)
            loss = gp_loss(gps, features, targets)
            loss.backward()
            optim.step()
    return gps.eval()
