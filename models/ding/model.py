import torch
from torch import nn
from torch.nn import functional as F


class DingStation(nn.Module):
    """Shared per-gauge GRUs, attentive memory, coupled point/event outputs."""

    def __init__(self, hidden=30, init_values=None):
        super().__init__()
        self.mode = "ding"
        self.own_history = True
        self.gru_input = nn.GRUCell(2, hidden)
        self.gru_memory = nn.GRUCell(2, hidden)
        self.gru_context = nn.GRUCell(2, 7)
        self.linear = nn.Linear(hidden + 7, 2)
        self.b = nn.Linear(1, 1, bias=False)
        if init_values is not None:
            with torch.no_grad():
                self.linear.bias.copy_(torch.tensor(init_values, dtype=torch.float32))
                self.b.weight.zero_()

    def forward(self, x, u, local_history=None):
        if local_history is None:
            raise ValueError("Every gauge needs its own history.")
        batch, stations, _ = local_history.shape
        seq = local_history.reshape(batch * stations, 7, 2)
        memories = []
        contexts = []
        hm = hc = None
        for t in range(7):
            hm = self.gru_memory(seq[:, t], hm)
            hc = self.gru_context(seq[:, t], hc)
            memories.append(hm)
            contexts.append(hc)
        ends = (
            (torch.randint(0, 7, (7,), device=seq.device) - 1).clamp_min(0)
            if self.training
            else torch.arange(7, device=seq.device)
        )
        memory = torch.stack(memories, dim=1)[:, ends]
        context = torch.stack(contexts, dim=1)[:, ends]
        embedding = self.gru_input(seq[:, -1])
        attention = torch.softmax(torch.bmm(memory, embedding.unsqueeze(-1)), dim=1)
        weighted = (attention * context).sum(1)
        raw = self.linear(torch.cat((embedding, weighted), dim=1))
        point = F.relu(raw[:, 0:1] + self.b(raw[:, 1:2]))
        return torch.cat((point, raw[:, 1:2].sigmoid()), dim=-1).reshape(batch, stations, 2)


def ding_probabilities(pred):
    """Released DEMM evaluator: exact-zero point gate plus the event head."""
    zero = (pred[..., 0] == 0).to(pred.dtype)
    extreme = (1 - zero) * pred[..., 1]
    return torch.stack((zero, 1 - zero - extreme, extreme), dim=-1)


def ding_evl(prob, event, train_extreme_fraction):
    """Ding Eq.(16), gamma=1; beta weights from observed training labels only."""
    prob = prob.double().clamp(1e-12, 1 - 1e-12)
    event = event.double()
    return (
        -(1 - train_extreme_fraction) * (1 - prob) * event * prob.log()
        - train_extreme_fraction * prob * (1 - event) * torch.log1p(-prob)
    ).mean()
