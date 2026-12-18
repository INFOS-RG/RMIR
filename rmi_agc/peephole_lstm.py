"""
A Bidirectional LSTM with peephole connections (Gers & Schmidhuber, 2000), used as the audio encoder (Sec. 3.2: "For the audio modality, we employ a BiPeephole LSTM"). Standard `torch.nn.LSTM` has no peephole connections, so the cell is implemented explicitly.

Peephole equations (single direction, one timestep t, input x_t):
    i_t = sigmoid(W_i x_t + U_i h_{t-1} + V_i . c_{t-1} + b_i)
    f_t = sigmoid(W_f x_t + U_f h_{t-1} + V_f . c_{t-1} + b_f)
    g_t = tanh   (W_g x_t + U_g h_{t-1}                 + b_g)
    c_t = f_t * c_{t-1} + i_t * g_t
    o_t = sigmoid(W_o x_t + U_o h_{t-1} + V_o . c_t     + b_o)   # peeps at the *new* cell state
    h_t = o_t * tanh(c_t)
where "." denotes an elementwise (diagonal) peephole weight, following the original peephole formulation.
"""
import torch
import torch.nn as nn


class PeepholeLSTMCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        # the three "input-driven" gates (i, f, g) are computed with one matmul for speed
        self.x2ifg = nn.Linear(input_size, 3 * hidden_size)
        self.h2ifg = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.peep_if = nn.Parameter(torch.zeros(2 * hidden_size))   # V_i, V_f (elementwise peepholes)
        # the output gate is separate because it peeps at c_t (not c_{t-1})
        self.x2o = nn.Linear(input_size, hidden_size)
        self.h2o = nn.Linear(hidden_size, hidden_size, bias=False)
        self.peep_o = nn.Parameter(torch.zeros(hidden_size))
        self.reset_parameters()

    def reset_parameters(self):
        std = 1.0 / (self.hidden_size ** 0.5)
        for p in self.parameters():
            nn.init.uniform_(p, -std, std)

    def forward(self, x_t: torch.Tensor, state):
        h_prev, c_prev = state
        ifg = self.x2ifg(x_t) + self.h2ifg(h_prev)
        i_lin, f_lin, g_lin = ifg.chunk(3, dim=-1)
        v_i, v_f = self.peep_if.chunk(2, dim=-1)
        i_t = torch.sigmoid(i_lin + v_i * c_prev)
        f_t = torch.sigmoid(f_lin + v_f * c_prev)
        g_t = torch.tanh(g_lin)
        c_t = f_t * c_prev + i_t * g_t
        o_t = torch.sigmoid(self.x2o(x_t) + self.h2o(h_prev) + self.peep_o * c_t)
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class _DirectionalPeepholeLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.cell = PeepholeLSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, reverse: bool = False) -> torch.Tensor:
        # x: (B, T, input_size) -> (B, T, hidden_size)
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)
        c = x.new_zeros(B, self.hidden_size)
        outputs = [None] * T
        steps = reversed(range(T)) if reverse else range(T)
        for t in steps:
            h, c = self.cell(x[:, t, :], (h, c))
            outputs[t] = h
        return torch.stack(outputs, dim=1)


class BiPeepholeLSTM(nn.Module):
    """Bidirectional peephole LSTM. Output dim = 2 * hidden_size (fwd || bwd)."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.fwd = _DirectionalPeepholeLSTM(input_size, hidden_size)
        self.bwd = _DirectionalPeepholeLSTM(input_size, hidden_size)
        self.output_dim = 2 * hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, input_size) -> (B, T, 2*hidden_size)
        return torch.cat([self.fwd(x, reverse=False), self.bwd(x, reverse=True)], dim=-1)
