"""First visual brain: retina CNNs, internal senses, fusion, recurrent memory, heads.

No world model yet. Directions are scored over a ring of 90 four-degree columns
that covers the whole circle, so "what" and "which way" stay tied to the image.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .record import INNER, KINDS

COLUMNS = 90
STEPS = (1.0, 2.0, 3.5, 5.0, 7.5, 10.0)  # Move lengths in feet.
ACTIONS = KINDS[:5]


def column(azimuth):
    """Retinal azimuth to ring column. Column 0 starts at -90 (hard left)."""
    return ((azimuth + 90) % 360 / 4).long().clamp(max=COLUMNS - 1)


def center(index):
    return (index * 4 + 2 - 90 + 180) % 360 - 180


class Eye(nn.Module):
    """One retinal field to a feature vector per four-degree column."""

    def __init__(self, rows, top, size):
        super().__init__()
        up = torch.arange(top - 1, -top, -2).float() / 30
        self.register_buffer("up", up.view(1, 1, rows, 1))
        self.net = nn.Sequential(
            nn.Conv2d(4, 24, 5, padding=2), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=(2, 1), padding=1), nn.ReLU(),
        )
        self.flat = nn.Linear(48 * -(-(-(-rows // 2)) // 2), size)

    def forward(self, depth, silk):
        x = torch.stack((depth, 1 / (1 + 10 * depth), silk), 1)
        x = torch.cat((x, self.up.expand(len(x), 1, -1, x.shape[-1])), 1)
        return F.relu(self.flat(self.net(x).permute(0, 3, 1, 2).flatten(2)))


class Brain(nn.Module):
    def __init__(self, size=64, memory=160, see=True):
        super().__init__()
        self.see = see
        self.config = dict(size=size, memory=memory, see=see)
        self.forward_eye = Eye(30, 30, size)
        self.rear_eye = Eye(20, 20, size)
        self.inner = nn.Sequential(nn.Linear(len(INNER), 64), nn.ReLU())
        self.where = nn.Linear(size, 8)  # Keeps coarse layout for fusion.
        self.fuse = nn.Sequential(
            nn.Linear(2 * size + 8 * COLUMNS + 64, memory), nn.ReLU()
        )
        self.memory = nn.GRU(memory, memory, batch_first=True)
        self.act = nn.Linear(memory, len(ACTIONS))
        self.step = nn.Linear(memory, len(STEPS))
        self.sees_prey = nn.Linear(memory, 1)
        # Three pointers over the ring: travel, bite/wrap/feed, and nearest prey.
        self.query = nn.Linear(memory, 48)
        self.key = nn.Linear(size, 48)
        self.point = nn.Linear(48, 3)
        self.recall = nn.Linear(memory, 3 * COLUMNS)  # Directions not in view now.

    def forward(self, depth, silk, inner, hidden=None):
        """depth, silk: [batch, time, 4500]; inner: [batch, time, senses]."""
        b, t = depth.shape[:2]
        if not self.see:
            depth, silk = torch.zeros_like(depth), torch.zeros_like(silk)
        d, s = depth.flatten(0, 1), silk.flatten(0, 1)
        ring = torch.cat((
            self.forward_eye(d[:, :2700].view(-1, 30, 90), s[:, :2700].view(-1, 30, 90)),
            self.rear_eye(d[:, 2700:].view(-1, 20, 90), s[:, 2700:].view(-1, 20, 90)),
        ), 1)
        x = torch.cat((
            ring.mean(1), ring.amax(1), self.where(ring).flatten(1),
            self.inner(inner.flatten(0, 1)),
        ), -1)
        state, hidden = self.memory(self.fuse(x).view(b, t, -1), hidden)
        q = self.query(state).unsqueeze(2)
        maps = self.point(torch.tanh(q + self.key(ring).view(b, t, COLUMNS, -1)))
        maps = maps + self.recall(state).view(b, t, COLUMNS, 3)
        return dict(
            act=self.act(state), step=self.step(state), prey=self.sees_prey(state).squeeze(-1),
            travel=maps[..., 0], aim=maps[..., 1], prey_way=maps[..., 2],
        ), hidden
