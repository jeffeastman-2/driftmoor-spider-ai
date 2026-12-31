"""First visual brain: retina CNNs, internal senses, fusion, recurrent memory, heads.

No world model yet. Directions are scored over a ring of 90 four-degree columns
that covers the whole circle, so "what" and "which way" stay tied to the image.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .aim import rays
from .record import INNER, KINDS, THINGS
from .scent import KINDS as SMELLS, SIZE as NOSE
from .tremor import FEET, SIZE

COLUMNS = 90
STEPS = (1.0, 2.0, 3.5, 5.0, 7.5, 10.0)  # Move lengths in feet.
ACTIONS = KINDS[:5]
HURT = INNER.index("hurt")
FADE = 2 ** (-1 / 6)  # The hurt trace halves every six turns.


def column(azimuth):
    """Retinal azimuth to ring column. Column 0 starts at -90 (hard left)."""
    return ((azimuth + 90) % 360 / 4).long().clamp(max=COLUMNS - 1)


def center(index):
    return (index * 4 + 2 - 90 + 180) % 360 - 180


class Eye(nn.Module):
    """One retinal field to a feature vector per four-degree column."""

    def __init__(self, rows, top, size, channels=6):
        super().__init__()
        up = torch.arange(top - 1, -top, -2).float() / 30
        self.register_buffer("up", up.view(1, 1, rows, 1))
        self.net = nn.Sequential(
            nn.Conv2d(channels, 32, 5, padding=2), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, 64, 3, stride=(2, 1), padding=1), nn.ReLU(),
        )
        self.flat = nn.Linear(64 * -(-(-(-rows // 2)) // 2), size)

    def forward(self, depth, silk, raised, height, *paint):
        x = torch.stack((depth, 1 / (1 + 10 * depth), silk, raised, height, *paint), 1)
        x = torch.cat((x, self.up.expand(len(x), 1, -1, x.shape[-1])), 1)
        return F.relu(self.flat(self.net(x).permute(0, 3, 1, 2).flatten(2)))


def ground(depth, inner, directions):
    """How far each surface stands out from flat ground.

    A spider knows its eye height and which way is down, so it knows where bare
    floor should appear. Prey is a few rays wide and easy to lose without this.
    Returns the fraction by which a surface is nearer than floor, and its height
    above the floor in units of 4 ft.
    """
    gravity = inner[:, INNER.index("gravity_forward"):][:, :3]
    eye = inner[:, INNER.index("size")][:, None]  # 1 ft for a full-grown spider.
    down = gravity @ directions.T
    floor = torch.where(down > 1e-3, eye / down.clamp(min=1e-3) / 30, 1.0).clamp(max=1.0)
    raised = (1 - depth / floor.clamp(min=1e-3)).clamp(0, 1)
    return raised, ((eye - depth * 30 * down) / 4).clamp(-1, 3)


class Brain(nn.Module):
    """`paint` adds three color inputs. With `color` off they stay zero, so a depth-only
    brain has the same size. `senses` keeps brains trained before a sense was added working.
    `level` adds one signal to the memory before every decision: "trace" jumps to 1 when the spider
    is hurt and fades, "now" is 1 only on the turn it is hurt. It is not fed back into the memory.
    `nose` adds smell: "on" reads it, and "off" has the same parts but smells nothing.
    """

    def __init__(self, size=64, memory=160, see=True, paint=False, color=False, senses=28,
                 touch=False, feel=False, level=None, nose=None):
        super().__init__()
        self.see = see
        self.config = dict(size=size, memory=memory, see=see, paint=paint, color=color,
                           senses=senses, touch=touch, feel=feel)
        assert level in (None, "trace", "now")
        self.level = level
        if level:
            self.config["level"] = level
        assert nose in (None, "on", "off") and (touch or not nose)
        self.nose = nose
        if nose:
            self.config["nose"] = nose
        self.touch, self.feel = touch, feel
        self.paint, self.color, self.senses = paint, color, senses
        self.forward_eye = Eye(30, 30, size, 6 + 3 * paint)
        self.rear_eye = Eye(20, 20, size, 6 + 3 * paint)
        self.inner = nn.Sequential(nn.Linear(senses + SIZE * touch + NOSE * bool(nose), 64), nn.ReLU())
        self.where = nn.Linear(size, 8)  # Keeps coarse layout for fusion.
        self.fuse = nn.Sequential(
            nn.Linear(2 * size + 8 * COLUMNS + 64, memory), nn.ReLU()
        )
        self.memory = nn.GRU(memory, memory, batch_first=True)
        self.act = nn.Linear(memory, len(ACTIONS))
        self.step = nn.Linear(memory, len(STEPS))
        self.sees_prey = nn.Linear(memory, 1)
        self.register_buffer("rays", torch.tensor(rays(), dtype=torch.float32), persistent=False)
        # Maps over the ring: travel, bite/wrap/feed, nearest prey, then what is there.
        self.query = nn.Linear(memory, 48)
        self.key = nn.Linear(size, 48)
        self.point = nn.Linear(48, 3 + len(THINGS))
        # "Go where the prey is" and "bite what I am looking at" are one gate away.
        self.follow = nn.Linear(memory, 2 * (1 + len(THINGS)))
        self.look = nn.Linear(size, len(ACTIONS) + len(STEPS), bias=False)
        for layer in (self.follow, self.look):
            nn.init.zeros_(layer.weight)
        nn.init.zeros_(self.follow.bias)
        if touch:  # Added to a trained brain, so both paths start with no effect.
            way = center(torch.arange(COLUMNS)).float()[:, None] - torch.tensor(FEET).float()
            near = torch.exp(-((way + 180) % 360 - 180).square() / (2 * 30**2))
            self.register_buffer("near", near / near.sum(1, keepdim=True), persistent=False)
            self.register_buffer("side", torch.deg2rad(way).cos() / 4, persistent=False)
            self.shake = nn.Linear(6, size, bias=False)
            self.heed = nn.Linear(memory, 6)
            for x in (self.shake.weight, self.heed.weight, self.heed.bias):
                nn.init.zeros_(x)
        if nose:  # Starts with no effect.
            self.sniff = nn.Linear(len(SMELLS), size, bias=False)
            self.track = nn.Linear(memory, len(SMELLS))
            for x in (self.sniff.weight, self.track.weight, self.track.bias):
                nn.init.zeros_(x)
        self.recall = nn.Linear(memory, (3 + len(THINGS)) * COLUMNS)  # Directions not in view now.
        if level:  # Starts with no effect.
            self.tell = nn.Linear(1, memory, bias=False)
            nn.init.zeros_(self.tell.weight)

    def forward(self, depth, silk, inner, hidden=None, color=None):
        """depth, silk: [batch, time, 4500]; inner: [batch, time, senses]."""
        return self.think(self.see_ring(depth, silk, inner, color), inner, hidden)

    def see_ring(self, depth, silk, inner, color=None):
        """What the eyes make of the view: [batch, time, columns, size]."""
        b, t = depth.shape[:2]
        inner = inner[..., :self.senses]
        if not self.see:
            depth, silk = torch.zeros_like(depth), torch.zeros_like(silk)
        d, s = depth.flatten(0, 1), silk.flatten(0, 1)
        raised, height = ground(d, inner.flatten(0, 1), self.rays)
        if not self.see:
            raised, height = torch.zeros_like(d), torch.zeros_like(d)
        views = (d, s, raised, height)
        if self.paint:
            on = self.color and self.see
            views += tuple(color.flatten(0, 1).unbind(-1)) if on else (torch.zeros_like(d),) * 3
        ring = torch.cat((
            self.forward_eye(*(v[:, :2700].view(-1, 30, 90) for v in views)),
            self.rear_eye(*(v[:, 2700:].view(-1, 20, 90) for v in views)),
        ), 1)
        return ring.view(b, t, COLUMNS, -1)

    def signal(self, hurt, level):
        """The added signal for each turn, and its last value. hurt: [batch, time]."""
        now = (hurt > 0).float()
        level = torch.zeros_like(now[:, 0]) if level is None else level
        rows = []
        for x in now.unbind(1):
            level = torch.maximum(x, level * FADE) if self.level == "trace" else x
            rows.append(level)
        return torch.stack(rows, 1), level

    def think(self, ring, inner, hidden=None):
        """From the eyes' output and the other senses to memory and decisions."""
        b, t = ring.shape[:2]
        ring = ring.flatten(0, 1)
        if self.nose:
            scent = inner[..., -NOSE:].flatten(0, 1) * float(self.nose == "on")
            inner = inner[..., :-NOSE]
        if self.touch:
            felt = inner[..., -SIZE:] * float(self.feel)
        inner = inner[..., :self.senses]
        body = inner.flatten(0, 1)
        if self.touch:
            # Lay the feet around the same ring as the eyes: strength by side, for each kind.
            legs = felt.flatten(0, 1).view(b * t, 3, -1).transpose(1, 2)
            ground_ring = torch.cat((self.near @ legs, self.side @ legs), -1)
            ring = ring + self.shake(ground_ring)
            body = torch.cat((body, felt.flatten(0, 1)), -1)
        if self.nose:  # Which side smells stronger goes on the same ring.
            sides = scent.view(b * t, len(SMELLS), -1)[..., :-1].transpose(1, 2)
            smell_ring = self.near @ sides
            ring = ring + self.sniff(smell_ring)
            body = torch.cat((body, scent), -1)
        x = torch.cat((
            ring.mean(1), ring.amax(1), self.where(ring).flatten(1),
            self.inner(body),
        ), -1)
        level = None
        if self.level and hidden is not None:
            hidden, level = hidden
        recalled, hidden = self.memory(self.fuse(x).view(b, t, -1), hidden)
        state = recalled
        if self.level:
            signal, level = self.signal(inner[..., HURT], level)
            state, hidden = state + self.tell(signal[..., None]), (hidden, level)
        q = self.query(state).unsqueeze(2)
        maps = self.point(torch.tanh(q + self.key(ring).view(b, t, COLUMNS, -1)))
        maps = maps + self.recall(state).view(b, t, COLUMNS, -1)
        evidence = maps[..., 2:]
        gates = self.follow(state).view(b, t, 2, -1)
        steer = maps[..., :2] + torch.einsum("btcn,btkn->btck", evidence, gates)
        if self.touch:  # "Walk toward the shaking" is one gate away as well.
            pull = torch.einsum("btcn,btn->btc", ground_ring.view(b, t, COLUMNS, -1), self.heed(state))
            steer = steer + torch.stack((pull, torch.zeros_like(pull)), -1)
        if self.nose:
            pull = torch.einsum("btcn,btn->btc", smell_ring.view(b, t, COLUMNS, -1), self.track(state))
            steer = steer + torch.stack((pull, torch.zeros_like(pull)), -1)
        gaze = maps[..., 2].softmax(-1).unsqueeze(-1)
        look = self.look((gaze * ring.view(b, t, COLUMNS, -1)).sum(2))
        act, step = look.split((len(ACTIONS), len(STEPS)), -1)
        return dict(
            act=self.act(state) + act, step=self.step(state) + step,
            prey=self.sees_prey(state).squeeze(-1),
            travel=steer[..., 0], aim=steer[..., 1], prey_way=maps[..., 2],
            things=maps[..., 3:], state=recalled,
        ), hidden


def add_level(saved, level):
    """A trained brain with one added signal. It behaves as before until it is trained on."""
    net = Brain(**dict(saved["config"], level=level))
    left = net.load_state_dict(saved["state"], strict=False)
    assert not left.unexpected_keys and left.missing_keys == ["tell.weight"]
    return dict(config=net.config, frame=saved["frame"], state=net.state_dict())


def add_nose(saved, nose):
    """A trained brain with smell added. It behaves as before until it is trained on."""
    net, old = Brain(**dict(saved["config"], nose=nose)), dict(saved["state"])
    wide = torch.zeros_like(net.state_dict()["inner.0.weight"])
    wide[:, :-NOSE] = old["inner.0.weight"]
    old["inner.0.weight"] = wide
    left = net.load_state_dict(old, strict=False)
    assert not left.unexpected_keys
    assert all(k.startswith(("sniff", "track")) for k in left.missing_keys)
    return dict(config=net.config, frame=saved["frame"], state=net.state_dict())


def add_touch(saved, feel):
    """A trained brain with eight feet added. It behaves as before until it is trained on."""
    config = dict(saved["config"], touch=True, feel=feel)
    net, old = Brain(**config), dict(saved["state"])
    wide = torch.zeros_like(net.state_dict()["inner.0.weight"])
    wide[:, :config["senses"]] = old["inner.0.weight"]
    old["inner.0.weight"] = wide
    left = net.load_state_dict(old, strict=False)
    assert not left.unexpected_keys
    assert all(k.startswith(("shake", "heed")) for k in left.missing_keys)
    return dict(config=net.config, frame=saved["frame"], state=net.state_dict())
