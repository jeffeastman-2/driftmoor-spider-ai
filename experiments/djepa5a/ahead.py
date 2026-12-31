"""A learned world model, and a spider that uses it to look ahead before it acts.

From what the memory holds now, one choice, and what the eyes show in that direction, it predicts what the
senses will add up to next (the fused state). The brain's own frozen memory carries that forward, and so on for
25 turns, leaving every choice after the first to the spider's habits. Along the way it predicts the costs.
"""

import torch
from torch import nn
import torch.nn.functional as F

from .brain import ACTIONS, STEPS, Brain, center
from .foresee import options
from .live import VisualPolicy
from .record_ahead import SPREAD

TURNS = 25
WAYS = 6 + len(ACTIONS) + len(STEPS)


def describe(pick, travel, aim):
    """One choice as numbers, and what is seen in its direction. pick: [n, 4] in the order act, step, travel, aim.

    Parts that the action does not use are left at zero, so they cannot leak anything.
    """
    act = pick[:, 0].long()
    move, reach = (act == 1).float()[:, None], (act >= 2).float()[:, None]
    way = torch.deg2rad(torch.where(act == 1, center(pick[:, 2].long()), center(pick[:, 3].long())).float())
    turn = torch.stack((way.sin(), way.cos()), 1)
    code = torch.cat((F.one_hot(act, len(ACTIONS)).float(), F.one_hot(pick[:, 1].long(), len(STEPS)).float() * move,
                      turn * move, turn * reach, move, reach), 1)
    seen = travel * move[..., None] + aim * reach[..., None]
    return code, seen.flatten(1)


class Ahead(nn.Module):
    def __init__(self, memory=160, size=64, width=256):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(2 * memory + WAYS + len(SPREAD) * size, width), nn.GELU(),
                                   nn.Dropout(0.1), nn.Linear(width, width), nn.Tanh())
        self.carry = nn.GRUCell(2 * memory, width)
        self.change = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, memory))
        self.cost = nn.Sequential(nn.Linear(width + memory, 128), nn.GELU(), nn.Linear(128, 1))
        self.after = nn.Sequential(nn.Linear(width + memory, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
        nn.init.zeros_(self.change[-1].weight)  # It starts from "nothing changes".
        nn.init.zeros_(self.change[-1].bias)

    def forward(self, gru, state, fused, code, seen, turns=TURNS):
        """Predicted memory states and costs for each turn ahead, and the worth of what lies beyond."""
        plan, states, costs = self.start(torch.cat((state, fused, code, seen), 1)), [], []
        for _ in range(turns):
            plan = self.carry(torch.cat((state, fused), 1), plan)
            fused = F.relu(fused + self.change(plan))
            state = gru(fused[:, None], state[None].contiguous())[0][:, 0]
            states.append(state)
            costs.append(self.cost(torch.cat((plan, state), 1))[:, 0])
        return torch.stack(states, 1), torch.stack(costs, 1), self.after(torch.cat((plan, state), 1))[:, 0]


class LookingPolicy(VisualPolicy):
    """The unchanged brain, which leaves its own choice only if another looks better by `margin` meals."""

    def __init__(self, run, actor, path, ahead, margin, seed, many=6, warm=1.0):
        import numpy as np

        super().__init__(run, actor, path)
        saved = torch.load(ahead, weights_only=True)
        self.ahead = Ahead(**saved["config"]).eval()
        self.ahead.load_state_dict(saved["state"])
        self.scale, self.margin, self.many, self.warm = saved["scale"], margin, many, warm
        self.dice, self.changed, self.now = np.random.default_rng((seed, 13)), 0, {}
        self.net.fuse.register_forward_hook(lambda m, i, o: self.now.update(fused=o))
        self.net.memory.register_forward_hook(lambda m, i, o: self.now.update(state=o[0][0]))
        see = self.net.see_ring

        def see_ring(*x):
            self.now["ring"] = see(*x)
            return self.now["ring"]

        self.net.see_ring = see_ring

    def decide(self, scores):
        choices = options(scores, self.dice, self.many, self.warm)
        n = len(choices)
        if n == 1:
            return choices[0]
        pick = torch.tensor([[c[k] for k in ("act", "step", "travel", "aim")] for c in choices])
        ring = self.now["ring"][0, 0]
        near = torch.tensor(SPREAD)
        beside = [ring[(pick[:, i, None] + near) % len(ring)] for i in (2, 3)]
        with torch.no_grad():
            code, seen = describe(pick, *beside)
            # The memory hook also fires while looking ahead, so take this turn's state first.
            state, fused = self.now["state"].expand(n, -1), self.now["fused"].expand(n, -1)
            _, cost, after = self.ahead(self.net.memory, state, fused, code, seen)
        worth = ((cost.sum(1) + after) * self.scale).numpy()
        best = int(worth.argmax())
        if worth[best] - worth[0] <= self.margin:
            return choices[0]
        self.changed += 1
        return choices[best]
