"""Periodic passage through the Freight Quarter, independent of deaths."""
import math
from spider_sim.lifecycle import BEAST, clone_actor, new_id

DEFAULT_INTERVAL = 100
FOUNDER_HUNGER = 0.5
GATE = "Gate of Two Peoples"
LIFT = "Broken Lift"


class Courier:
    goal = "deliver"

    def __init__(self, world, actor, target):
        self.world, self.actor, self.target = world, actor, target

    def choose(self, obs):
        x, y = self.world.positions[self.actor][:2]
        dx, dy = self.target[0]-x, self.target[1]-y
        return dict(action="move", heading_deg=math.degrees(math.atan2(dy,dx)),
                    distance_ft=min(30., math.hypot(dx,dy)), courier=True)


class MessengerSchedule:
    def __init__(self, world, policies, interval=DEFAULT_INTERVAL):
        if not isinstance(interval, int) or interval < 1:
            raise ValueError("Messenger interval must be a positive number of rounds")
        if world.elapsed_seconds == 0:
            for founder in world.spiders:
                world.hunger[founder] = FOUNDER_HUNGER
        self.interval = interval
        self.stops = {}
        for zone, landmark in [(GATE,"gate_of_two_peoples_entrance"), (LIFT,"broken_lift_shaft")]:
            p = world.geometry.landmarks[landmark]
            self.stops[zone] = (p.x,p.y,zone)
        self.actor = BEAST
        self.sent = 0
        self.delivered = 0
        self.lost = 0
        self.next_round = 1
        self.departed = set()
        self.dispatch(world, policies)

    def dispatch(self, world, policies):
        self.origin, self.destination = (GATE,LIFT) if self.sent%2 == 0 else (LIFT,GATE)
        position = self.stops[self.origin]
        if self.sent:
            self.actor = new_id(world, BEAST+"_")
            clone_actor(world, BEAST, self.actor, f"Shadowbeast courier {self.sent+1}", position)
        else:
            world.positions[self.actor] = position
        policies[self.actor] = Courier(world, self.actor, self.stops[self.destination])
        self.arrival_round = self.next_round
        self.sent += 1
        self.next_round += self.interval

    def begin(self, world, policies):
        current = world.elapsed_seconds//6 + 1
        if current >= self.next_round:
            if self.actor is None:
                self.dispatch(world, policies)
            else:
                # Skip a slot if the previous crossing has not finished.
                self.next_round += self.interval
        if self.actor and current == self.arrival_round:
            world.lifecycle_events.append(dict(event="courier_arrived", actor=self.actor,
                                               origin=self.origin, destination=self.destination))

    def finish(self, world):
        if self.actor is None:
            return
        actor = self.actor
        if world.config.characters[actor].character.current_hp <= 0:
            self.lost += 1
            kind = "courier_killed"
        elif math.dist(world.positions[actor][:2], self.stops[self.destination][:2]) < 1e-6:
            self.delivered += 1
            kind = "courier_delivered"
            self.departed.add(actor)
        else:
            return
        world.active.discard(actor)
        world.lifecycle_events.append(dict(event=kind, actor=actor, destination=self.destination))
        self.actor = None

    def metrics(self):
        return dict(couriers=self.sent, delivered=self.delivered, lost=self.lost,
                    in_transit=int(self.actor is not None))
