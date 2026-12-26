"""Age-dependent maximum movement, separate from the goal-mask trials."""

from .development import Development


def speed(age):
    return 5.0 + 25.0 * min(1.0, max(0, age) / Development.maturity)


class GrowingStride(Development):
    @staticmethod
    def movement_cap(world, actor):
        born = world.juveniles[actor]["born"]
        return speed((world.elapsed_seconds - born) // 6)

    @staticmethod
    def stride(command, speed_ft):
        if command["action"] != "move":
            return command
        # Roaming may use half the budget. Pursuit can use the entire budget.
        # Never enlarge an intentional short step or overshoot the target.
        limit = (
            speed_ft / 2
            if command.get("turn_reason", "").startswith(("roam_", "blocked_roam"))
            else speed_ft
        )
        return dict(command, distance_ft=min(command.get("distance_ft", 10), limit))
