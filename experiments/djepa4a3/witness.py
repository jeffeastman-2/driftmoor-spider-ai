from spider_sim.retina import _render


def positive_ray(g, poses, actor):
    # +1 degree clockwise, +1 degree elevation is an actual 2-degree receptor.
    data = _render(g, (poses, []), actor, fields=(((1,), (1,)), ((), ())))
    return data["forward"]["depth"][0][0] > 0
