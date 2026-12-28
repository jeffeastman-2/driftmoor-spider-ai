from experiments.djepa2g1.factories import Sources


class Deferred(Sources):
    """Use the existing sampler, retry next round only on exhaustion."""

    def birthplace(self, w, root):
        try:
            return super().birthplace(w, root)
        except RuntimeError as exc:
            if not str(exc).startswith("All sites blocked for "):
                raise
            self.__dict__.setdefault("delays", []).append(
                (w.elapsed_seconds // 6 + 1, root)
            )
            return None
