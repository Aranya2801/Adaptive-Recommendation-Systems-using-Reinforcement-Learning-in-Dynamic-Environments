"""Page-Hinkley test for an upward change in the mean of a stream.

Used on the agent's signed prediction error (predicted - observed click).
When users move away from what the model learned, it starts over-predicting
and that stream moves up.

Reference: Page (1954), "Continuous inspection schemes", Biometrika.
"""


class PageHinkley:
    def __init__(self, delta=0.01, threshold=20.0, min_samples=300):
        self.delta = delta
        self.threshold = threshold
        self.min_samples = min_samples
        self.n_alarms = 0
        self._reset()

    def _reset(self):
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.cum_min = 0.0

    def update(self, x: float) -> bool:
        self.n += 1
        self.mean += (x - self.mean) / self.n
        self.cum += x - self.mean - self.delta
        self.cum_min = min(self.cum_min, self.cum)
        if self.n >= self.min_samples and self.cum - self.cum_min > self.threshold:
            self.n_alarms += 1
            self._reset()
            return True
        return False
