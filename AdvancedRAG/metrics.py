import time

class MetricsTracker:
    def __init__(self):
        self.metrics = {}

    def start(self, key):
        self.metrics[key] = {"start": time.time()}

    def end(self, key):
        self.metrics[key]["end"] = time.time()
        self.metrics[key]["latency"] = (
            self.metrics[key]["end"] - self.metrics[key]["start"]
        )

    def get_latency(self):
        total = sum(v.get("latency", 0) for v in self.metrics.values())
        return total, self.metrics
    
    def estimate_tokens(text):
        return int(len(text.split()) * 1.3)
    
    COST_PER_1K_TOKENS = 0.002  # fake baseline

    def estimate_cost(tokens):
        return (tokens / 1000) * COST_PER_1K_TOKENS