class ModelSelector:
    def select(self, results, metric="f1"):
        best = None
        best_score = -1

        for result in results:
            score = result["metrics"].get(metric, 0)

            if score > best_score:
                best_score = score
                best = result

        return best