from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


class Evaluator:
    def evaluate(self, model, X, y):
        y_pred = model.predict(X)

        results = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, pos_label="Yes"),
            "recall": recall_score(y, y_pred, pos_label="Yes"),
            "f1": f1_score(y, y_pred, pos_label="Yes"),
        }

        # ROC AUC requires probabilities
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X)[:, 1]
            # convert y to binary for roc_auc
            y_binary = (y == "Yes").astype(int)
            results["roc_auc"] = roc_auc_score(y_binary, y_prob)

        return results