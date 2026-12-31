"""Text overlap metrics for a shared set of generated responses."""
from statistics import mean


def score_predictions(predictions, references):
    from rouge_score import rouge_scorer
    import sacrebleu

    if not predictions or len(predictions) != len(references):
        raise ValueError("Predictions and references must have the same nonzero length.")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    scores = [scorer.score(reference, prediction) for prediction, reference in zip(predictions, references)]
    result = {key: mean(row[key].fmeasure for row in scores) for key in ("rouge1", "rouge2", "rougeL")}
    result["bleu"] = sacrebleu.corpus_bleu(
        predictions, [references], tokenize="13a", smooth_method="none"
    ).score / 100
    return result
