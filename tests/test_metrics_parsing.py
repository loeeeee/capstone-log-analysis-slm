from capstone.eval.metrics.parsing import parsing_metrics


def test_perfect_predictions():
    golds = ["A <*>", "B <*> x", "A <*>"]
    m = parsing_metrics(golds.copy(), golds)
    assert m["pa"] == 1.0 and m["f1"] == 1.0 and m["ga"] == 1.0 and m["fga"] == 1.0 and m["fta"] == 1.0


def test_all_unparsed():
    golds = ["A <*>", "B <*>"]
    m = parsing_metrics([None, None], golds)
    assert m["pa"] == 0.0 and m["precision"] == 0.0 and m["recall"] == 0.0 and m["n_unparsed"] == 2


def test_group_accuracy_and_frequency_weighting():
    # gold: template T1 appears 3x, T2 appears 1x
    golds = ["T1 <*>", "T1 <*>", "T1 <*>", "T2 <*>"]
    # prediction over-splits T1 into two groups, gets T2 right
    preds = ["T1 a", "T1 a", "T1 b", "T2 <*>"]
    m = parsing_metrics(preds, golds)
    assert m["pa"] == 0.25  # only the T2 line matches exactly
    assert m["ga"] == 0.5  # one of two gold groups correctly grouped
    assert m["fga"] == 0.25  # frequency-weighted: only T2's single line is in a correct group


def test_template_f1_counts_distinct_templates():
    golds = ["A <*>", "A <*>", "B <*>", "C <*>"]
    preds = ["A <*>", "A <*>", "B <*>", "C nope"]
    m = parsing_metrics(preds, golds)
    # distinct-template F1: hits {A, B} -> P = 2/3, R = 2/3
    assert abs(m["fta"] - 2 / 3) < 1e-3
    assert abs(m["f1"] - 0.75) < 1e-3  # line-level: 3/4 exact
