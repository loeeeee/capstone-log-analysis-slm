from capstone.eval.metrics.anomaly import anomaly_metrics
from capstone.eval.metrics.calibration import calibration_metrics
from capstone.eval.metrics.rca import rca_metrics


def test_anomaly_metrics_hand_checked():
    preds = ["abnormal", "abnormal", "normal", "normal", "abnormal"]
    golds = ["abnormal", "normal", "normal", "normal", "abnormal"]
    m = anomaly_metrics(preds, golds)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (2, 1, 2, 0)
    assert m["precision"] == 0.6667
    assert m["recall"] == 1.0
    assert m["f1"] == 0.8
    assert m["accuracy"] == 0.8


def test_rca_accuracy_and_grounding():
    preds = ["MEM", "CPU", "WEIRD"]
    golds = ["MEM", "CPU", "CPU"]
    cands = [["MEM", "CPU"], ["MEM", "CPU"], ["MEM", "CPU"]]
    m = rca_metrics(preds, golds, cands)
    assert m["accuracy"] == 0.6667
    assert m["grounding"] == 0.6667


def test_calibration_perfect_and_bad():
    conf = [1.0, 1.0, 0.0, 0.0]
    correct = [1, 1, 0, 0]
    m = calibration_metrics(conf, correct)
    assert m["ece"] == 0.0 and m["brier"] == 0.0
    m2 = calibration_metrics([1.0, 1.0], [0, 0])
    assert m2["ece"] == 1.0 and m2["brier"] == 1.0
