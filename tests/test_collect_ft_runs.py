import json

from scripts.collect_ft_runs import pick, read_run


def _run(tmp_path, name, target, lr, seed, dev_mean, finished=True):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"target": target, "lr": lr, "seed": seed, "gpu": "A100", "git_commit": "x"}))
    (d / "summary.json").write_text(json.dumps({"finished": finished}))
    (d / "dev_metric.json").write_text(json.dumps({"dev_es": dev_mean, "dev_ru": dev_mean, "dev_ar": dev_mean,
                                                   "dev_mean": dev_mean}))
    (d / "train_log.csv").write_text("step,loss,lr,seconds\n1,2.0,1e-5,6\n2,1.5,2e-5,12\n")
    return d


def test_read_run_takes_the_last_log_line_and_skips_unfinished(tmp_path):
    r = read_run(_run(tmp_path, "a", "lm", 1e-4, 0, 0.5))
    assert r["steps"] == 2 and r["final_loss"] == 1.5 and r["minutes"] == 0.2 and r["dev_mean"] == 0.5
    assert read_run(_run(tmp_path, "b", "lm", 2e-4, 0, 0.9, finished=False)) is None


def test_pick_highest_dev_mean_ties_to_lower_lr():
    sweep = [{"target": "lm", "lr": 5e-5, "dev_mean": 0.4}, {"target": "lm", "lr": 1e-4, "dev_mean": 0.6},
             {"target": "lm", "lr": 2e-4, "dev_mean": 0.6}, {"target": "vision", "lr": 2e-4, "dev_mean": 0.3},
             {"target": "vision", "lr": 5e-5, "dev_mean": 0.5}]
    assert pick(sweep) == {"lm": 1e-4, "vision": 5e-5}
