"""Selection semantics and the actual Optuna pruning protocol."""

import json
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("optuna")
pytest.importorskip("timm")
import optuna
from optuna.trial import TrialState

import sweep
from sweep import drive_study, export_study, make_plan, pruning_callback
from train import load_config
from vision import TrainConfig


def test_matched_plan_includes_reference_and_preserves_frozen_compiled_settings():
    chosen = make_plan(Path("configs/sweep-gaussian.toml"))
    designs = []
    for backbone, entry in chosen["studies"].items():
        designs.append([row["params"] for row in entry["trials"]])
        assert len(entry["trials"]) == 12
        assert entry["trials"][0]["params"] == {
            "head_lr": 0.001,
            "weight_decay": 0.01,
            "hidden_dim": 256,
            "dropout": 0.1,
        }
        for row in entry["trials"]:
            config = TrainConfig.model_validate(row["train_config"])
            assert config.backbone == backbone and config.segmentation is None
            assert config.freeze_backbone and config.compile_model
            assert config.loss == "gaussian_nll"
            assert config.selection_metric == "calorie_nll"
            assert config.epochs == 30 and config.seed == 42
            assert config.batch_size == 32 and config.precision == "float32"
    assert designs[0] == designs[1] == designs[2]


def test_clipseg_plan_keeps_matched_head_proposals_and_pins_masks():
    stock = make_plan(Path("configs/sweep-gaussian.toml"))
    chosen = make_plan(Path("configs/sweep-clipseg-gaussian.toml"))
    assert "segmentation.py" in chosen["sources"]
    for backbone, entry in chosen["studies"].items():
        path = Path(f"configs/{backbone}-clipseg-gaussian.toml")
        assert entry["reference"] == str(path)
        reference, _ = load_config(path, [])
        assert reference.segmentation is not None
        expected_segmentation = reference.segmentation.model_dump()
        expected_segmentation["revision"] = chosen["protocol"]["clipseg_revision"]
        assert [row["params"] for row in entry["trials"]] == [
            row["params"] for row in stock["studies"][backbone]["trials"]
        ]
        for row in entry["trials"]:
            config = row["train_config"]
            assert config["segmentation"] == expected_segmentation
            assert config["selection_metric"] == "calorie_nll"


def test_clipseg_runner_passes_planned_masks_to_trainer(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    spec = tmp_path / "sweep.toml"
    original = Path("configs/sweep-clipseg-gaussian.toml").read_text()
    original_hash = tomllib.loads(original)["manifest_sha256"]
    spec.write_text(
        original.replace("trials_per_backbone = 12", "trials_per_backbone = 2")
        .replace('backbones = ["resnet", "swin", "dino"]', 'backbones = ["resnet"]')
        .replace(original_hash, sweep.sha256(manifest))
    )
    plan = tmp_path / "plan.json"
    sweep.plan(spec, plan)
    chosen = json.loads(plan.read_text())
    trained = []

    def fake_training(reference, manifest_path, output, overrides, **kwargs):
        assert manifest_path == manifest
        assert reference.name == "resnet-clipseg-gaussian.toml"
        config, _ = load_config(reference, overrides)
        trained.append(config.model_dump(mode="json"))
        return {
            "epochs": 30,
            "best_epoch": 10,
            "best_selection_score": 5.0,
            "stopped_early": False,
            "total_seconds": 0.0,
        }

    monkeypatch.setattr(sweep, "run_training", fake_training)
    output = tmp_path / "study"
    sweep.run(plan, "resnet", manifest, output)
    sweep.run(plan, "resnet", manifest, output, resume=True)
    assert trained == [
        row["train_config"] for row in chosen["studies"]["resnet"]["trials"]
    ]
    summary = json.loads((output / "study-summary.json").read_text())
    assert summary["study_name"] == "clipseg-gaussian-pilot-resnet"
    assert summary["counts"]["COMPLETE"] == 2


def test_real_pruner_cuts_bad_trial_at_ten_and_compares_best_so_far(tmp_path):
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=10, reduction_factor=2
        ),
    )
    stopped = []

    def objective(trial):
        callback = pruning_callback(trial, {"pruning_epochs": [10, 20]})
        # Trial 2 is best at epoch 1 but worsens: comparisons use its best checkpoint.
        for epoch in range(1, 31):
            score = (
                [10, 11, 9][trial.number] if epoch == 1 else [10, 11, 12][trial.number]
            )
            if callback(
                {"epoch": epoch, "validation": {"nll": {"calories_kcal": score}}}
            ):
                stopped.append((trial.number, epoch))
                raise optuna.TrialPruned()
        return [10, 11, 9][trial.number]

    study.optimize(objective, n_trials=3)
    assert stopped == [(1, 10)]
    assert [t.state for t in study.trials] == [
        TrialState.COMPLETE,
        TrialState.PRUNED,
        TrialState.COMPLETE,
    ]
    assert study.best_trial.number == 2
    export_study(study, tmp_path, 0)
    assert json.loads((tmp_path / "study-summary.json").read_text())["best_trial"] == 2


def test_sqlite_resume_reuses_running_trial_and_skips_completed_trials(tmp_path):
    storage = f"sqlite:///{tmp_path / 'study.db'}"
    study = optuna.create_study(
        study_name="resume", storage=storage, direction="minimize"
    )
    for x in range(3):
        study.enqueue_trial({"x": x})
    first_ids = []

    def interrupted(trial):
        x = trial.suggest_int("x", 0, 2)
        first_ids.append((trial.number, trial._trial_id))
        if x == 1:
            trial.report(5.0, step=10)
            raise KeyboardInterrupt("simulate process preemption")
        return 6.0

    with pytest.raises(KeyboardInterrupt):
        drive_study(study, interrupted, tmp_path, 0, 3)
    assert [t.state for t in study.trials] == [
        TrialState.COMPLETE,
        TrialState.RUNNING,
        TrialState.WAITING,
    ]
    restored = optuna.load_study(study_name="resume", storage=storage)
    resumed_ids = []

    def resumed(trial):
        resumed_ids.append((trial.number, trial._trial_id))
        if trial.number == 1:
            assert restored.trials[1].intermediate_values == {10: 5.0}
        return float(trial.suggest_int("x", 0, 2))

    drive_study(restored, resumed, tmp_path, 0, 3)
    assert resumed_ids[0] == first_ids[-1]
    assert [number for number, _ in resumed_ids] == [1, 2]
    assert len(restored.trials) == 3
    assert all(t.state == TrialState.COMPLETE for t in restored.trials)


def test_pruning_decision_survives_new_competitors_and_interrupted_rung_write():
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.SuccessiveHalvingPruner(
            min_resource=10, reduction_factor=2
        ),
    )
    protocol = {"pruning_epochs": [10, 20]}
    first = study.ask()
    row = {"epoch": 10, "validation": {"nll": {"calories_kcal": 10.0}}}
    assert pruning_callback(first, protocol)(row) is False
    second = study.ask()
    second.report(1.0, step=10)
    second.should_prune()
    reconnected = optuna.trial.Trial(study, first._trial_id)
    assert pruning_callback(reconnected, protocol, initial_best=10.0)(row) is False
    with pytest.raises(ValueError, match="persisting a pruning decision"):
        pruning_callback(second, protocol, initial_best=1.0)(
            {"epoch": 10, "validation": {"nll": {"calories_kcal": 1.0}}}
        )
