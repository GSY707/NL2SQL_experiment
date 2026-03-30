from src.scripts.run_batch_test import (
    build_group_limits,
    compute_default_max_workers,
    select_next_experiment_index,
)


def test_build_group_limits_uses_one_worker_per_gemini_model():
    provider_limits = {
        "deepseek": 10,
        "longcat": 10,
        "vectorengine": 10,
        "gemini": 1,
    }
    models = [
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "deepseek-chat",
    ]

    group_limits = build_group_limits(models, provider_limits, gemini_model_workers=1)

    assert group_limits["gemini::gemini-2.0-flash-lite"] == 1
    assert group_limits["gemini::gemini-2.5-flash-lite"] == 1
    assert group_limits["gemini::gemini-3.1-flash-lite-preview"] == 1
    assert group_limits["deepseek"] == 10


def test_compute_default_max_workers_uses_total_group_capacity():
    group_limits = {
        "gemini::gemini-2.0-flash-lite": 1,
        "gemini::gemini-2.5-flash-lite": 1,
        "gemini::gemini-3.1-flash-lite-preview": 1,
        "deepseek": 10,
    }

    assert compute_default_max_workers(group_limits, total_experiments=24) == 13
    assert compute_default_max_workers(group_limits, total_experiments=8) == 8


def test_select_next_experiment_index_skips_saturated_group():
    pending_experiments = [
        ("cosql", "gemini-2.0-flash-lite", "baseline_direct"),
        ("cosql", "gemini-2.5-flash-lite", "baseline_direct"),
        ("cosql", "deepseek-chat", "baseline_direct"),
    ]
    active_by_group = {
        "gemini::gemini-2.0-flash-lite": 1,
        "gemini::gemini-2.5-flash-lite": 0,
        "deepseek": 0,
    }
    group_limits = {
        "gemini::gemini-2.0-flash-lite": 1,
        "gemini::gemini-2.5-flash-lite": 1,
        "deepseek": 10,
    }

    next_index = select_next_experiment_index(
        pending_experiments,
        active_by_group,
        group_limits,
    )

    assert next_index == 1


def test_select_next_experiment_index_returns_none_when_all_groups_full():
    pending_experiments = [
        ("cosql", "gemini-2.0-flash-lite", "baseline_direct"),
        ("cosql", "gemini-2.5-flash-lite", "baseline_direct"),
    ]
    active_by_group = {
        "gemini::gemini-2.0-flash-lite": 1,
        "gemini::gemini-2.5-flash-lite": 1,
    }
    group_limits = {
        "gemini::gemini-2.0-flash-lite": 1,
        "gemini::gemini-2.5-flash-lite": 1,
    }

    next_index = select_next_experiment_index(
        pending_experiments,
        active_by_group,
        group_limits,
    )

    assert next_index is None