import json

from src.scripts.analyze_reflections_with_llm import (
    apply_canonical_modes,
    build_report_json,
    merge_mode_definitions,
    normalize_stage_a_payload,
    parse_json_response,
)


def test_parse_json_response_extracts_embedded_json():
    text = "prefix ```json\n{\"summary\": \"ok\", \"primary_failure_modes\": [\"wrong join\"]}\n``` suffix"
    payload = parse_json_response(text)
    assert payload["summary"] == "ok"
    assert payload["primary_failure_modes"] == ["wrong join"]


def test_normalize_stage_a_payload_sanitizes_fields():
    payload = normalize_stage_a_payload(
        {
            "summary": " summary ",
            "weighted_failure_modes": [
                {"label": "wrong join", "weight": 2},
                {"label": "wrong filter", "weight": 1},
            ],
            "primary_failure_modes": ["wrong join", ""],
            "secondary_failure_modes": "invalid",
            "mechanism_top_levels": [
                {"label": "推理失败", "weight": 3},
                {"label": "信息不足", "weight": 1},
            ],
            "mechanism_subcategories": [
                {"parent_label": "推理失败", "label": "wrong join path", "weight": 2},
                {"parent_label": "信息不足", "label": "missing schema check", "weight": 1},
            ],
            "evidence_spans": [
                {"source": "reflection", "text": "Used wrong join key."},
                "ignored",
            ],
            "minimal_fix_direction": " fix join key ",
            "confidence": "1.5",
            "needs_human_review": 0,
            "notes": " note ",
        }
    )
    assert payload["summary"] == "summary"
    assert payload["primary_failure_modes"] == ["wrong join"]
    assert payload["secondary_failure_modes"] == ["wrong filter"]
    assert payload["weighted_failure_modes"][0]["label"] == "wrong join"
    assert round(payload["weighted_failure_modes"][0]["weight"], 4) == 0.6667
    assert payload["mechanism_top_levels"][0]["label"] == "reasoning_failure"
    assert payload["mechanism_subcategories"][0]["parent_label"] == "reasoning_failure"
    assert payload["evidence_spans"] == [{"source": "reflection", "text": "Used wrong join key."}]
    assert payload["confidence"] == 1.0
    assert payload["needs_human_review"] is False


def test_merge_mode_definitions_merges_variants_by_canonical_id():
    merged = merge_mode_definitions(
        [
            {
                "canonical_mode_id": "wrong_join",
                "canonical_label": "wrong join",
                "definition": "join uses wrong key",
                "merged_variants": ["wrong join key"],
            },
            {
                "canonical_mode_id": "wrong_join",
                "canonical_label": "wrong join",
                "definition": "",
                "merged_variants": ["incorrect join path"],
            },
        ]
    )
    assert len(merged) == 1
    assert merged[0]["merged_variants"] == ["incorrect join path", "wrong join key"]


def test_apply_canonical_modes_and_report(tmp_path):
    rows = [
        {
            "sample_id": "s1",
            "strategy": "agent_heuristic",
            "model": "gemini-3-flash-preview",
            "difficulty": "extra",
            "db_id": "car_1",
            "analysis_status": "ok",
            "reflection_status": "ok",
            "weighted_failure_modes": [
                {"label": "Wrong Join Key", "weight": 0.7},
                {"label": "wrong year boundary", "weight": 0.3},
            ],
            "primary_failure_modes": ["Wrong Join Key"],
            "secondary_failure_modes": ["wrong year boundary"],
            "mechanism_top_levels": [
                {"label": "reasoning_failure", "weight": 0.8},
                {"label": "insufficient_information", "weight": 0.2},
            ],
            "mechanism_subcategories": [
                {"parent_label": "reasoning_failure", "label": "join path reasoning", "weight": 0.8},
                {"parent_label": "insufficient_information", "label": "missing schema verification", "weight": 0.2},
            ],
        },
        {
            "sample_id": "s2",
            "strategy": "workflow",
            "model": "gemini-3-flash-preview",
            "difficulty": "extra",
            "db_id": "car_1",
            "analysis_status": "missing_reflection_explanation",
            "reflection_status": "error",
            "weighted_failure_modes": [],
            "primary_failure_modes": [],
            "secondary_failure_modes": [],
            "mechanism_top_levels": [],
            "mechanism_subcategories": [],
        },
    ]
    canonical_modes = [
        {
            "canonical_mode_id": "wrong_join",
            "canonical_label": "wrong join",
            "definition": "join uses wrong relationship",
            "merged_variants": ["wrong join key"],
        },
        {
            "canonical_mode_id": "wrong_filter_boundary",
            "canonical_label": "wrong filter boundary",
            "definition": "comparison boundary is off",
            "merged_variants": ["wrong year boundary"],
        },
    ]
    canonical_mechanism_modes = [
        {
            "parent_label": "reasoning_failure",
            "canonical_mode_id": "join_path_reasoning",
            "canonical_label": "join path reasoning",
            "definition": "wrong relational path reasoning",
            "merged_variants": ["join path reasoning"],
        },
        {
            "parent_label": "insufficient_information",
            "canonical_mode_id": "missing_schema_verification",
            "canonical_label": "missing schema verification",
            "definition": "schema evidence not fully checked",
            "merged_variants": ["missing schema verification"],
        },
    ]

    remapped = apply_canonical_modes(rows, canonical_modes, canonical_mechanism_modes, tmp_path / "remapped.jsonl")
    assert remapped[0]["canonical_primary_failure_modes"] == ["wrong join"]
    assert remapped[0]["canonical_secondary_failure_modes"] == ["wrong filter boundary"]
    assert remapped[0]["canonical_weighted_failure_modes"][0]["label"] == "wrong join"
    assert round(remapped[0]["canonical_weighted_failure_modes"][0]["weight"], 4) == 0.7
    assert remapped[0]["canonical_mechanism_subcategories"][0]["parent_label"] == "reasoning_failure"

    report = build_report_json(remapped, canonical_modes, canonical_mechanism_modes)
    assert report["summary"]["total_rows"] == 2
    assert report["summary"]["analysis_ok"] == 1
    assert report["summary"]["rows_with_multiple_weighted_failure_modes"] == 1
    assert report["top_primary_modes"][0]["mode"] == "wrong join"
    assert report["top_weighted_failure_modes"][0]["mode"] == "wrong join"
    assert report["top_mechanism_top_levels"][0]["mode"] == "reasoning_failure"

    written = (tmp_path / "remapped.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(written[0])["sample_id"] == "s1"