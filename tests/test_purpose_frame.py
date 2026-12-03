# SPDX-License-Identifier: AGPL-3.0-only

"""目的帧：模型直出帧的归一化，以及目的推断返回 frame 的契约。"""

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from dba_pipeline.core.purpose_frame import (
    NEUTRAL, compile_frame, frame_from_spec,
)
from dba_pipeline.llm.inference import InferenceEngine


def test_frame_from_spec_normalizes_keys_and_values():
    frame = frame_from_spec({
        "types": {"EMOTION": 1.2, "status": "0.6", "bogus": 1.0},
        "relations": {"causal": -1.0, "attribute": 0.5},
    })

    assert frame.types == {"emotion": 1.0, "status": 0.6}
    assert frame.relations == {"attribute": 0.5}
    assert frame.dominant_type == "emotion"


def test_frame_from_spec_empty_or_invalid_is_neutral():
    sparse = {"types": {}, "relations": {}}
    only_zero = {"types": {"emotion": 0.0}, "relations": {"causal": 0.0}}
    bad_keys = {"types": {"feeling": 1.0}, "relations": {"belongs_to": 1.0}}
    not_dict = {"types": "emotion", "relations": [1.0]}
    non_finite = {"types": {"emotion": float("nan")}, "relations": {"causal": float("inf")}}

    for spec in (None, {}, sparse, only_zero, bad_keys, not_dict, non_finite):
        assert frame_from_spec(spec) is NEUTRAL


def test_frame_from_spec_relations_only_leaves_type_unconstrained():
    frame = frame_from_spec({"relations": {"causal": 1.0}})

    assert frame.types == {}
    assert frame.relations == {"causal": 1.0}
    assert frame.type_affinity("anything") == 1.0


def test_compile_frame_remains_deterministic_fallback():
    frame = compile_frame(["倾诉连续加班的疲惫"])
    assert frame.dominant_type == "emotion"
    assert compile_frame(["无法归类的说法"]) is NEUTRAL


def test_infer_purpose_no_longer_emits_frame():
    payload = (
        '{"status": "疲惫", "query_type": "emotional", "temporal": false, '
        '"condense": false, "state": false, "purposes": ["倾诉"]}'
    )
    engine = InferenceEngine(FakeListChatModel(responses=[payload]))

    result = engine.infer_purpose("这周真的挺累的。")

    assert result["purposes"] == ["倾诉"]
    assert "frame" not in result


def test_infer_frame_compiles_purposes():
    payload = (
        '{"types": {"emotion": 1.0, "status": 0.5}, '
        '"relations": {"causal": 1.0}}'
    )
    engine = InferenceEngine(FakeListChatModel(responses=[payload]))

    spec = engine.infer_frame(["倾诉连续加班的疲惫", "寻求理解"])

    assert frame_from_spec(spec).dominant_type == "emotion"


def test_infer_frame_empty_purposes_skips_model():
    engine = InferenceEngine(FakeListChatModel(responses=[]))

    assert engine.infer_frame([]) == {"types": {}, "relations": {}}


def test_infer_frame_failure_returns_empty_frame():
    engine = InferenceEngine(FakeListChatModel(responses=["", ""]))

    assert engine.infer_frame(["倾诉"]) == {"types": {}, "relations": {}}
