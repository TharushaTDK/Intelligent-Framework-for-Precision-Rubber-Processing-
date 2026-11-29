"""Component 3 smart drying recommendations: pure rule tests (no database)."""

import re
from datetime import datetime, timedelta, timezone

import pytest

from backend.app.services.smokehouse_recommendations import (
    VALIDATED_OPERATING_RANGE,
    LayerPoint,
    derive_layer_recommendations,
)

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)


def series(*values, last_minutes_ago=2, step=10):
    """values: (temp, humidity, remaining_hours, label), oldest first, 10 min apart."""
    n = len(values)
    return [
        LayerPoint(NOW - timedelta(minutes=last_minutes_ago + step * (n - 1 - i)), t, h, rem, label)
        for i, (t, h, rem, label) in enumerate(values)
    ]


def run(points, **kw):
    kw.setdefault("batch_active", True)
    kw.setdefault("health_details", [])
    kw.setdefault("other_layers_remaining", {})
    return derive_layer_recommendations("L1", points, now=NOW, **kw)


def codes(result):
    return [r.code for r in result.recommendations]


NORMAL_STALLED = series(*[(50.0, 60.0, 40.0, "Normal")] * 7)  # 60 min, remaining not decreasing
NORMAL_PROGRESS = series(*[(50.0, 60.0, 40.0 - i, "Normal") for i in range(7)])


def test_no_validated_range_is_configured():
    assert VALIDATED_OPERATING_RANGE is None


def test_inactive_batch_and_no_data():
    assert codes(run(NORMAL_PROGRESS, batch_active=False)) == ["batch_not_running"]
    result = run([])
    assert result.status == "no_data" and codes(result) == ["no_data"]


def test_steady_when_nothing_to_report():
    result = run(NORMAL_PROGRESS)
    assert codes(result) == ["steady"] and result.status == "ok"
    assert "not a guarantee" in result.recommendations[0].message


def test_critical_first_and_blocks_heat_topics():
    points = NORMAL_STALLED[:-1] + series((70.0, 20.0, 40.0, "Critical"))
    result = run(points, other_layers_remaining={"L2": 10.0})
    assert codes(result)[0] == "fire_risk_critical"
    assert result.recommendations[0].severity == "critical"
    assert "Do not add fuel or increase heat" in result.recommendations[0].title
    assert "progress_stalled" not in codes(result) and "layer_uneven" not in codes(result)


def test_warning_blocks_heat_topics_and_recent_alert_keeps_blocking():
    warning = run(NORMAL_STALLED[:-1] + series((60.0, 30.0, 40.0, "Warning")))
    assert codes(warning)[0] == "fire_risk_warning" and "progress_stalled" not in codes(warning)
    # Back to Normal, but a Warning within the last hour: still no heat-supply advice.
    recent = series(*([(50.0, 60.0, 40.0, "Normal")] * 4 + [(60.0, 30.0, 40.0, "Warning")] + [(50.0, 60.0, 40.0, "Normal")] * 2))
    assert "progress_stalled" not in codes(run(recent))


def test_other_layer_at_risk_blocks_heat_topics():
    result = run(NORMAL_STALLED, other_layers_remaining={"L2": 10.0}, other_layers_elevated=True)
    assert "progress_stalled" not in codes(result) and "layer_uneven" not in codes(result)


def test_stale_data_blocks_heat_topics():
    stale = series(*[(50.0, 60.0, 40.0, "Normal")] * 7, last_minutes_ago=45)
    result = run(stale, other_layers_remaining={"L2": 10.0})
    assert result.status == "stale" and codes(result)[0] == "data_stale"
    assert not {"progress_stalled", "layer_uneven", "humidity_rising"} & set(codes(result))


def test_monitoring_problem_blocks_heat_topics():
    result = run(NORMAL_STALLED, health_details=["Layer L1 sensor reports read_error."])
    assert "monitoring_problem" in codes(result) and "progress_stalled" not in codes(result)


def test_progress_stalled_only_when_safe_and_fresh():
    result = run(NORMAL_STALLED)
    assert codes(result) == ["progress_stalled"]
    rec = result.recommendations[0]
    assert "Do not raise the temperature because of this alone" in rec.message
    assert any("40.0 h" in reason for reason in rec.reasons)


def test_short_history_gives_no_trend_advice():
    assert codes(run(NORMAL_STALLED[-2:])) == ["steady"]


def test_humidity_rising():
    rising = series(*[(50.0, 50.0 + 2 * i, 40.0 - i, "Normal") for i in range(7)])
    result = run(rising)
    assert "humidity_rising" in codes(result)
    assert any("50.0 %" in r and "62.0 %" in r for r in result.recommendations[0].reasons)


def test_uneven_layers_needs_a_clear_gap():
    assert "layer_uneven" in codes(run(NORMAL_PROGRESS, other_layers_remaining={"L2": 20.0, "L3": 30.0}))
    assert "layer_uneven" not in codes(run(NORMAL_PROGRESS, other_layers_remaining={"L2": 33.0}))  # gap 1 h


def test_model_at_or_below_zero_asks_to_check_dryness():
    result = run(series(*[(55.0, 30.0, 1.0 - i, "Normal") for i in range(4)]))
    assert "check_dryness" in codes(result)
    assert any("shown as 0 h" in r for r in result.recommendations[0].reasons)


MORE_HEAT = re.compile(r"\b(increase|raise|turn up|add)\b (the )?(heat|temperature|fire|fuel)", re.I)
FORBIDDEN = [
    re.compile(r"\b(set|keep|hold|bring)\b[^.]{0,30}\b\d+(\.\d+)?\s*°C", re.I),  # a target temperature
    re.compile(r"\btarget\b", re.I),
    re.compile(r"\b(reduce|shorten|cut)s?\b[^.]{0,30}drying time by\b", re.I),  # promised reduction
]


def advises_more_heat(text):
    """A sentence mentioning more heat/fuel must negate it before that phrase."""
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for match in MORE_HEAT.finditer(sentence):
            if not re.search(r"\b(do not|don't|not|never)\b", sentence[: match.start()], re.I):
                return True
    return False


def test_scanner_catches_unsafe_wording():
    assert advises_more_heat("Increase the heat to dry faster.")
    assert not advises_more_heat("Do not add fuel or increase heat.")


@pytest.mark.parametrize(
    "points,kw",
    [
        (NORMAL_STALLED, {}),
        (NORMAL_PROGRESS, {"other_layers_remaining": {"L2": 5.0}}),
        (NORMAL_STALLED[:-1] + series((70.0, 20.0, 40.0, "Critical")), {}),
        (NORMAL_STALLED[:-1] + series((60.0, 30.0, -3.0, "Warning")), {}),
        (series(*[(50.0, 50.0 + 3 * i, 40.0, "Normal") for i in range(7)]), {"other_layers_remaining": {"L2": 1.0}}),
        (series(*[(50.0, 60.0, 40.0, "Normal")] * 7, last_minutes_ago=90), {}),
    ],
)
def test_no_message_advises_more_heat_names_a_target_or_promises_time(points, kw):
    for rec in run(points, **kw).recommendations:
        text = f"{rec.title}. {rec.message}"
        assert not advises_more_heat(text), (rec.code, text)
        for pattern in FORBIDDEN:
            assert not pattern.search(text), (rec.code, text)
