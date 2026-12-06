"""Point-in-time audit must reject backfilled availability without labels."""

import pandas as pd

from stock_pipeline.ml.point_in_time import audit_next_open_availability


def _bars():
    dates = pd.date_range("2026-10-29", periods=5, freq="B", tz="UTC")
    rows = []
    for symbol in ("AAA", "BBB"):
        for day in dates:
            rows.append({
                "ticker": symbol, "date": day,
                "as_of_time": day + pd.Timedelta(hours=21),
                "quality_finished_at": day + pd.Timedelta(hours=21, minutes=5),
            })
    return pd.DataFrame(rows)


def test_timely_rows_need_a_contiguous_window_for_each_symbol():
    frame = _bars()
    report = audit_next_open_availability(
        frame, symbols=["AAA", "BBB"], required_sessions=4,
    )
    assert report["point_in_time_window_ready"] is True
    assert report["per_symbol"]["AAA"]["latest_contiguous_eligible_sessions"] == 5
    assert report["holdout_labels_scored"] is False

    # A late quality decision on the newest comparable session breaks the
    # prospective suffix even though older sessions remain timely.
    mask = (frame["ticker"] == "BBB") & (frame["date"] == frame["date"].unique()[-1])
    frame.loc[mask, "quality_finished_at"] = pd.Timestamp("2026-11-30T12:00:00Z")
    blocked = audit_next_open_availability(
        frame, symbols=["AAA", "BBB"], required_sessions=4,
    )
    assert blocked["point_in_time_window_ready"] is False
    assert blocked["per_symbol"]["BBB"]["latest_contiguous_eligible_sessions"] == 0


def test_historical_backfill_cannot_be_relabelled_as_point_in_time():
    frame = _bars()
    frame["as_of_time"] = pd.Timestamp("2026-11-30T12:00:00Z")
    frame["quality_finished_at"] = pd.Timestamp("2026-11-30T12:00:00Z")
    report = audit_next_open_availability(
        frame, symbols=["AAA", "BBB"], required_sessions=3,
    )
    assert report["point_in_time_window_ready"] is False
    assert report["per_symbol"]["AAA"]["available_before_next_open"] == 0


def test_missing_session_cannot_shift_the_next_open_or_extend_the_suffix():
    frame = _bars()
    first, missing = frame["date"].unique()[:2]
    frame = frame.loc[frame["date"] != missing].copy()
    frame.loc[frame["date"] == first, "quality_finished_at"] = pd.Timestamp("2026-10-30T15:00Z")
    report = audit_next_open_availability(frame, symbols=["AAA", "BBB"], required_sessions=4)
    assert report["point_in_time_window_ready"] is False
    assert first.date().isoformat() not in report["per_symbol"]["AAA"]["eligible_feature_sessions"]
