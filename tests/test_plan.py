"""The render loop's plan: cycles, flush limits, window choice (no torch, no card)."""

import pytest

import plan

SHAPES = [(1, 24, 12, 96), (7, 8, 4, 96), (24, 24, 12, 96), (100, 24, 12, 96), (120, 24, 12, 48), (250, 80, 40, 120), (97, 16, 8, 96), (300, 48, 24, 96)]


def test_padded_shape_and_pads_centre_the_picture():
    assert plan.padded(1080, 1920) == (1152, 1920)
    assert plan.pads(1080, 1920) == (0, 0, 36, 36)
    assert plan.padded(12, 16) == (128, 128)
    assert plan.pads(12, 16) == (56, 56, 58, 58)
    assert plan.pads(1081, 1920) == (0, 0, 35, 36)  # an odd rest goes to the far side, as upstream's centre pad


def test_window_starts_like_upstream():
    assert plan.window_starts(10, 24, 12) == [0]
    assert plan.window_starts(24, 24, 12) == [0]
    assert plan.window_starts(60, 24, 12) == [0, 12, 24, 36]
    assert plan.window_starts(50, 24, 12) == [0, 12, 24, 26]  # the last window sits at the end


@pytest.mark.parametrize(("window", "stride", "cycle"), [(24, 12, 96), (80, 40, 120), (8, 4, 96), (48, 24, 96)])
def test_cycle_length_fits_windows_and_rvm_steps(window, stride, cycle):
    assert plan.cycle_frames(window, stride) == cycle
    assert cycle % plan.RVM_STEP == 0
    assert cycle % stride == 0
    assert cycle >= window


@pytest.mark.parametrize(("total", "window", "stride", "cycle"), SHAPES)
def test_cycles_take_every_frame_in_once(total, window, stride, cycle):
    cycles = plan.make_cycles(total, window, stride, cycle)

    assert cycles[0].first == 0
    assert cycles[-1].end == total
    assert all(a.end == b.first for a, b in zip(cycles, cycles[1:]))
    assert all(c.end - c.first <= cycle for c in cycles)


@pytest.mark.parametrize(("total", "window", "stride", "cycle"), SHAPES)
def test_every_window_runs_once_in_order_when_it_is_whole(total, window, stride, cycle):
    cycles = plan.make_cycles(total, window, stride, cycle)
    run = [w for c in cycles for w in c.windows]

    assert [w.first for w in run] == plan.window_starts(total, window, stride)
    assert [w.index for w in run] == list(range(len(run)))
    for c in cycles:
        assert all(w.end <= c.end for w in c.windows)  # its frames are in


@pytest.mark.parametrize(("total", "window", "stride", "cycle"), SHAPES)
def test_flush_limits_free_every_frame_once(total, window, stride, cycle):
    run = [w for c in plan.make_cycles(total, window, stride, cycle) for w in c.windows]

    finals = [w.final for w in run]
    assert finals == sorted(finals)
    assert finals[-1] == total  # after the last window nothing waits
    for w, nxt in zip(run, run[1:]):
        assert w.final == nxt.first  # a frame is final when the next window no longer reaches it
    frames_done = sum(b - a for a, b in zip([0, *finals], finals))
    assert frames_done == total


def test_last_window_may_wait_for_the_last_cycle():
    cycles = plan.make_cycles(100, 24, 12, 96)

    assert [len(c.windows) for c in cycles] == [7, 1]  # 0..96 holds windows up to 72; the one at 76 ends at 100


def test_nothing_runs_before_a_window_is_whole():
    cycles = plan.make_cycles(200, 80, 40, 40)

    assert cycles[0].windows == ()
    assert cycles[1].windows[0].first == 0  # whole once 80 frames are in


def test_peak_matches_upstream_table_at_its_points():
    assert plan.peak_gb(0.98, 8) == pytest.approx(3.25)
    assert plan.peak_gb(2.21, 24) == pytest.approx(7.69)
    assert plan.peak_gb(8.36, 80) == pytest.approx(64.65)
    assert plan.peak_gb(0.98, 8) < plan.peak_gb(0.98, 16) < plan.peak_gb(0.98, 24)


def test_peak_grows_with_picture_and_window():
    assert plan.peak_gb(2.07, 24) > plan.peak_gb(1.0, 24)
    assert plan.peak_gb(2.07, 48) > plan.peak_gb(2.07, 24)


def test_largest_window_from_free_memory():
    sizes = [plan.largest_window(free, 1080, 1920, 600) for free in (1, 4, 8, 12, 16, 24, 40, 80)]

    assert sizes == sorted(sizes)
    assert sizes[0] == 0  # nothing fits
    assert sizes[-1] == plan.MAX_WINDOW


def test_largest_window_leaves_the_margin():
    window = plan.largest_window(20.0, 1080, 1920, 600)

    assert window == 53
    assert plan.need_gb(1080, 1920, 600, window) <= 20.0 < plan.need_gb(1080, 1920, 600, window + 1)


def test_a_frame_with_the_whole_model_needs_more_than_a_group():
    assert plan.frame_need_gb(1080, 1920) == pytest.approx(plan.MODEL_GB + 2.8 * plan.MARGIN_SCALE + plan.MARGIN_GB, abs=0.1)
    assert plan.frame_least_gb(1080, 1920) == pytest.approx(plan.frame_need_gb(1080, 1920) - plan.MODEL_GB)
    assert plan.frame_need_gb(1080, 1920) < plan.frame_need_gb(2160, 3840)


def test_a_short_clip_needs_less():
    assert plan.need_gb(1080, 1920, 10, 80) < plan.need_gb(1080, 1920, 600, 80)
