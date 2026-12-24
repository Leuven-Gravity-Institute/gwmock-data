"""Contracts of the arithmetic that places samples in time, checked with Hypothesis.

Each test states one rule that must hold for every input in the range it names, and Hypothesis looks
for an input that breaks it. Where a rule names a position, the test works it out in exact rational
arithmetic from the times themselves, not from the package's own functions. The runs are derandomized: the same code always meets the same inputs, so
a failure is a defect and never chance.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from gwmock_data import MultichannelTimeSeries
from gwmock_data.injection import (
    alignment_tolerance,
    inject,
    is_aligned,
    places_whole_samples,
)
from gwmock_data.multichannel_series import TAPERED_METADATA_KEY
from gwmock_data.resampling import DEFAULT_SINC_TAPS, resample_uniform_sinc
from gwmock_data.sampling_grid import SamplingGrid
from gwmock_data.timeseries import TimeSeries

pytestmark = pytest.mark.unit

contract = settings(max_examples=500, derandomize=True, database=None, deadline=None)
kernel_contract = settings(contract, max_examples=150)
slow_contract = settings(contract, max_examples=60)

#: Largest error of one correctly rounded operation whose result is at most 1.
HALF_ULP_OF_ONE = Fraction(1, 2**53)

#: The documented limits, written out here so that changing one in the package breaks a contract: the
#: fraction of a sample LALSimulation rounds away, and the size from which a number of samples is far.
NO_OP_SHIFT = 1e-4
FAR = 2**61

#: Largest difference, relative to the peak, between two evaluations of the kernel at one position.
KERNEL_ROUNDING = 1e-14

times = st.floats(-4e9, 4e9)
rates = st.floats(1.0, 16384.0)
#: Offsets in samples: below 2**52 a float64 can still hold half a sample.
offsets = st.floats(-(2.0**51), 2.0**51)
tolerances = st.floats(0.0, 1e-2)
fractions = st.floats(0.0, 1.0, exclude_min=True, exclude_max=True)


def _position(epoch: float, rate: float, time: float) -> Fraction:
    """The exact position of a time on a grid, in samples."""
    return (Fraction(time) - Fraction(epoch)) * Fraction(rate)


def _rounding(position: Fraction) -> Fraction:
    """Largest error of a position from one subtraction and one multiplication, each correctly rounded."""
    return abs(position) * Fraction(1, 2**52) + Fraction(1, 2**1000)


def _tolerance(epoch: float, rate: float, time: float) -> Fraction:
    """The documented tolerance: 8 units in the last place of the later time, from 1e-9 to 1e-2 samples."""
    derived = 8 * Fraction(math.ulp(max(abs(epoch), abs(time)))) * Fraction(rate)
    return min(Fraction(1e-2), max(Fraction(1e-9), derived))


def _noise(seed: int, size: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size)


# Splitting a time into a whole sample and a fraction


@contract
@given(epoch=times, rate=rates, time=times)
@example(epoch=1.4e9, rate=4000.0, time=1.4e9 + 1000.0625)
def test_a_position_is_exact_to_its_own_rounding(epoch: float, rate: float, time: float) -> None:
    """The size of the times themselves costs no precision: the difference is taken first."""
    position = _position(epoch, rate, time)

    index = Fraction(float(SamplingGrid(epoch, rate).index_of(time)))

    assert abs(index - position) <= _rounding(position)


@contract
@given(epoch=times, rate=rates, time=times)
@example(epoch=1e-20, rate=1.0, time=0.0)
@example(epoch=1e9, rate=4096.0, time=1e9 + 2.0**-22)
def test_whole_and_fraction_make_up_the_position(epoch: float, rate: float, time: float) -> None:
    """The fraction lies in [0, 1), and with the whole sample gives back the position."""
    position = _position(epoch, rate, time)

    index, fraction = SamplingGrid(epoch, rate).split_index(time)

    assert 0.0 <= fraction < 1.0
    error = abs(int(index) + Fraction(float(fraction)) - position)
    # Only just before sample zero does the fraction need more digits than a float64 has.
    assert error <= _rounding(position) + (HALF_ULP_OF_ONE if -1 < position < 0 else 0)


# Whether a time is on the grid


@contract
@given(epoch=times, rate=rates, index=st.integers(-(2**26), 2**26), ulps=st.integers(-(2**15), 2**15))
def test_a_time_is_on_the_grid_when_within_the_tolerance_of_a_sample(
    epoch: float, rate: float, index: int, ulps: int
) -> None:
    """Both checks of the grid follow the distance of the time to the nearest sample.

    The distance is the same from the other end: the epoch to the grid that starts at the time.
    """
    grid = SamplingGrid(epoch, rate)
    time = float(grid.time_of(index))
    time += ulps * float(np.spacing(time))
    position = _position(epoch, rate, time)
    distance, tolerance = abs(position - round(position)), _tolerance(epoch, rate, time)
    # So close to the tolerance, the rounding of the position decides.
    assume(abs(distance - tolerance) > _rounding(position))

    assert SamplingGrid(time, rate).is_on_lattice(epoch) == (distance < tolerance)
    if distance < tolerance:
        assert grid.is_on_lattice(time)
        assert grid.require_on_lattice(time, name="time") == round(position)
    else:
        assert not grid.is_on_lattice(time)
        with pytest.raises(ValueError, match="must lie on the sampling grid"):
            grid.require_on_lattice(time, name="time")


@contract
@given(epoch=times, rate=rates, index=st.integers(-(2**26), 2**26), ulps=st.integers(-16, 16))
@example(epoch=2.0**30, rate=1.0, index=0, ulps=8)
def test_both_checks_of_the_grid_agree(epoch: float, rate: float, index: int, ulps: int) -> None:
    """One answers and the other raises, by the same rule: also exactly at the tolerance, as in the example."""
    grid = SamplingGrid(epoch, rate)
    time = float(grid.time_of(index))
    time += ulps * float(np.spacing(time))

    if grid.is_on_lattice(time):
        grid.require_on_lattice(time, name="time")
    else:
        with pytest.raises(ValueError, match="must lie on the sampling grid"):
            grid.require_on_lattice(time, name="time")


@contract
@given(epoch=times, rate=rates, time=times)
def test_the_grid_and_the_injection_use_the_documented_tolerance(epoch: float, rate: float, time: float) -> None:
    """The tolerance is written in two modules, and follows the resolution of the times in both."""
    tolerance = _tolerance(epoch, rate, time)

    assert Fraction(SamplingGrid(epoch, rate).lattice_tolerance_samples(time)) == tolerance
    assert Fraction(alignment_tolerance(epoch, rate, gps_times=time)) == tolerance


@contract
@given(epoch=times, rate=rates, length=st.integers(0, 2**26), next_length=st.integers(0, 2**26))
@example(epoch=1999999999.0, rate=16384.0, length=2**26, next_length=2**26)
@example(epoch=1.4e9, rate=8192.0, length=1, next_length=4095)
def test_adjacent_spans_add(epoch: float, rate: float, length: int, next_length: int) -> None:
    """The samples of a span and of the span after it add up to those of the two together."""
    grid = SamplingGrid(epoch, rate)
    middle, end = float(grid.time_of(length)), float(grid.time_of(length + next_length))

    first = grid.require_on_lattice(middle, name="middle")
    second = SamplingGrid(middle, rate).require_on_lattice(end, name="end")

    assert (first, second) == (length, next_length)
    assert first + second == grid.require_on_lattice(end, name="end")


# Whether a series is placed by whole samples


@contract
@given(offset=offsets, tolerance=tolerances)
def test_alignment_is_the_distance_to_a_whole_sample(offset: float, tolerance: float) -> None:
    """An offset is aligned when a whole number lies within the tolerance, on either side of zero."""
    distance = min(Fraction(offset) - math.floor(offset), math.ceil(offset) - Fraction(offset))

    assert is_aligned(offset, tolerance) == (distance <= Fraction(tolerance))


@contract
@given(whole=st.integers(-(2**30), 2**30), fraction=st.floats(-0.02, 0.02), tolerance=tolerances, on_grid=st.booleans())
@example(whole=0, fraction=2e-3, tolerance=1e-2, on_grid=False)
@example(whole=0, fraction=NO_OP_SHIFT, tolerance=0.0, on_grid=False)
@example(whole=0, fraction=-NO_OP_SHIFT, tolerance=0.0, on_grid=False)
@example(whole=0, fraction=2e-3, tolerance=1e-3, on_grid=True)
def test_rounding_moves_a_series_only_as_far_as_allowed(
    whole: int, fraction: float, tolerance: float, on_grid: bool
) -> None:
    """Whole samples are used up to the no-op shift, and beyond it only for a series declared on the grid."""
    offset = whole + fraction
    moved = abs(Fraction(offset) - round(offset))
    small = moved <= Fraction(NO_OP_SHIFT)

    if on_grid and not small and moved > Fraction(tolerance):
        with pytest.raises(ValueError, match="declared on the grid"):
            places_whole_samples(offset, tolerance, on_grid=on_grid)
    else:
        assert places_whole_samples(offset, tolerance, on_grid=on_grid) == (small or on_grid)


# Resampling at a whole sample plus a fraction


@kernel_contract
@given(
    seed=st.integers(0, 2**16),
    shift=st.integers(0, 2**21),
    index=st.integers(DEFAULT_SINC_TAPS, 2 * DEFAULT_SINC_TAPS),
    fraction=fractions,
)
@example(seed=0, shift=2**21, index=DEFAULT_SINC_TAPS, fraction=0.3)
def test_a_fraction_keeps_its_precision_at_any_index(seed: int, shift: int, index: int, fraction: float) -> None:
    """The same samples give the same value wherever in a series they stand."""
    samples = _noise(seed, 3 * DEFAULT_SINC_TAPS)
    late = np.zeros(shift + samples.size)
    late[shift:] = samples

    near = resample_uniform_sinc(samples, np.array([index]), fraction=-fraction)
    far = resample_uniform_sinc(late, np.array([shift + index]), fraction=-fraction)

    np.testing.assert_allclose(far, near, rtol=0.0, atol=KERNEL_ROUNDING)


@kernel_contract
@given(
    seed=st.integers(0, 2**16),
    index=st.integers(-2, 202),
    carried=st.integers(-300, 300),
    parts=st.integers(0, 2**20 - 1),
)
def test_whole_and_fraction_mean_their_sum(seed: int, index: int, carried: int, parts: int) -> None:
    """Whole samples may stand in either number, and one float that holds the sum exactly gives the same."""
    samples = _noise(seed, 200)
    fraction = parts / 2**20

    together = resample_uniform_sinc(samples, np.array([index + fraction]))

    for whole, rest in ((index, fraction), (index - carried, carried + fraction)):
        apart = resample_uniform_sinc(samples, np.array([whole]), fraction=rest)
        np.testing.assert_allclose(apart, together, rtol=0.0, atol=KERNEL_ROUNDING)


@kernel_contract
@given(seed=st.integers(0, 2**16), index=st.integers(1, 199), fraction=st.floats(0.0, 1e-17))
@example(seed=0, index=199, fraction=1e-20)
def test_a_position_a_hair_before_a_sample_has_its_value(seed: int, index: int, fraction: float) -> None:
    """A fraction too small to tell from the sample after it gives that sample, the last one too."""
    samples = _noise(seed, 200)

    value = resample_uniform_sinc(samples, np.array([index]), fraction=-fraction)

    np.testing.assert_allclose(value, samples[index], rtol=0.0, atol=KERNEL_ROUNDING)


@kernel_contract
@given(
    size=st.integers(1, 300),
    index=st.integers(-(2**63), 2**63 - 1) | st.integers(-5, 305),
    fraction=st.floats() | st.floats(-310.0, 310.0),
)
@example(size=5, index=4, fraction=0.0)
@example(size=5, index=2**63 - 1, fraction=2.0**63)
@example(size=5, index=-(2**63), fraction=-(2.0**63))
@example(size=5, index=0, fraction=math.nan)
@example(size=5, index=FAR, fraction=-float(FAR))
@example(size=5, index=FAR + 2, fraction=-float(FAR))
@example(size=5, index=-FAR, fraction=float(FAR))
@example(size=5, index=-FAR - 512, fraction=float(FAR + 512))
def test_only_positions_inside_the_series_have_a_value(size: int, index: int, fraction: float) -> None:
    """From the first sample to the last a series of ones gives one, and anywhere else nothing.

    Two numbers that are far each, and only cancel each other, give nothing either.
    """
    near = math.isfinite(fraction) and max(abs(index), abs(math.floor(fraction))) <= FAR
    inside = near and 0 <= index + Fraction(fraction) <= size - 1

    value = resample_uniform_sinc(np.ones(size), np.array([index]), fraction=fraction)

    np.testing.assert_allclose(value, float(inside), rtol=0.0, atol=KERNEL_ROUNDING)


# Placing a series into another


def _place(target_start: float, start: float, rate: float, data: np.ndarray, *, tapered: bool = False) -> np.ndarray:
    """What injection adds to a silent series of the same length."""
    target = TimeSeries(np.zeros(data.size), t0=target_start, sample_rate=rate)
    return inject(target, TimeSeries(data, t0=start, sample_rate=rate), tapered=tapered).data


def _place_in_channels(
    target_start: float, start: float, rate: float, data: np.ndarray, *, tapered: bool = False
) -> np.ndarray:
    """The same through the multichannel series, which places its chunks with code of its own."""
    target = MultichannelTimeSeries(np.zeros((1, data.size)), target_start, rate)
    chunk = MultichannelTimeSeries(data[np.newaxis].copy(), start, rate)
    chunk.metadata[TAPERED_METADATA_KEY] = tapered
    target.inject(chunk)
    return np.asarray(target[0].data)


placements = pytest.mark.parametrize("place", [_place, _place_in_channels])


@placements
@slow_contract
@given(seed=st.integers(0, 2**16), shift=st.integers(0, 2**14), fraction=st.floats(0.01, 0.99))
@example(seed=0, shift=2**14, fraction=0.3)
def test_injection_is_as_precise_late_in_a_series_as_early(
    place: Callable[..., np.ndarray], seed: int, shift: int, fraction: float
) -> None:
    """The same samples at the same offset add the same values wherever in the series they stand."""
    samples = _noise(seed, 3 * DEFAULT_SINC_TAPS)
    late = np.concatenate([np.zeros(shift), samples])
    inner = slice(DEFAULT_SINC_TAPS, 2 * DEFAULT_SINC_TAPS)

    far = place(0.0, fraction, 1.0, late)[shift:]
    near = place(0.0, fraction, 1.0, samples)

    np.testing.assert_allclose(far[inner], near[inner], rtol=0.0, atol=KERNEL_ROUNDING)


@placements
@slow_contract
@given(
    epoch=st.integers(10**9, 2 * 10**9),
    ulps=st.integers(-(2**14), 2**14),
    rate=st.sampled_from([1024.0, 4000.0, 4096.0, 16384.0]),
    cycles=st.floats(0.0, 0.45),
)
@example(epoch=10**9, ulps=2, rate=4000.0, cycles=0.25)
@example(epoch=10**9, ulps=1000, rate=4096.0, cycles=0.45)
def test_a_series_lands_at_the_time_it_carries(
    place: Callable[..., np.ndarray], epoch: int, ulps: int, rate: float, cycles: float
) -> None:
    """A burst placed off the grid has the values the burst has at the grid's own times."""
    size, centre, width = 1024, 512.0, 40.0
    start = epoch + ulps * float(np.spacing(float(epoch)))
    offset = (start - epoch) * rate

    def burst(position: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * ((position - centre) / width) ** 2) * np.cos(2.0 * np.pi * cycles * (position - centre))

    placed = place(float(epoch), start, rate, burst(np.arange(size)), tapered=True)

    # A smaller offset than the no-op shift is rounded away, which moves the burst by that much.
    rounded = abs(offset - round(offset)) <= NO_OP_SHIFT
    allowed = 1e-9 + (np.pi * NO_OP_SHIFT if rounded else 0.0)
    np.testing.assert_allclose(placed, burst(np.arange(size) - offset), rtol=0.0, atol=allowed)


@slow_contract
@given(seed=st.integers(0, 2**16), offset=st.floats(-300.0, 300.0), epoch=st.sampled_from([0.0, 1.4e9]))
def test_placing_a_placed_series_again_changes_nothing(seed: int, offset: float, epoch: float) -> None:
    """What injection returns is on the target's grid, so placing it once more gives the same samples."""
    empty = TimeSeries(np.zeros(256), t0=epoch, sample_rate=1024.0)
    once = inject(empty, TimeSeries(_noise(seed, 256), t0=epoch + offset / 1024.0, sample_rate=1024.0))

    again = inject(empty, once)

    assert again.t0 == once.t0
    np.testing.assert_array_equal(again.data, once.data)
