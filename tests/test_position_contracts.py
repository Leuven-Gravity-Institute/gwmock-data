"""Contracts of the arithmetic that places samples in time, checked with Hypothesis.

Each test states one rule that must hold for every input in the range it names, and Hypothesis looks
for an input that breaks it. The runs are derandomized: the same code always meets the same inputs, so
a failure is a defect and never chance.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from gwmock_data.injection import (
    NO_OP_SHIFT_SAMPLES,
    alignment_tolerance,
    inject,
    is_aligned,
    places_whole_samples,
)
from gwmock_data.resampling import DEFAULT_SINC_TAPS, resample_uniform_sinc
from gwmock_data.sampling_grid import SamplingGrid
from gwmock_data.timeseries import TimeSeries

pytestmark = pytest.mark.unit

contract = settings(max_examples=500, derandomize=True, database=None, deadline=None)
kernel_contract = settings(contract, max_examples=150)
slow_contract = settings(contract, max_examples=60)

#: Largest error of one correctly rounded operation whose result is at most 1.
HALF_ULP_OF_ONE = Fraction(1, 2**53)

#: Largest difference, relative to the peak, between two evaluations of the kernel at one position.
KERNEL_ROUNDING = 1e-14

times = st.floats(-4e9, 4e9)
rates = st.floats(1.0, 16384.0)
#: Offsets in samples: below 2**52 a float64 can still hold half a sample.
offsets = st.floats(-(2.0**51), 2.0**51)
tolerances = st.floats(0.0, 1e-2)
fractions = st.floats(0.0, 1.0, exclude_min=True, exclude_max=True)


def _noise(seed: int, size: int) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1.0, 1.0, size)


# Splitting a time into a whole sample and a fraction


@contract
@given(epoch=times, rate=rates, time=times)
@example(epoch=1e-20, rate=1.0, time=0.0)
@example(epoch=1e9, rate=4096.0, time=1e9 + 2.0**-22)
def test_whole_and_fraction_make_up_the_position(epoch: float, rate: float, time: float) -> None:
    """The fraction lies in [0, 1), and with the whole sample gives back the position."""
    grid = SamplingGrid(epoch, rate)
    position = Fraction(float(grid.index_of(time)))

    index, fraction = grid.split_index(time)

    assert 0.0 <= fraction < 1.0
    error = abs(int(index) + Fraction(float(fraction)) - position)
    # Only just before sample zero does the fraction need more digits than a float64 has.
    assert error <= (HALF_ULP_OF_ONE if -1 < position < 0 else 0)


# Whether a time is on the grid


@contract
@given(first=times, second=times, rate=rates)
def test_being_on_the_grid_is_symmetric(first: float, second: float, rate: float) -> None:
    """If one time is on the grid that starts at the other, the other is on the grid that starts at it."""
    assert SamplingGrid(first, rate).is_on_lattice(second) == SamplingGrid(second, rate).is_on_lattice(first)


@contract
@given(epoch=times, rate=rates, index=st.integers(-(2**26), 2**26), ulps=st.integers(-(2**15), 2**15))
def test_a_time_is_on_the_grid_when_within_the_tolerance_of_a_sample(
    epoch: float, rate: float, index: int, ulps: int
) -> None:
    """The two checks of the grid agree with each other and with the distance to the nearest sample."""
    grid = SamplingGrid(epoch, rate)
    time = float(grid.time_of(index))
    time += ulps * float(np.spacing(time))
    position = Fraction(float(grid.index_of(time)))
    distance = abs(position - round(position))

    on_grid = bool(grid.is_on_lattice(time))

    assert on_grid == (distance <= Fraction(grid.lattice_tolerance_samples(time)))
    if on_grid:
        assert grid.require_on_lattice(time, name="time") == round(position)
    else:
        with pytest.raises(ValueError, match="must lie on the sampling grid"):
            grid.require_on_lattice(time, name="time")


@contract
@given(epoch=times, rate=rates, time=times)
def test_the_grid_and_the_injection_use_one_tolerance(epoch: float, rate: float, time: float) -> None:
    """The tolerance is written in two modules and must be the same number in both."""
    tolerance = SamplingGrid(epoch, rate).lattice_tolerance_samples(time)

    assert tolerance == alignment_tolerance(epoch, rate, gps_times=time)
    assert 0.0 < tolerance < 0.5


@contract
@given(epoch=times, rate=rates, length=st.integers(0, 2**26), next_length=st.integers(0, 2**26))
def test_adjacent_spans_add(epoch: float, rate: float, length: int, next_length: int) -> None:
    """The samples of a span and of the span after it add up to those of the two together."""
    grid = SamplingGrid(epoch, rate)
    middle, end = float(grid.time_of(length)), float(grid.time_of(length + next_length))
    # Beyond this the times cannot tell the samples apart well enough, and the tolerance is capped.
    assume(8.0 * np.spacing(max(abs(epoch), abs(middle), abs(end))) * rate <= 1e-2)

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
    assert is_aligned(-offset, tolerance) == is_aligned(offset, tolerance)


@contract
@given(whole=st.integers(-(2**30), 2**30), fraction=st.floats(-0.02, 0.02), tolerance=tolerances, on_grid=st.booleans())
@example(whole=0, fraction=2e-3, tolerance=1e-2, on_grid=False)
@example(whole=0, fraction=2e-3, tolerance=1e-3, on_grid=True)
def test_rounding_moves_a_series_only_as_far_as_allowed(
    whole: int, fraction: float, tolerance: float, on_grid: bool
) -> None:
    """Whole samples are used up to the no-op shift, and beyond it only for a series declared on the grid."""
    offset = whole + fraction
    moved = abs(Fraction(offset) - round(offset))
    small = moved <= Fraction(NO_OP_SHIFT_SAMPLES)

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


# Placing a series into another


@slow_contract
@given(seed=st.integers(0, 2**16), shift=st.integers(0, 2**14), fraction=st.floats(0.01, 0.99))
@example(seed=0, shift=2**14, fraction=0.3)
def test_injection_is_as_precise_late_in_a_series_as_early(seed: int, shift: int, fraction: float) -> None:
    """The same samples at the same offset add the same values wherever in the series they stand."""
    samples = _noise(seed, 3 * DEFAULT_SINC_TAPS)
    late = np.concatenate([np.zeros(shift), samples])
    inner = slice(DEFAULT_SINC_TAPS, 2 * DEFAULT_SINC_TAPS)

    def placed(data: np.ndarray) -> np.ndarray:
        target = TimeSeries(np.zeros(data.size), t0=0.0, sample_rate=1.0)
        return inject(target, TimeSeries(data, t0=fraction, sample_rate=1.0)).data

    np.testing.assert_allclose(placed(late)[shift:][inner], placed(samples)[inner], rtol=0.0, atol=KERNEL_ROUNDING)


@slow_contract
@given(
    epoch=st.integers(10**9, 2 * 10**9),
    ulps=st.integers(-(2**14), 2**14),
    rate=st.sampled_from([1024.0, 4000.0, 4096.0, 16384.0]),
    cycles=st.floats(0.0, 0.45),
)
@example(epoch=10**9, ulps=2, rate=4000.0, cycles=0.25)
@example(epoch=10**9, ulps=1000, rate=4096.0, cycles=0.45)
def test_a_series_lands_at_the_time_it_carries(epoch: int, ulps: int, rate: float, cycles: float) -> None:
    """A burst placed off the grid has the values the burst has at the grid's own times."""
    size, centre, width = 1024, 512.0, 40.0
    start = epoch + ulps * float(np.spacing(float(epoch)))
    offset = (start - epoch) * rate

    def burst(position: np.ndarray) -> np.ndarray:
        return np.exp(-0.5 * ((position - centre) / width) ** 2) * np.cos(2.0 * np.pi * cycles * (position - centre))

    target = TimeSeries(np.zeros(size), t0=float(epoch), sample_rate=rate)
    placed = inject(target, TimeSeries(burst(np.arange(size)), t0=start, sample_rate=rate), tapered=True).data

    # A smaller offset than the no-op shift is rounded away, which moves the burst by that much.
    rounded = abs(offset - round(offset)) <= NO_OP_SHIFT_SAMPLES
    allowed = 1e-9 + (np.pi * NO_OP_SHIFT_SAMPLES if rounded else 0.0)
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
