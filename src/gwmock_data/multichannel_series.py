"""Time series data for several channels on one grid, and an ordered list of such series."""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Iterable, Iterator
from numbers import Number
from typing import Any, cast, overload

import numpy as np
from astropy.units import Quantity

from gwmock_data.injection import alignment_tolerance, inject, is_aligned, measure_content_before, places_whole_samples
from gwmock_data.resampling import OVERSAMPLING_FACTOR, oversample_fourier, resample_uniform_sinc
from gwmock_data.timeseries import TimeSeries as ChannelSeries
from gwmock_data.timeseries import as_timeseries

logger = logging.getLogger("gwmock_data")

#: Metadata key by which a chunk's producer declares it a whole signal that falls smoothly to zero at both
#: ends, such as a generated compact-binary waveform; its value must be ``True`` itself, so a stray truthy
#: value such as the string ``"false"`` does not count. An off-grid chunk so marked is oversampled exactly
#: before it is resampled, and is placed accurately up to its Nyquist frequency rather than to 0.8 of it.
#: Only the producer can know this: a chunk cut from a longer signal also ends in zeros once it is padded,
#: but rings from its cut ends across its whole length if it is interpolated globally. Cropping that removes
#: samples drops the mark (see :meth:`MultichannelTimeSeries.crop`), and so a returned tail, cropped from its
#: chunk, is unmarked.
TAPERED_METADATA_KEY = "gwmock_data.tapered"

#: Metadata key by which a chunk's producer declares it built on the sample grid of the segments it is
#: injected into, so that any fraction of a sample in its offset is the float64 rounding of its timestamps;
#: its value must be ``True`` itself. Such a chunk is placed by whole samples, and one further off the grid
#: than that rounding allows is refused (``gwmock_data.injection.places_whole_samples``). Any other chunk is
#: placed at the time it carries: by whole samples only within ``NO_OP_SHIFT_SAMPLES`` of the grid, as
#: LALSimulation places an injection, and otherwise resampled. Whole or resampled, a chunk placed in a segment
#: is then on that segment's grid, so the tail it returns is marked, with that grid named by
#: :data:`ON_GRID_EPOCH_METADATA_KEY`.
ON_GRID_METADATA_KEY = "gwmock_data.on_grid"

#: Optional companion of :data:`ON_GRID_METADATA_KEY`: the GPS time, in seconds, of one sample of the grid
#: the chunk was built on. A segment whose own grid is not that one -- after a gap that is not a whole number
#: of samples -- places the chunk at the time it carries, as if it were not marked. Without it, the mark
#: claims the grid of every segment the chunk meets.
ON_GRID_EPOCH_METADATA_KEY = "gwmock_data.on_grid_epoch"


def _in_unit(value: float | Quantity, unit: str) -> float:
    """Return *value* as a float in *unit*; a plain number is taken to be in that unit already."""
    if isinstance(value, Quantity):
        return float(value.to(unit).value)
    if isinstance(value, Number):
        return float(value)
    raise TypeError(f"Expected a number or an astropy Quantity in {unit}; got {type(value).__name__}.")


class MultichannelTimeSeries:
    """Time series data for several channels on one sample grid.

    Each channel is a :class:`gwmock_data.TimeSeries`, the series the gwmock packages share; indexing
    returns one. The channel names used when the data is written (``"H1:STRAIN"`` and the like) are
    kept here, in :attr:`channels`, since the shared series has a name and a unit but no channel.

    Timing is reported as astropy quantities (seconds, hertz), as before.
    """

    __hash__ = cast(Any, None)  # not hashable: equality compares samples, which can change

    def __init__(self, data: np.ndarray, start_time: float | Quantity, sampling_frequency: float | Quantity):
        """Initialize the MultichannelTimeSeries.

        Args:
            data: 2D numpy array of shape (num_of_channels, num_samples) containing the time series data.
            start_time: Start time of the time series in GPS seconds.
            sampling_frequency: Sampling frequency of the time series in Hz.
        """
        expected_ndim = 2
        if data.ndim != expected_ndim:
            raise ValueError("Data must be a 2D numpy array with shape (num_of_channels, num_samples).")

        t0 = _in_unit(start_time, "s")
        sample_rate = _in_unit(sampling_frequency, "Hz")
        self._data: list[ChannelSeries] = [
            ChannelSeries(data[i], t0=t0, sample_rate=sample_rate) for i in range(data.shape[0])
        ]
        #: The channel each row is written as, or ``None``; one entry per channel.
        self.channels: list[str | None] = [None] * data.shape[0]
        self.num_of_channels = data.shape[0]
        self.dtype = data.dtype
        self.metadata: dict[str, Any] = {}

    def __len__(self) -> int:
        """Get the number of channels in the time series.

        Returns:
            Number of channels in the time series.
        """
        return self.num_of_channels

    def __getitem__(self, index: int) -> ChannelSeries:
        """Get one channel.

        Args:
            index: Index of the channel to retrieve.

        Returns:
            The channel's series.
        """
        return self._data[index]

    def __setitem__(self, index: int, value: ChannelSeries) -> None:
        """Replace one channel.

        Args:
            index: Index of the channel to set.
            value: The new series for the channel: a :class:`gwmock_data.TimeSeries`, or a GWpy
                ``TimeSeries``, which is converted. It must have this series' start time, sampling
                frequency and length.
        """
        value = as_timeseries(value)
        if value.t0 != self[index].t0:
            raise ValueError(
                "Start time of the provided series does not match."
                f"The start time of this instance is {self.start_time}, "
                f"while that of the provided series is {value.t0} s."
            )
        if value.sample_rate != self[index].sample_rate:
            logger.warning(
                "Sampling frequency mismatch on channel %d. Difference: %.15e Hz.",
                index,
                value.sample_rate - self[index].sample_rate,
            )
            raise ValueError(
                "Sampling frequency of the provided series does not match."
                f"The sampling frequency of this instance is {self.sampling_frequency}, "
                f"while that of the provided series is {value.sample_rate} Hz."
            )
        if value.n_samples != self[index].n_samples:
            raise ValueError(
                "Duration of the provided series does not match."
                f"The duration of this instance is {self.duration}, "
                f"while that of the provided series is {value.duration} s."
            )
        self._data[index] = value

    def __iter__(self) -> Iterator[ChannelSeries]:
        """Iterate over the channels in the time series.

        Returns:
            Iterator over the channels' series.
        """
        return iter(self._data)

    def __eq__(self, other: object) -> bool:
        """Check equality with another MultichannelTimeSeries object.

        Args:
            other: Another MultichannelTimeSeries object to compare with.

        Returns:
            True if the two MultichannelTimeSeries objects are equal, False otherwise.
        """
        if not isinstance(other, MultichannelTimeSeries):
            return False
        if self.num_of_channels != other.num_of_channels:
            return False
        for mine, theirs in zip(self, other, strict=True):
            if not np.array_equal(mine.data, theirs.data):
                return False
            if mine.t0 != theirs.t0 or mine.sample_rate != theirs.sample_rate:
                return False
        return True

    @property
    def shape(self) -> tuple[int, int]:
        """Get the shape of the time series data.

        Returns:
            Tuple representing the shape of the time series data (num_of_channels, num_samples).
        """
        return (self.num_of_channels, self[0].n_samples)

    @property
    def start_time(self) -> Quantity:
        """Get the start time of the time series.

        Returns:
            Start time of the time series, in seconds.
        """
        return Quantity(self._data[0].t0, unit="s")

    @property
    def duration(self) -> Quantity:
        """Get the duration of the time series.

        Returns:
            Duration of the time series, in seconds: the number of samples times the sample spacing.
        """
        return Quantity(self._data[0].n_samples * (1.0 / self._data[0].sample_rate), unit="s")

    @property
    def end_time(self) -> Quantity:
        """Get the end time of the time series.

        Returns:
            End time of the time series.
        """
        return Quantity(self.start_time + self.duration)

    @property
    def sampling_frequency(self) -> Quantity:
        """Get the sampling frequency of the time series.

        Returns:
            Sampling frequency of the time series, in hertz.
        """
        return Quantity(self._data[0].sample_rate, unit="Hz")

    @property
    def time_array(self) -> Quantity:
        """Get the time array of the time series.

        Returns:
            GPS time of every sample, in seconds.
        """
        return Quantity(self[0].times, unit="s")

    def crop(
        self,
        start_time: Quantity | float | None = None,
        end_time: Quantity | float | None = None,
    ) -> MultichannelTimeSeries:
        """Crop the time series, in place, to the samples at GPS times in ``[start_time, end_time)``.

        A bound that falls on a sample, to within float64 resolution at the GPS epoch, counts as on
        it, so cropping at a sample's own time keeps that sample (see ``gwmock_data.TimeSeries.crop``).

        Args:
            start_time: Start time of the cropped segment in GPS seconds. If None, use the
                original start time.
            end_time: End time of the cropped segment in GPS seconds. If None, use the
                original end time.

        A crop that removes samples leaves a piece cut from the series, so it also removes the
        :data:`TAPERED_METADATA_KEY` mark: the piece no longer falls smoothly to zero at its ends.

        Returns:
            This MultichannelTimeSeries, cropped.
        """
        start = None if start_time is None else _in_unit(start_time, "s")
        end = None if end_time is None else _in_unit(end_time, "s")
        before = [series.n_samples for series in self._data]
        self._data = [series.crop(start, end).copy() for series in self._data]
        if [series.n_samples for series in self._data] != before:
            self.metadata.pop(TAPERED_METADATA_KEY, None)
        return self

    def inject(
        self, other: MultichannelTimeSeries, preceding_gap: tuple[float, float] | None = None
    ) -> MultichannelTimeSeries | None:
        """Inject another MultichannelTimeSeries into the current MultichannelTimeSeries.

        A chunk is added sample for sample when its producer declares it built on this segment's grid
        (:data:`ON_GRID_METADATA_KEY`), or when it starts within LAL's no-op shift of a grid sample
        (``gwmock_data.injection.NO_OP_SHIFT_SAMPLES``). Any other chunk is placed at the time it
        carries, however close to the grid: it is first resampled, as a whole, onto this segment's
        grid -- extended past either end of the segment -- with the band-limited windowed-sinc kernel
        ``gwmock_signal.projection.resampling.resample_uniform_sinc``, and a warning is logged. Only
        grid points within the chunk's own sample span are produced; nothing is extrapolated beyond
        its first or last sample.

        Resampling the whole chunk rather than the part inside this segment is what keeps a signal
        continuous across segment boundaries: the kernel needs about half its taps of context on
        either side, which a per-segment resample would cut at every boundary. It also means the
        returned remainder of an off-grid chunk is the *resampled* series, already on this segment's
        grid and marked so (:data:`ON_GRID_METADATA_KEY`), so a contiguous next segment adds it without
        resampling it a second time.

        This replaces linear interpolation, which at 0.8 x Nyquist was off by ~0.63 of the signal's
        peak; the sinc kernel's error there is ~1e-12. Off-grid injections therefore produce
        different samples from earlier releases, most visibly at high frequency.

        The kernel is :func:`gwmock_data.resampling.resample_uniform_sinc`, the one the gwmock packages share,
        so an off-grid chunk is resampled here exactly as gwmock-signal resamples when it projects. It is
        accurate to 0.8 x Nyquist; a chunk whose metadata marks it tapered (:data:`TAPERED_METADATA_KEY`) is
        first oversampled exactly (:func:`gwmock_data.resampling.oversample_fourier`) and is accurate up to
        its Nyquist frequency.

        Args:
            other: MultichannelTimeSeries instance to inject.
            preceding_gap: ``(gap_start, gap_end)`` of a configured segment gap immediately before
                this segment, when there is one. Injection places by GPS time either way, so this
                changes no samples; it only tells :meth:`_report_content_before_segment` which of
                two very different losses it is looking at. Content dropped inside a configured gap
                is the run doing what it was asked; content dropped before a segment for any other
                reason is a placement failure.

        Returns:
            What this segment could not place, for the next segment. *other* itself, unchanged, if
            it ends before this segment starts or starts after it ends, in which case nothing is
            injected. Otherwise the part of the chunk past this segment's end, if it extends beyond
            it; for an off-grid chunk that is the resampled series, on this segment's grid. Either way
            it carries *other*'s metadata, channel names and units, and is marked on this segment's
            grid (:data:`ON_GRID_METADATA_KEY`, :data:`ON_GRID_EPOCH_METADATA_KEY`). ``None`` if the chunk ends within this
            segment, or if it is an off-grid chunk whose sample span contains no grid point at all
            (a single sample between two grid points), in which case nothing is injected and a
            warning is logged.

        Raises:
            ValueError: If the channel counts or sampling frequencies differ, or the chunk is declared
                on the grid but starts further off it than its timestamps' float64 resolution allows.
        """
        if len(other) != len(self):
            raise ValueError(
                f"Number of channels of other ({other.num_of_channels}) must "
                f"match number of channels of self ({self.num_of_channels})."
            )

        # Enforce that other has the same sampling frequency as self
        if not other.sampling_frequency == self.sampling_frequency:
            raise ValueError(
                f"Sampling frequency of chunk ({other.sampling_frequency}) must match "
                f"sampling frequency of segment ({self.sampling_frequency}). "
                "This ensures time grid alignment and avoids rounding errors."
            )

        # Before the early returns below, not after. A chunk lying entirely before this segment is
        # handed back as a remainder and then dropped by the caller (gwmock's segment loop), so it is
        # discarded just as surely as a partially-early one -- and reporting only the overlapping
        # case would leave the larger loss the quieter of the two.
        self._report_content_before_segment(other, preceding_gap)

        if other.end_time < self.start_time:
            logger.warning(
                "The time series to inject ends before the current time series starts. No injection performed."
                "The start time of this segment is %s, while the end time of the other segment is %s",
                self.start_time,
                other.end_time,
            )
            return other

        if other.start_time > self.end_time:
            logger.warning(
                "The time series to inject starts after the current time series ends. No injection performed."
                "The end time of this segment is %s, while the start time of the other segment is %s",
                self.end_time,
                other.start_time,
            )
            return other

        # Kept for the metadata and channel identity the tail carries forward: the interpolation below
        # rebinds `other` to a new series on this segment's lattice, which has neither.
        supplied = other

        idx, aligned, first, last = self._grid_span(other)
        if not aligned:
            logger.warning("Chunk time grid does not align with segment time grid.")
            logger.warning("The chunk will be resampled onto the segment grid with the windowed-sinc kernel.")

            # The whole chunk is resampled once onto this segment's lattice -- extended past either
            # end -- rather than only the part inside the segment. The windowed-sinc kernel needs
            # ~half its taps of context on each side, so resampling segment by segment would cut
            # that context at every boundary: measured errors there reached the signal's own peak,
            # where resampling the whole chunk leaves none. The tail returned below is then already
            # on the lattice, so a contiguous next segment places it without resampling it again.
            #
            # Same kernel, and the same integer-index-minus-one-offset positions, as `inject`: the indices
            # and the offset's fraction passed apart, so the fraction keeps its precision at any index.
            if first > last:
                logger.warning("Chunk spans no sample of the segment grid. No injection performed.")
                return None
            whole = math.floor(idx)
            positions, fraction = np.arange(first, last + 1) - whole, whole - idx
            if supplied.metadata.get(TAPERED_METADATA_KEY) is True:
                # Oversampled exactly first; the positions and the fraction both scale by the factor, exactly.
                channels = [
                    resample_uniform_sinc(
                        oversample_fourier(other[i].value),
                        OVERSAMPLING_FACTOR * positions,
                        fraction=OVERSAMPLING_FACTOR * fraction,
                    )
                    for i in range(len(other))
                ]
            else:
                channels = [
                    resample_uniform_sinc(other[i].value, positions, fraction=fraction) for i in range(len(other))
                ]
            other = MultichannelTimeSeries(
                data=np.array(channels),
                start_time=Quantity(
                    self.start_time.value + first / self.sampling_frequency.value, unit=self.start_time.unit
                ),
                sampling_frequency=self.sampling_frequency,
            )

        # A chunk resampled above is on this grid by construction, so it is placed by whole samples however
        # its start time rounds, as a declared one is; any other aligned chunk is within LAL's no-op shift.
        on_grid = other is not supplied or self._declared_on_grid(supplied)
        for i in range(self.num_of_channels):
            self[i] = inject(self[i], other[i], on_grid=on_grid)
        # Its samples now hold more than the producer's whole signal, so it is no longer one.
        self.metadata.pop(TAPERED_METADATA_KEY, None)

        # The tail is the resampled chunk when interpolation was needed, so it is already on this
        # segment's lattice and the next segment -- which continues that lattice -- places it as is.
        #
        # Cropped from a copy: `crop` rewrites `_data` in place and returns `self`, so cropping the
        # supplied chunk directly would truncate the caller's own object and hand it back as the
        # remainder. `inject_from_list` walks a caller-provided list, so that mutates its elements.
        if other.end_time > self.end_time:
            tail = MultichannelTimeSeries(
                data=np.array([np.asarray(series.data) for series in other]),
                start_time=other.start_time,
                sampling_frequency=other.sampling_frequency,
            )
            # Carry the wrapper metadata and each channel's identity across. A tail is the same
            # signal continuing into the next segment, so dropping these would strip
            # `injection_parameters` -- and the channel name and unit -- from any injection long
            # enough to cross a boundary, which is precisely the long-inspiral case.
            tail.metadata.update(dict(supplied.metadata))
            # Placed on this segment's grid, whole or resampled, so the next segment continuing that grid
            # places the rest the same way however the tail's start rounds.
            tail.metadata[ON_GRID_METADATA_KEY] = True
            tail.metadata[ON_GRID_EPOCH_METADATA_KEY] = float(self.start_time.to("s").value)
            for index in range(min(tail.num_of_channels, supplied.num_of_channels)):
                source = supplied[index]
                tail._data[index] = dataclasses.replace(tail[index], name=source.name, unit=source.unit)
                tail.channels[index] = supplied.channels[index]
            return tail.crop(start_time=self.end_time)
        return None

    def _report_content_before_segment(
        self, chunk: MultichannelTimeSeries, preceding_gap: tuple[float, float] | None = None
    ) -> None:
        """Warn that content starting before this segment is about to be dropped.

        Reaching this is now the exception rather than the rule. Segments claim an event by where its
        waveform *starts*, so an ordinary compact binary is generated early enough for the whole
        buffer to be placed. What still arrives here is the cases that rule cannot cover:

        - a waveform beginning before the run's own start, which has no segment to go in;
        - a backend that cannot say how long before coalescence its buffer starts, or an odd
          catalogue the query cannot be answered for -- both fall back to claiming by ``coa_time``,
          which is the behaviour that crops.

        Still reported rather than fixed, for the same reason as before: placing it would mean
        writing into segments already on disk. The loss is real either way, and a truncated inspiral
        looks like a perfectly ordinary signal, so saying how much went -- per signal -- is what lets
        a run be judged.
        """
        samples, seconds, energy_fraction = measure_content_before(
            float(self.start_time.to(chunk.start_time.unit).value),
            float(self.sampling_frequency.value),
            chunk,
        )
        if samples <= 0:
            return

        # A configured gap is not a placement failure, and the message below would report it as
        # one -- telling a reader to look for a warning about an unavailable pre-coalescence
        # duration that will never appear, for a run behaving exactly as configured. The caller
        # records the loss with the gap it fell into; this only has to stop mislabelling it.
        if preceding_gap is not None and float(chunk.start_time.to(self.start_time.unit).value) >= preceding_gap[0]:
            logger.debug(
                "Dropping %.3f s (%d samples) of a chunk into the configured gap [%s, %s) before this segment.",
                seconds,
                samples,
                preceding_gap[0],
                preceding_gap[1],
            )
            return

        parameters: dict[str, Any] = chunk.metadata.get("injection_parameters") or {}
        coa_time = parameters.get("coa_time")
        logger.warning(
            "Discarding %.3f s (%d samples, %.2f%% of its unweighted strain-squared energy) of the "
            "signal with coa_time %s: it "
            "starts at %s, before this segment begins at %s. The earlier segments it belongs to are "
            "already written, so this content cannot be placed. Segments normally claim an event by "
            "where its waveform starts, which avoids this; reaching it means either the waveform "
            "begins before the run itself, or the pre-coalescence duration could not be established "
            "and placement fell back to coa_time -- look for a warning saying so.",
            seconds,
            samples,
            100.0 * energy_fraction,
            "unknown" if coa_time is None else coa_time,
            chunk.start_time,
            self.start_time,
        )

    def _grid_span(self, other: MultichannelTimeSeries) -> tuple[float, bool, int, int]:
        """Locate *other* on this segment's sample grid.

        Shared by :meth:`inject` and :meth:`contributes_samples`, so that what a segment claims to
        receive and what it actually places are the same computation.

        Args:
            other: The chunk to locate.

        Returns:
            ``(offset, aligned, first, last)``: the chunk's first sample as a fractional index on
            this grid (rounded to a whole index when aligned), whether it is placed by whole samples
            (``places_whole_samples``, declared by :data:`ON_GRID_METADATA_KEY`), and the first and
            last grid indices lying within the chunk's sample span -- not clipped to this segment, and
            ``first > last`` when the span holds no grid point.

        Raises:
            ValueError: If the chunk is declared on the grid but starts further off it than its
                timestamps' float64 resolution allows.
        """
        unit = self.start_time.unit
        other_start_time = other.start_time.to(unit)
        offset = Quantity((other_start_time - self.start_time) * self.sampling_frequency).value
        tolerance = alignment_tolerance(
            self.start_time.value,
            self.sampling_frequency.value,
            gps_times=(other_start_time.value, other.end_time.to(unit).value),
        )
        aligned = places_whole_samples(offset, tolerance, on_grid=self._declared_on_grid(other))
        if aligned:
            offset = float(round(offset))
        return offset, aligned, math.ceil(offset), math.floor(offset + len(other.time_array) - 1)

    def _declared_on_grid(self, other: MultichannelTimeSeries) -> bool:
        """Whether *other* is declared on this segment's grid (:data:`ON_GRID_METADATA_KEY`).

        A mark naming its grid (:data:`ON_GRID_EPOCH_METADATA_KEY`) declares only that grid: on a segment
        whose start is not a whole number of that grid's samples from the named epoch, it does not apply.
        """
        if other.metadata.get(ON_GRID_METADATA_KEY) is not True:
            return False
        epoch = other.metadata.get(ON_GRID_EPOCH_METADATA_KEY)
        if epoch is None:
            return True
        start = float(self.start_time.to("s").value)
        rate = float(self.sampling_frequency.to("Hz").value)
        return is_aligned((start - float(epoch)) * rate, alignment_tolerance(float(epoch), rate, gps_times=(start,)))

    def contributes_samples(self, other: MultichannelTimeSeries) -> bool:
        """Whether injecting *other* into this segment would place at least one sample.

        Provenance needs this, and it cannot be recovered after the fact: injection sums chunks into
        shared channels, so once a segment is built there is no way to ask which signal put samples
        where. It has to be asked before.

        Deliberately a *time* predicate rather than a look at the data. A chunk of genuine zeros --
        a signal whose amplitude is below the sample quantum, or a segment covering only its tapered
        edge -- still means the signal is present in that frame, which is what a provenance record
        is claiming. Reading the samples would call that absent.

        Answered on the sample grid, with the same computation :meth:`inject` places by: a chunk
        contributes when some grid point of this segment lies within its sample span. A chunk ending
        exactly at ``self.start_time`` therefore does not -- its last sample is one interval before
        the segment's first -- and neither does an off-grid chunk overlapping an edge by less than
        a sample, which places nothing here because no grid point of this segment falls inside it.
        This is tested across the boundary rather than argued, in
        ``test_provenance_across_segments.py``, because an off-by-one here silently over- or
        under-reports one frame per signal.

        Args:
            other: The chunk that would be injected.

        Returns:
            ``True`` if injecting the chunk would place at least one sample in this segment.

        Raises:
            ValueError: As :meth:`inject`, if an overlapping chunk is declared on this grid but starts
                further off it than its timestamps' float64 resolution allows.
        """
        # The checks :meth:`inject` makes before it locates a chunk, in the same order, so a chunk it would
        # pass on untouched is answered here without being located either.
        if other.end_time < self.start_time or other.start_time > self.end_time:
            return False
        _, _, first, last = self._grid_span(other)
        return max(first, 0) <= min(last, len(self.time_array) - 1)

    def inject_from_list(
        self, ts_iterable: Iterable[MultichannelTimeSeries], preceding_gap: tuple[float, float] | None = None
    ) -> MultichannelTimeSeriesList:
        """Inject multiple MultichannelTimeSeries from an iterable into the current MultichannelTimeSeries.

        Args:
            ts_iterable: Iterable of MultichannelTimeSeries instances to inject.
            preceding_gap: A configured segment gap immediately before this segment; see
                :meth:`inject`.

        Returns:
            MultichannelTimeSeriesList of remaining MultichannelTimeSeries instances that extend beyond the current MultichannelTimeSeries end time.
        """
        remaining_ts: list[MultichannelTimeSeries] = []
        for ts in ts_iterable:
            remaining_chunk = self.inject(ts, preceding_gap=preceding_gap)
            if remaining_chunk is not None:
                remaining_ts.append(remaining_chunk)
        return MultichannelTimeSeriesList(remaining_ts)

    def to_json_dict(self) -> dict[str, Any]:
        """Convert the MultichannelTimeSeries to a JSON-serializable dictionary.

        Assume the unit

        Returns:
            JSON-serializable dictionary representation of the MultichannelTimeSeries.
        """
        return {
            # The tag gwmock checkpoints carry: kept so records written before the move decode the same way.
            "__type__": "TimeSeries",
            # The raw array, not `tolist()`. The encoder base64s an ndarray and writes JSON text
            # numbers for a list, and that is not cosmetic once spillover chunks go into a
            # checkpoint written after every batch. Measured at 100 s x 3 detectors, 4096 Hz:
            # 44.1 MB and 9.02 s as lists (35.9 bytes/sample) against 13.1 MB and 0.43 s as base64
            # (10.7 bytes/sample). At a realistic 1000 s binary-neutron-star tail, measured rather
            # than extrapolated: 131 MB and 1.1 s, which is 1.33x the raw float64 bytes.
            #
            # It also fixes a loss the list form had: `tolist()` went through Python floats and
            # widened float32 to float64 on the way back. Base64 carries the dtype, so a float32
            # chunk returns float32 -- checked for both widths rather than assumed, because the
            # comment here previously claimed the opposite and was wrong.
            "data": np.asarray([np.asarray(self[i].data) for i in range(self.num_of_channels)]),
            # Carried because a serialized chunk is a *spillover tail* waiting in a checkpoint, and
            # the next segment reads exactly these on restore. Omitting them restores the samples
            # while silently dropping `injection_parameters` and `event_id` -- so the run continues
            # with data that no longer says which signal it is -- and drops the channel identity
            # that `inject` copies onto a tail for the same reason.
            "metadata": dict(self.metadata),
            "channels": [
                {
                    "name": self[i].name,
                    "channel": self.channels[i],
                    # An empty string for no unit, as GWpy wrote a dimensionless unit, so records
                    # written before and after read back alike.
                    "unit": "" if self[i].unit is None else str(self[i].unit),
                }
                for i in range(self.num_of_channels)
            ],
            "start_time": self.start_time.value,
            "start_time_unit": str(self.start_time.unit),
            "sampling_frequency": self.sampling_frequency.value,
            "sampling_frequency_unit": str(self.sampling_frequency.unit),
        }

    @classmethod
    def from_json_dict(cls, json_dict: dict[str, Any]) -> MultichannelTimeSeries:
        """Create a MultichannelTimeSeries object from a JSON-serializable dictionary.

        Args:
            json_dict: JSON-serializable dictionary representation of the MultichannelTimeSeries.

        Returns:
            MultichannelTimeSeries: An instance of the MultichannelTimeSeries class created from the dictionary.
        """
        data = np.array(json_dict["data"])
        start_time = Quantity(json_dict["start_time"], unit=json_dict["start_time_unit"])
        sampling_frequency = Quantity(json_dict["sampling_frequency"], unit=json_dict["sampling_frequency_unit"])
        series = cls(data=data, start_time=start_time, sampling_frequency=sampling_frequency)

        # Both keys are absent from records written before this was carried, so both default rather
        # than raise: a checkpoint is read by whatever version happens to resume the run, and
        # refusing an older one would turn an upgrade mid-run into a lost run.
        series.metadata.update(json_dict.get("metadata") or {})
        for index, channel in enumerate(json_dict.get("channels") or []):
            if index >= series.num_of_channels:
                break
            unit = channel.get("unit") or None
            series._data[index] = dataclasses.replace(series[index], name=channel.get("name"), unit=unit)
            series.channels[index] = channel.get("channel")
        return series


class MultichannelTimeSeriesList(Iterable[MultichannelTimeSeries]):
    """List of MultichannelTimeSeries objects with validation."""

    def __init__(self, iterable: list[MultichannelTimeSeries] | None = None):
        """List of MultichannelTimeSeries objects with validation.

        Args:
            iterable: Optional list of MultichannelTimeSeries objects to initialize the list.
        """
        self._data: list[MultichannelTimeSeries] = []

        if iterable is not None:
            self._validate_items(iterable)
            self._data.extend(iterable)

    def _validate_items(self, items: Iterable[Any]) -> None:
        """Validate that all items are MultichannelTimeSeries instances.

        Args:
            items: Iterable of items to validate.

        Raises:
            TypeError: If any item is not a MultichannelTimeSeries instance.
        """
        for item in items:
            if not isinstance(item, MultichannelTimeSeries):
                raise TypeError(f"All items must be MultichannelTimeSeries instances, got {type(item)}")

    # The overloads' bodies are ``pass`` rather than an ellipsis, which static analysis reports as an
    # expression statement with no effect.
    @overload
    def __setitem__(self, index: int, value: MultichannelTimeSeries) -> None:
        pass

    @overload
    def __setitem__(self, index: slice, value: Iterable[MultichannelTimeSeries]) -> None:
        pass

    def __setitem__(self, index: int | slice, value: MultichannelTimeSeries | Iterable[MultichannelTimeSeries]) -> None:
        """Set item with validation.

        Args:
            index: Index or slice to set.
            value: MultichannelTimeSeries object or list of MultichannelTimeSeries objects to set.
        """
        if isinstance(index, slice):
            items = list(value) if not isinstance(value, list) else value
            self._validate_items(items)
            self._data[index] = cast(list[MultichannelTimeSeries], items)
        elif isinstance(index, int):
            if not isinstance(value, MultichannelTimeSeries):
                raise TypeError(f"Value must be a MultichannelTimeSeries instance, got {type(value)}")
            self._data[index] = value
        else:
            raise TypeError("Index must be an int or slice.")

    @overload
    def __getitem__(self, index: int) -> MultichannelTimeSeries:
        pass

    @overload
    def __getitem__(self, index: slice) -> list[MultichannelTimeSeries]:
        pass

    def __getitem__(self, index: int | slice) -> MultichannelTimeSeries | list[MultichannelTimeSeries]:
        """Get item.

        Args:
            index: Index or slice to get.

        Returns:
            MultichannelTimeSeries object or list of MultichannelTimeSeries objects.
        """
        return self._data[index]

    def __len__(self) -> int:
        """Get the number of MultichannelTimeSeries objects in the list.

        Returns:
            Number of MultichannelTimeSeries objects in the list.
        """
        return len(self._data)

    def __iter__(self) -> Iterator[MultichannelTimeSeries]:
        """Iterate over the MultichannelTimeSeries objects in the list.

        Returns:
            Iterator over the MultichannelTimeSeries objects in the list.
        """
        return iter(self._data)

    def append(self, value: MultichannelTimeSeries) -> None:
        """Append a MultichannelTimeSeries object to the list.

        Args:
            value: MultichannelTimeSeries object to append.
        """
        if not isinstance(value, MultichannelTimeSeries):
            raise TypeError(f"Value must be a MultichannelTimeSeries instance, got {type(value)}")
        self._data.append(value)

    def extend(self, iterable: Iterable[MultichannelTimeSeries]) -> None:
        """Extend the list with MultichannelTimeSeries objects from an iterable.

        Args:
            iterable: Iterable of MultichannelTimeSeries objects to extend the list.
        """
        items = list(iterable)
        self._validate_items(items)
        self._data.extend(items)

    def insert(self, index: int, value: MultichannelTimeSeries) -> None:
        """Insert a MultichannelTimeSeries object at a specific index.

        Args:
            index: Index to insert at.
            value: MultichannelTimeSeries object to insert.
        """
        if not isinstance(value, MultichannelTimeSeries):
            raise TypeError(f"Value must be a MultichannelTimeSeries instance, got {type(value)}")
        self._data.insert(index, value)

    def pop(self, index: int = -1) -> MultichannelTimeSeries:
        """Pop item at index.

        Args:
            index: Index to pop. Defaults to -1 (last item).

        Returns:
            MultichannelTimeSeries object that was popped.
        """
        return self._data.pop(index)

    def to_json_dict(self) -> dict[str, Any]:
        """Convert the MultichannelTimeSeriesList to a JSON-serializable dictionary.

        Returns:
            JSON-serializable dictionary representation of the MultichannelTimeSeriesList.
        """
        return {
            # The tag gwmock checkpoints carry: kept so records written before the move decode the same way.
            "__type__": "TimeSeriesList",
            "data": self._data,
        }

    @classmethod
    def from_json_dict(cls, data: dict[str, Any]) -> MultichannelTimeSeriesList:
        """Reconstruct a MultichannelTimeSeriesList instance from a JSON dictionary.

        Args:
            data: Dictionary with keys: 'data' containing list of MultichannelTimeSeries dicts.

        Returns:
            Reconstructed MultichannelTimeSeriesList instance.

        Raises:
            ValueError: If required keys are missing or data format is invalid.
        """
        try:
            items = data["data"]
        except KeyError as e:
            raise ValueError(f"Missing required key in JSON dict: {e}") from e

        ts_list: list[MultichannelTimeSeries] = []
        for item in items:
            if isinstance(item, MultichannelTimeSeries):
                ts_list.append(item)
            else:
                raise TypeError(f"Invalid item in MultichannelTimeSeriesList JSON data: {type(item)}")

        return cls(ts_list)

    def __repr__(self) -> str:
        """Get the string representation of the MultichannelTimeSeriesList.

        Returns:
            String representation of the MultichannelTimeSeriesList.
        """
        return f"MultichannelTimeSeriesList({self._data!r})"
