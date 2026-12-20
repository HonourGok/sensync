"""sensync: sensor-agnostic synchronization, alignment and label generation."""
from . import align, drivers, readers, sim  # noqa: F401  (import registers drivers/readers/stages)
from . import consensus, detect, export, labels, resample, spatial, track  # noqa: F401  (register stages)
from .align import TimeAlignStage  # noqa: F401
from .manifest import load_manifest  # noqa: F401
from .registry import DRIVERS, READERS, STAGES  # noqa: F401
from .schema import (  # noqa: F401
    Box2DLabels, ClockModel, EventStream, FrameStream, Intrinsics, Pose, Recording, SensorType, Stream,
    StreamBase, TimeModel, TrackStream,
)

