from enum import Enum, IntEnum


class RunMode(IntEnum):
    FORCE_LIVE = 0
    DYNAMIC_LIVE = 1
    EXTRACTED_STREAM = 2
    EXTRACTED_ONLY = 3

    DEFAULT = DYNAMIC_LIVE

    def __str__(self) -> str:
        return self.name.lower()

    @classmethod
    def from_name(cls, name: str):
        try:
            return cls[name.upper()]
        except KeyError:
            raise ValueError(f"Invalid RunMode name: {name!r}")

    @property
    def is_live(self):
        return self == RunMode.FORCE_LIVE or self == RunMode.DYNAMIC_LIVE

    @property
    def is_streamed(self):
        """Return True if this is a streamed run (ffmpeg), False otherwise."""
        return self != RunMode.EXTRACTED_ONLY

    @classmethod
    def from_any(cls, value):
        """Create RunMode from int, name, or str (case-insensitive)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, int):
            return cls(value)
        if isinstance(value, str):
            value = value.strip()
            if value.isdigit():
                return cls(int(value))
            try:
                return cls[value.upper()]
            except KeyError:
                raise ValueError(f"Invalid RunMode name: {value!r}")
        raise TypeError(f"Unsupported type for RunMode: {type(value).__name__}")


class TriggerMode(Enum):
    LOW = 1  # Strict thresholds, fewer detections
    NORMAL = 2  # Balanced
    HIGH = 3  # Aggressive, early triggers
    EXTREME = 4  # Bad Weather, etc


class Flag(str, Enum):
    """Enum for Soft Flag states"""

    NOT = "NOT"
    ENT = "ENT"
    TRG = "TRG"
    CANCEL = "CANCEL"

    def __str__(self):
        return str(self.value)

    def is_active(self) -> bool:
        """Checks if the SoftFlag is in an active state.

        Returns:
            bool: True if the SoftFlag is not 'NOT' or 'CANCEL', False otherwise.
        """
        return self not in {Flag.NOT, Flag.CANCEL}
