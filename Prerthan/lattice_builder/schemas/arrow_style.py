from __future__ import annotations

from pydantic import BaseModel, Field

# noqa: D401


class ArrowStyle(BaseModel):
    """Arrow style container equivalent to old dataclass.

    The field names were renamed during the refactor from
    ``right_arrow``/``left_arrow``/``double_arrow`` to the
    shorter ``right``/``left``/``double``.  To stay backward
    compatible with existing code until the final clean-up
    we therefore accept both variants via field aliases.
    """

    right: tuple[str, str | int] = Field(("-|>", "black"), alias="right_arrow", validation_alias="right_arrow")
    left: tuple[str, str | int] = Field(("<|-", "black"), alias="left_arrow", validation_alias="left_arrow")
    double: tuple[str, str | int] = Field(("<|-|>", "black"), alias="double_arrow", validation_alias="double_arrow")

    model_config = {
        "populate_by_name": True,
        "validate_assignment": True,
        "extra": "ignore",  # ignore unknown for forward compat during transition
    }

    # ------------------------------------------------------------------
    # Backward-compatibility attribute access
    # ------------------------------------------------------------------

    @property
    def right_arrow(self):  # noqa: D401
        """Alias for :pyattr:`right`."""
        return self.right

    @property
    def left_arrow(self):  # noqa: D401
        """Alias for :pyattr:`left`."""
        return self.left

    @property
    def double_arrow(self):  # noqa: D401
        """Alias for :pyattr:`double`."""
        return self.double
