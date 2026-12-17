"""Meaningful exception hierarchy for GERSNIS Tiny Analyst.

All exceptions raised by the library inherit from :class:`GersnisError`, so callers
can catch one base class if they need to.
"""


class GersnisError(Exception):
    """Base class for every error raised by this library."""


class DataLoadError(GersnisError):
    """Base class for file/DataFrame loading problems."""


class FileNotFound(DataLoadError, FileNotFoundError):
    """The requested input file does not exist."""


class EmptyFile(DataLoadError):
    """The input file contains no bytes at all, or no data rows."""


class HeaderOnly(DataLoadError):
    """The input file has a header but no data rows."""


class DuplicateColumns(DataLoadError):
    """The header contains duplicated column names."""


class AllNullColumns(DataLoadError):
    """Every column of the input is entirely empty.

    This is a hard error rather than a warning: a fully empty frame carries no
    information and every downstream recommendation would be meaningless.
    """

    def __init__(self, columns):
        self.columns = list(columns)
        super().__init__(
            "All columns are empty (no usable values): " + ", ".join(self.columns)
        )


class ValidationError(GersnisError):
    """A plan or a step failed validation."""


class ApprovalError(GersnisError):
    """An operation was attempted without explicit approval."""


class PlanError(GersnisError):
    """A plan cannot be applied to the supplied data."""


class ExecutionError(GersnisError):
    """An approved step failed during execution.

    The executor guarantees that the original frame is untouched when this is
    raised; the original exception, if any, is stored in ``original_exception``
    and the responsible step is identified by ``step_index``, ``strategy`` and
    ``column``.
    """

    def __init__(
        self,
        message,
        original_exception=None,
        *,
        step_index: int | None = None,
        strategy: str | None = None,
        column: str | None = None,
    ):
        self.original_exception = original_exception
        self.step_index = step_index
        self.strategy = strategy
        self.column = column
        super().__init__(message)


class NoPlanError(GersnisError):
    """A preview/clean/save operation was requested before a plan existed."""
