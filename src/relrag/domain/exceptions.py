"""Domain exceptions."""


class RelRAGError(Exception):
    """Base exception for RelRAG."""

    pass


class EmbeddingsUnavailable(RuntimeError):
    """Temporary provider failure, distinct from a successful empty search."""


class VisionUnavailable(RelRAGError):
    """Sanitized gateway failure that must not lead to a partial index."""


class PermissionDenied(RelRAGError):
    """User does not have permission for the requested action."""

    pass


class NotFound(RelRAGError):
    """Requested resource was not found."""

    pass


class EmbeddingSpaceMismatch(RelRAGError):
    """Existing vectors are incompatible with the active document embedding profile."""


class DuplicateDocument(RelRAGError):
    """Document with same source hash already exists."""

    pass


class ValidationError(RelRAGError):
    """Validation failed for input data."""

    pass
