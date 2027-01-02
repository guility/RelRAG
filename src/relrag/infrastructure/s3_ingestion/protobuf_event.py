"""Small decoder for SeaweedFS Filer notifications.

SeaweedFS versions may publish ``EventNotification`` directly or wrap it in a
``SubscribeMetadataResponse``. Only the key/path and directory bit are needed,
so unknown protobuf fields are skipped without generated SeaweedFS bindings.
"""

import re
from collections.abc import Iterator


def _read_varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while offset < len(data):
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, offset
        shift += 7
        if shift >= 70:
            break
    raise ValueError("Invalid protobuf varint")


def _fields(data: bytes) -> Iterator[tuple[int, int, int | bytes]]:
    offset = 0
    while offset < len(data):
        tag, offset = _read_varint(data, offset)
        number, wire_type = tag >> 3, tag & 0x07
        if number == 0:
            raise ValueError("Invalid protobuf field number")
        value: int | bytes
        if wire_type == 0:
            value, offset = _read_varint(data, offset)
        elif wire_type == 1:
            end = offset + 8
            if end > len(data):
                raise ValueError("Truncated protobuf fixed64 field")
            value, offset = data[offset:end], end
        elif wire_type == 2:
            size, offset = _read_varint(data, offset)
            end = offset + size
            if end > len(data):
                raise ValueError("Truncated protobuf bytes field")
            value, offset = data[offset:end], end
        elif wire_type == 5:
            end = offset + 4
            if end > len(data):
                raise ValueError("Truncated protobuf fixed32 field")
            value, offset = data[offset:end], end
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        yield number, wire_type, value


def decode_event(payload: bytes, kafka_key: bytes | None) -> tuple[str, bool, str]:
    """Return ``(path, is_directory, event_type)`` for one Filer event."""
    path = kafka_key.decode("utf-8") if kafka_key else ""
    top_fields = list(_fields(payload))
    field_one = next(
        (bytes(value) for number, wire_type, value in top_fields if number == 1 and wire_type == 2),
        b"",
    )
    field_two = next(
        (bytes(value) for number, wire_type, value in top_fields if number == 2 and wire_type == 2),
        b"",
    )
    field_three = next(
        (value for number, wire_type, value in top_fields if number == 3 and wire_type == 0),
        None,
    )

    # SubscribeMetadataResponse.directory is a UTF-8 path and ts_ns is a large
    # timestamp. EventNotification field 1/2 are serialized Entry messages;
    # field 3 is only the delete_chunks boolean.
    is_subscription_response = field_one.startswith((b"/", b"buckets/")) or (
        isinstance(field_three, int) and field_three > 1 and field_two
    )
    if is_subscription_response:
        if not path:
            path = field_one.decode("utf-8")
        event_notification = field_two
    else:
        event_notification = payload

    if not path or not event_notification:
        raise ValueError("SeaweedFS event is missing its path or notification")

    old_entry: bytes | None = None
    new_entry: bytes | None = None
    for number, wire_type, value in _fields(event_notification):
        if number == 1 and wire_type == 2:
            old_entry = bytes(value)
        elif number == 2 and wire_type == 2:
            new_entry = bytes(value)

    if old_entry is None and new_entry is not None:
        event_type = "create"
    elif old_entry is not None and new_entry is None:
        event_type = "delete"
    elif old_entry is not None and new_entry is not None:
        event_type = "update"
    else:
        event_type = "unknown"

    entry = new_entry or old_entry or b""
    is_directory = False
    for number, wire_type, value in _fields(entry):
        if number == 2 and wire_type == 0:
            is_directory = bool(value)
            break
    return path, is_directory, event_type


def parse_filer_s3_path(path: str) -> tuple[str, str, str | None] | None:
    """Map a Filer path under ``/buckets`` to ``(bucket, key, version_id)``.

    SeaweedFS stores a versioned key's history under ``<key>.versions/<id>``.
    Strip that internal suffix to recover the S3 key before listing its versions.
    """
    normalized = path.lstrip("/")
    if not normalized.startswith("buckets/"):
        return None
    parts = normalized.split("/", 2)
    if len(parts) < 3:
        return None
    bucket, object_path = parts[1], parts[2]
    if not bucket or not object_path:
        return None

    version_id: str | None = None
    marker = ".versions/"
    if marker in object_path:
        object_path, version_id = object_path.rsplit(marker, 1)
        # Filer names are v_<32 hex>, ListObjectVersions returns only the hex.
        # Leave arbitrary opaque S3 identifiers unchanged.
        if re.fullmatch(r"v_[0-9a-fA-F]{32}", version_id):
            version_id = version_id[2:]
        if not version_id:
            version_id = None
    elif object_path.endswith(".versions"):
        object_path = object_path[: -len(".versions")]
    return bucket, object_path, version_id
