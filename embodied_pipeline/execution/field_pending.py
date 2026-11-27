"""Shared durable single-motion reservation for every field-console sender.

One existing file (outputs/field_control_state/pending_client.json) serialises
the legacy navigation page, V4 node hand-off and the 619 numeric page. It is
created exclusively before a goal leaves the client and removed only by the
owner for the same request_id after a terminal answer. Unknown/disconnect keeps
it; an operator archive (never delete) is allowed only from the owning page.
Files written before owners were recorded are treated as legacy-owned.
"""
import json
import os
import uuid

LEGACY_OWNER = "legacy_navigation"
G1_NUMERIC_OWNER = "g1_619_numeric_goal"


def read_pending(path):
    """None if absent; the parsed record (with owner) or an unreadable marker."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError
    except ValueError:
        # Keep the established manual path: the legacy page may archive it.
        return {"owner": LEGACY_OWNER, "unreadable": True}
    return {**value, "owner": value.get("owner") or LEGACY_OWNER}


def describe(record):
    if record is None:
        return "无"
    if record.get("unreadable"):
        return "无法解析的在途记录（按未知处理）"
    return f"{record.get('owner')} 的请求 {record.get('request_id')}（{record.get('status')}）"


def reserve_pending(path, record):
    """Exclusive create + fsync; raises FileExistsError if anyone holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False)
        stream.flush()
        os.fsync(stream.fileno())


def release_pending(path, request_id, owner=None):
    """Remove only our own record for this request; return whether removed."""
    record = read_pending(path)
    if (record is None or record.get("unreadable") or not request_id
            or record.get("request_id") != request_id
            or (owner is not None and record.get("owner") != owner)):
        return False
    path.unlink(missing_ok=True)
    return True


def archive_pending(path, owner):
    """Operator release from the owning page only; keeps the file as evidence."""
    record = read_pending(path)
    if record is None:
        return None
    if record.get("owner") != owner:
        raise PermissionError("在途/未核对动作属于另一页面（" + describe(record) +
                              "），只能在该页面现场核对后解除。")
    target = path.with_name("operator_cleared_" + uuid.uuid4().hex + ".json")
    path.rename(target)
    return target
