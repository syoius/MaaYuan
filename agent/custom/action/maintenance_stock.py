"""Read scoped V2 snapshots and persist individual sweep attempts."""

from __future__ import annotations

import hashlib
import json
import os
import re
from codecs import BOM_UTF8
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib import request

from custom.action.inventory_reporting import (
    ACCOUNT_ID_PATTERN,
    MACHINE_MARKER,
    MAX_COUNT,
    REPORT_END,
    REPORT_START,
    UploadSettings,
    inventory_file_lock,
    resolve_inventory_report_destination,
)


@dataclass
class Stock:
    counts: dict[str, int] = field(default_factory=dict)
    baselines: dict[str, datetime] = field(default_factory=dict)
    receipts: set[str] = field(default_factory=set)
    user_id: str | None = None


@dataclass(frozen=True)
class ReportTarget:
    rewards: Path
    account: str | None
    device_scope: str | None = None


@dataclass
class Record:
    time: datetime
    id: str
    owner: str | None
    kind: str
    channel: str
    scope: str | None
    counts: dict[str, int]
    device_scope: str | None


def timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("库存时间无效")
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("库存时间缺少时区")
    return result


def now() -> datetime:
    return datetime.now(timezone.utc)


def parse_item_block(path, block, names, reverse) -> Record:
    fields = dict(
        s.split("：", 1) for s in block if "：" in s and not s.startswith(" ")
    )
    markers = [s[len(MACHINE_MARKER) :] for s in block if s.startswith(MACHINE_MARKER)]
    if len(markers) != 1:
        raise ValueError(f"{path.name} 缺少有效库存记录标记")
    ref = json.loads(markers[0])
    sections = [s for s in block if s in ("道具：", "密探：")]
    ids = ref["r"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(i, str) and i for i in ids)
        or len(ids) != len(sections)
        or len(set(sections)) != len(sections)
    ):
        raise ValueError(f"{path.name} 库存记录分区不一致")
    counts = {}
    for s in block[block.index("道具：") + 1 :]:
        if not s.startswith("  "):
            break
        name, sep, amount = s.strip().rpartition(" × ")
        key = reverse.get(name, name)
        if not sep or not re.fullmatch(r"[0-9]+", amount) or key in counts:
            raise ValueError(f"{path.name} 道具数量格式无效")
        if key in names:
            count = int(amount)
            if count > MAX_COUNT:
                raise ValueError(f"{path.name} 道具数量超出范围")
            counts[key] = count
    owner = ref.get("a")
    if owner != fields.get("子账号ID") or (
        owner is not None and not ACCOUNT_ID_PATTERN.fullmatch(owner)
    ):
        raise ValueError(f"{path.name} 库存记录账号不一致")
    kind = fields["类型"]
    if (
        kind not in ("奖励增量", "库存快照")
        or (kind == "库存快照" and ref.get("s") not in ("listed", "full"))
        or (kind == "奖励增量" and ref.get("s") is not None)
    ):
        raise ValueError(f"{path.name} 库存记录类型或快照范围无效")
    return Record(
        timestamp(fields["时间"]),
        ids[sections.index("道具：")],
        owner,
        fields["类型"],
        fields["渠道"],
        ref.get("s"),
        counts,
        ref.get("d"),
    )


def report_records(path: Path, names: dict[str, str]):
    """Read only complete item blocks written by append_inventory_report."""
    if not path.is_file():
        return
    reverse = {name: key for key, name in names.items()}
    block = None
    header = REPORT_START.encode()
    footer = REPORT_END.encode()
    item_section = "道具：".encode()
    with path.open("rb") as stream:
        for index, raw in enumerate(stream):
            line = raw.rstrip(b"\r\n")
            if index == 0:
                line = line.removeprefix(BOM_UTF8)
            if line == header:
                block = []
            elif line == footer and block is not None:
                if item_section in block:
                    yield parse_item_block(
                        path, [row.decode("utf-8") for row in block], names, reverse
                    )
                block = None
            elif block is not None:
                block.append(line)


def local_stock(
    root: Path,
    settings: UploadSettings,
    names: dict[str, str],
    target: ReportTarget,
    *,
    since: datetime | None = None,
) -> Stock:
    profile_paths = {target.rewards}
    if settings.report_filename:
        profile_paths.update(
            resolve_inventory_report_destination(
                None, settings.report_filename, root, filename_prefix=prefix
            )
            for prefix in ("StockReport", "DailyRewards")
        )
    scoped_paths = profile_paths.copy()
    if not settings.report_filename:
        scoped_paths.update(
            root / f"{prefix}.txt" for prefix in ("StockReport", "DailyRewards")
        )
    paths = scoped_paths.copy()
    if target.account:
        paths.update(
            p
            for p in target.rewards.parent.glob("*.txt")
            if re.fullmatch(r"(?:StockReport|DailyRewards)(?:-.+)?", p.stem)
        )
    records = {}
    for path in sorted(paths):
        for row in report_records(path, names):
            if row.owner:
                matches = (
                    row.owner == target.account and path.parent == target.rewards.parent
                )
            elif row.device_scope:
                matches = (
                    row.device_scope == target.device_scope and path in scoped_paths
                )
            else:
                matches = target.account is None and path in profile_paths
            if not matches or (since is not None and row.time < since):
                continue
            prior = records.setdefault(row.id, row)
            if prior != row:
                raise ValueError("本地报告中同一记录 ID 的内容冲突")
    stock = Stock()
    for row in sorted(records.values(), key=lambda r: (r.time, r.kind == "库存快照")):
        stock.receipts.add(row.id)
        if row.kind == "库存快照":
            values = (
                dict.fromkeys(names, 0) | row.counts
                if row.scope == "full"
                else row.counts
            )
            stock.counts.update(values)
            stock.baselines.update(dict.fromkeys(values, row.time))
        elif row.kind == "奖励增量":
            for key, count in row.counts.items():
                if key in stock.counts:
                    stock.counts[key] += count
                    if stock.counts[key] > MAX_COUNT:
                        raise ValueError("本地库存数量超出允许范围")
    return stock


def cloud_stock(
    account_id: str, settings: UploadSettings, names: dict[str, str]
) -> Stock:
    req = request.Request(
        settings.base_url + "/open-api/inventory/current?entity_type=item",
        headers={
            "Authorization": f"Bearer {settings.token}",
            "Accept": "application/json",
        },
    )
    with request.urlopen(req, timeout=10) as response:
        payload = json.load(response)
    if (
        not isinstance(payload, dict)
        or payload.get("status_code", payload.get("statusCode")) != 200
        or not isinstance(payload.get("data"), list)
    ):
        raise ValueError("YuanHub 库存响应无效")
    stock = Stock()
    rows = payload["data"]
    if not rows:
        return stock
    if (
        len(rows) != 1
        or not isinstance(rows[0], dict)
        or rows[0].get("entity_type") != "item"
        or rows[0].get("account_id") != account_id
    ):
        raise ValueError("YuanHub 返回的库存与连接码绑定账号不一致")
    row = rows[0]
    if isinstance(row.get("user_id"), str) and row["user_id"]:
        stock.user_id = row["user_id"]
    if not isinstance(row.get("entries"), dict):
        raise ValueError("YuanHub 缺少库存条目")
    full = timestamp(row["full_baseline_at"]) if row.get("full_baseline_at") else None
    for key in names:
        item = row["entries"].get(key, {"count": 0})
        if not isinstance(item, dict):
            continue
        try:
            listed = (
                timestamp(item["listed_baseline_at"])
                if item.get("listed_baseline_at")
                else None
            )
        except ValueError:
            continue
        dates = [date for date in (full, listed) if date]
        if dates:
            count = item.get("count")
            if type(count) is not int or not 0 <= count <= MAX_COUNT:
                continue
            stock.counts[key] = count
            stock.baselines[key] = max(dates)
    return stock


def maintenance_lock(directory: Path, key: str):
    directory.mkdir(parents=True, exist_ok=True)
    return inventory_file_lock(
        directory / (SweepLedger.digest(key) + ".lock"),
        busy="此账号已有库存保持任务正在执行",
    )


@dataclass
class SweepBatch:
    id: str
    started_at: str
    items: list[str]
    cloud_baselines: dict[str, str] = field(default_factory=dict)
    ended_at: str | None = None
    confirmed: bool = False


class SweepLedger:
    def __init__(self, directory: Path, key: str):
        self.directory = directory
        filename = self.digest(key) + ".json"
        self.path = directory / ("checks-" + filename)
        source = (
            self.path if self.path.exists() else directory / ("batches-" + filename)
        )
        data = json.loads(source.read_text("utf-8")) if source.exists() else {}
        self.batches = {}
        for entry in data.get("batches", []):
            if not entry.get("rejected"):
                batch = SweepBatch(
                    entry["id"],
                    entry["started_at"],
                    entry["items"],
                    entry.get("cloud_baselines", {}),
                    entry.get("ended_at") or entry.get("settled_at"),
                    entry.get("confirmed", False),
                )
                self.batches[batch.id] = batch
        self.cloud_needs_snapshot = data.get("cloud_needs_snapshot", {})
        self.local_profile = data.get("local_profile", "legacy")
        self.local_since = data.get("local_since")
        self.local_bindings = data.get("local_bindings", {})
        self.owners = data.get("owners", {})

    @staticmethod
    def digest(key: str) -> str:
        return hashlib.sha256(key.encode()).hexdigest()

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "batches": [asdict(batch) for batch in self.batches.values()],
                    "cloud_needs_snapshot": self.cloud_needs_snapshot,
                    "local_profile": self.local_profile,
                    "local_since": self.local_since,
                    "local_bindings": self.local_bindings,
                    "owners": self.owners,
                },
                stream,
            )
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(self.path)

    def import_legacy(self, keys: set[str]):
        changed = False
        for key in sorted(keys):
            path = self.directory / (self.digest(key) + ".json")
            if not path.exists():
                continue
            for item, row in json.loads(path.read_text("utf-8")).items():
                batch = self.batches.get(row["id"])
                if batch is None:
                    batch = SweepBatch(row["id"], row["time"], [])
                    self.batches[batch.id] = batch
                if item not in batch.items:
                    batch.items.append(item)
                    changed = True
        if changed:
            self.save()

    def observe(self, stock: Stock, previous_cloud_counts: dict[str, int]):
        differences = {
            item: stock.baselines[item].isoformat()
            for item, count in stock.counts.items()
            if previous_cloud_counts.get(item) != count
        }
        if differences:
            self.cloud_needs_snapshot.update(differences)
            self.save()

    def mask_unverified(
        self, stock: Stock, *, cloud: bool, trust_receipts: bool = False
    ):
        # Holding the run lock establishes an upper bound for an interrupted click.
        pending = [b for b in self.batches.values() if not b.ended_at]
        if pending:
            cutoff = now().isoformat()
            for batch in pending:
                batch.ended_at = cutoff
            self.save()

        if cloud:
            for item, observed in self.cloud_needs_snapshot.items():
                baseline = stock.baselines.get(item)
                if baseline and baseline < timestamp(observed):
                    stock.counts.pop(item, None)
        for batch in self.batches.values():
            effective = timestamp(batch.started_at)
            effective = effective.replace(
                microsecond=effective.microsecond // 1000 * 1000
            )
            cutoff = timestamp(batch.ended_at)
            for item in batch.items:
                baseline = stock.baselines.get(item)
                if baseline is None or baseline > cutoff:
                    continue
                if not cloud and batch.id in stock.receipts and baseline < effective:
                    continue
                if (
                    cloud
                    and trust_receipts
                    and batch.confirmed
                    and batch.cloud_baselines.get(item) == baseline.isoformat()
                    and baseline < effective
                ):
                    continue
                stock.counts.pop(item, None)
