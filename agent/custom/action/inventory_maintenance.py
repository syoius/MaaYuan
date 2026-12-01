"""Compose inventory reports, the backpack scanner and the existing training tasks."""

from __future__ import annotations

import re
import tempfile
import uuid
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from custom.action.fixed_reward_reporting import _item_names
from custom.action.inventory_reporting import (
    AUTO_UPLOAD_MODE,
    AUTH_NODE_NAME,
    BoundAccount,
    LOCAL_ONLY_MODE,
    TOKEN_REQUIRED_HINT,
    append_inventory_report,
    bound_account_report_filename,
    build_exchange_document,
    get_bound_account,
    inventory_recovery_hint,
    read_upload_settings,
    report_device_scope,
    resolve_inventory_report_destination,
    update_upload_status,
    upload_inventory_document,
)
from custom.action.maintenance_stock import (
    ReportTarget,
    Stock,
    SweepBatch,
    SweepLedger,
    cloud_stock,
    local_stock,
    maintenance_lock,
    now,
    report_records,
    timestamp,
)
from custom.action.maintenance_training import (
    BOOK_XP,
    CONFIG,
    Goal,
    Stage,
    book_experience,
    load_goals,
    merge_fields,
)
from custom.action.paged_item_recognition import _parse_params
from custom.reco.agent_item import REPO_ROOT, _ocr_results
from utils import logger


ENTRY = "库存保持启动"
SCAN = "背包识别-已在养成页-道具"
START = "点击开始历练扫荡"
SETTLED = "历练扫荡-固定奖励上报"
ENERGY = "体力不足check"
QUOTA = "历练次数不足check"
LOCKED = "库存保持-关卡不可扫"
CLOSED = "库存保持-历练未开放"
MAXIMUM = "历练扫荡-自适应次数检测"
RED_COST = "历练扫荡-检测行动力是否充足"
COUNTER = "历练扫荡-实际次数4"
SWEEP_COUNT_PATTERN = r"^[1-9][0-9]*$"
HOME = "返回主界面左半屏"
NO_ACTION = {"type": "DoNothing", "param": {}}
GROUP_LIMIT = 6


def terminal(context, entry, overrides=None):
    if context.tasker.stopping:
        raise RuntimeError("任务已停止")
    detail = context.run_task(entry, overrides or {})
    if (
        not detail
        or not detail.status.succeeded
        or not detail.nodes
        or not detail.nodes[-1].completed
    ):
        raise RuntimeError(f"{entry} 未完成")
    return detail.nodes[-1].name


def progress(context, message):
    logger.info(f"【库存保持】{message}")
    terminal(context, "库存保持-进度", {"库存保持-进度": {"focus": message}})


def go_home(context):
    terminal(context, HOME)


def document(
    counts,
    names,
    channel,
    kind,
    account,
    instant,
    scope=None,
    *,
    invocation_id=None,
    exported_at=None,
):
    results = [
        {"entity_type": "item", "item_id": key, "item_name": names[key], "count": count}
        for key, count in counts.items()
    ]
    return build_exchange_document(
        results,
        invocation_id or uuid.uuid4().hex,
        instant,
        exported_at or instant,
        channel,
        kind,
        scope,
        account,
    )


def scan_backpack(context, target, names):
    child = context.clone()
    params = _parse_params(
        child.get_node_data(SCAN)["action"]["param"]["custom_action_param"]
    )
    with tempfile.TemporaryDirectory() as directory:
        capture = Path(directory) / "StockReport.txt"
        overrides = {
            AUTH_NODE_NAME: {
                "attach": {"mode": LOCAL_ONLY_MODE, "inventory_report_filename": ""}
            },
            "背包识别-已在物品页": {"action": NO_ACTION},
            SCAN: {
                "next": [],
                "action": {
                    "param": {
                        "custom_action_param": {
                            **params,
                            "inventory_report_path": str(capture),
                        }
                    }
                },
            },
        }
        if terminal(child, "背包识别-start", overrides) != SCAN:
            raise ValueError("背包未完成养成页扫描")
        rows = list(report_records(capture, names))
        if (
            len(rows) != 1
            or rows[0].kind != "库存快照"
            or rows[0].channel != "背包-道具"
        ):
            raise ValueError("本次背包扫描没有生成养成页库存")
        row = rows[0]
    if not row.counts:
        raise ValueError("本次养成页没有可用的数量")
    snapshot = document(
        row.counts,
        names,
        row.channel,
        "stock_snapshot",
        target.account,
        row.time.isoformat(),
        "listed",
    )
    append_inventory_report(
        target.rewards, snapshot, LOCAL_ONLY_MODE, device_scope=target.device_scope
    )
    return Stock(row.counts, dict.fromkeys(row.counts, row.time))


def open_stage(child, goal: Goal, stage: Stage):
    ready = f"想扫荡几次{goal.kind}历练"
    options = deepcopy(stage.override)
    # Stop the original adaptive chain at the dialog, before its automatic submit.
    merge_fields(
        options,
        {
            f"进入{goal.kind}历练扫荡界面": {"next": [MAXIMUM, ready]},
            MAXIMUM: {"next": [ready], "on_error": []},
            ready: {"next": [], "on_error": []},
            f"选择你的{goal.kind}历练": {"timeout": 5000, "on_error": [CLOSED]},
            f"进入你的{goal.label}": {"timeout": 5000, "on_error": [LOCKED]},
            f"找到{goal.kind}历练具体层数": {"timeout": 5000, "on_error": [LOCKED]},
            "下滑-密探列表-两行": {"max_hit": 6},
            ENERGY: {"next": []},
            QUOTA: {"next": []},
        },
    )
    end = terminal(child, f"刷{goal.kind}历练启动", options)
    if end not in (ready, ENERGY, QUOTA, LOCKED, CLOSED):
        raise RuntimeError(f"{goal.label}没有进入扫荡设置")
    return end


def affordable_count(child, wanted):
    read_count = {
        COUNTER: {"recognition": {"param": {"expected": [SWEEP_COUNT_PATTERN]}}}
    }
    expected_after_minus = None
    while not child.tasker.stopping:
        image = child.tasker.controller.post_screencap().wait().get()
        if image is None:
            raise RuntimeError("读取扫荡界面截图失败")
        detail = child.run_recognition(COUNTER, image, read_count)
        digits = (
            {r.text.strip() for r in _ocr_results(detail)}
            if detail and detail.hit
            else set()
        )
        number = digits.pop() if len(digits) == 1 else ""
        if not re.fullmatch(SWEEP_COUNT_PATTERN, number):
            raw = [r.text for r in getattr(detail, "all_results", [])]
            raise ValueError(
                f"无法确认扫荡次数，计划 {wanted} 次，次数区域 OCR 候选 {raw!r}"
            )
        count = int(number)
        if expected_after_minus is not None and count != expected_after_minus:
            raise ValueError(
                f"减少扫荡次数后应为 {expected_after_minus}，界面读到 {count}"
            )
        start = child.run_recognition(START, image)
        red = child.run_recognition(RED_COST, image)
        if not start or not start.hit or red is None:
            raise ValueError("无法确认扫荡按钮或体力状态")
        if not red.hit and count <= wanted:
            logger.info(f"【库存保持】界面已确认 {count} 次，体力足够，准备扫荡")
            return count
        if count == 1:
            logger.info("【库存保持】界面已减至 1 次，体力仍不足，本批跳过")
            return 0
        if expected_after_minus is None:
            reasons = []
            if count > wanted:
                reasons.append(f"超过本批计划 {wanted} 次")
            if red.hit:
                reasons.append("当前次数所需体力不足")
            logger.info(
                f"【库存保持】界面选中 {count} 次，{'，'.join(reasons)}，自动减次"
            )
        logger.debug(
            f"【库存保持】次数 {count} → {count - 1}，体力{'不足' if red.hit else '足够'}"
        )
        expected_after_minus = count - 1
        terminal(
            child,
            RED_COST,
            {
                RED_COST: {
                    "recognition": {"type": "DirectHit"},
                    "next": [],
                    "on_error": [],
                }
            },
        )
    raise RuntimeError("任务已停止")


def sync_sweep_report(batch, ledger, path, settings):
    result = upload_inventory_document(batch.document, settings)
    received = result.success and result.received_records == 1
    if received:
        batch.received = True
        ledger.save()
    status = (
        "自动上报成功"
        if received
        else "上报结果未确认"
        if result.success
        else "自动上报失败"
    )
    if path.is_file():
        try:
            update_upload_status(path, batch.id, f"{status}（{result.message}）")
        except (OSError, ValueError) as exc:
            logger.warning(f"【库存保持】无法更新本地上报状态。{exc}")
    if received:
        logger.info(f"【库存保持】YuanHub 已收录扫荡奖励（{result.message}）")
    else:
        permission_hint = (
            "请检查连接码的「导入并更新库存」权限和绑定账号。"
            if result.status_code == 403
            else ""
        )
        logger.warning(
            f"【库存保持】{status}（{result.message}），已保留本地报告。"
            f"{permission_hint}{inventory_recovery_hint(result)}"
        )


def restore_reports(ledger, target, names):
    batches = [
        batch
        for batch in ledger.batches.values()
        if batch.document
        and (target.account or batch.report_name == target.rewards.name)
    ]
    if not batches:
        return
    records = {row.id for row in report_records(target.rewards, names)}
    for batch in batches:
        if batch.id not in records:
            status = (
                "自动上报成功"
                if batch.received
                else "等待自动上报"
                if batch.upload_to
                else LOCAL_ONLY_MODE
            )
            append_inventory_report(
                target.rewards, batch.document, status, device_scope=target.device_scope
            )


def submit(
    child, stage, count, stock, ledger, target, names, upload_settings, cloud_baselines
):
    gains = {key: n * count for key, n in stage.rewards.items()}
    batch_id = uuid.uuid4().hex
    started_at = now()
    batch = SweepBatch(
        f"myshare:{batch_id}",
        started_at.isoformat(),
        list(gains),
        count,
        upload_to=upload_settings.base_url if upload_settings else None,
        report_name=target.rewards.name,
        cloud_baselines={
            item: cloud_baselines[item].isoformat()
            for item in gains
            if item in cloud_baselines
        },
    )
    ledger.batches[batch.id] = batch
    ledger.save()
    # Only this call may submit. A timeout leaves the write-ahead entry pending.
    try:
        end = terminal(
            child,
            START,
            {
                START: {
                    "next": [ENERGY, QUOTA, SETTLED],
                    "on_error": [],
                    "timeout": 12000,
                },
                ENERGY: {"next": []},
                QUOTA: {"next": []},
                SETTLED: {"action": NO_ACTION, "next": [], "on_error": []},
            },
        )
    except RuntimeError as exc:
        raise RuntimeError(
            f"本批设置 {count} 次，扫荡结算未确认，实际次数需用新库存核对"
        ) from exc
    if end in (ENERGY, QUOTA):
        batch.rejected = True
        ledger.save()
        return end
    if end != SETTLED:
        raise RuntimeError(
            f"本批设置 {count} 次，扫荡结算未确认，实际次数需用新库存核对"
        )
    settled_at = now()
    batch.settled_at = settled_at.isoformat()
    batch.document = document(
        gains,
        names,
        stage.override[CONFIG]["attach"]["acquisition_channel"],
        "reward_delta",
        target.account,
        started_at.isoformat(timespec="milliseconds"),
        invocation_id=batch_id,
        exported_at=settled_at.isoformat(timespec="milliseconds"),
    )
    ledger.save()
    status = "等待自动上报" if upload_settings else LOCAL_ONLY_MODE
    try:
        append_inventory_report(
            target.rewards, batch.document, status, device_scope=target.device_scope
        )
    except OSError as exc:
        logger.warning(f"【库存保持】已保存结算，暂时无法生成 TXT 报告：{exc}")
    for key, gain in gains.items():
        stock.counts[key] += gain
    if upload_settings:
        sync_sweep_report(batch, ledger, target.rewards, upload_settings)
    return end


def log_inventory(goal, counts, names):
    if goal.experience:
        books = "、".join(f"{names[k]} {counts.get(k, '未知')}" for k in BOOK_XP)
        total = str(book_experience(counts))
        if not BOOK_XP.keys() <= counts.keys():
            total = f"至少 {total}" if BOOK_XP.keys() & counts.keys() else "未知"
        logger.info(
            f"【库存保持】{goal.label}库存：{books}。折合经验 {total}，目标 {goal.experience}"
        )
    else:
        items = "、".join(
            f"{names[k]} {counts.get(k, '未知')}/{target}"
            for k, target in goal.targets.items()
        )
        logger.info(f"【库存保持】{goal.label}库存（当前/目标）：{items}")


def train(
    context, goals, stock, ledger, target, names, upload_settings, cloud_baselines
):
    for goal in goals:
        unavailable = set()
        left = GROUP_LIMIT
        while True:
            gaps = goal.gaps(stock.counts)
            if gaps is None:
                progress(
                    context,
                    f"{goal.label}库存未知，无法计算所需次数，本轮已刷 {GROUP_LIMIT - left} 次",
                )
                break
            if not gaps:
                progress(
                    context,
                    f"{goal.label}库存已达标，还需 0 次，本轮已刷 {GROUP_LIMIT - left} 次",
                )
                break
            missing = "、".join(f"{names.get(k, k)} {v}" for k, v in gaps.items())
            plan = goal.plan_batches(gaps, unavailable)
            remaining_runs = sum(n for _, n in plan)
            if not left or not plan:
                reason = (
                    f"本次已扫满 {GROUP_LIMIT} 次"
                    if not left
                    else f"没有可扫关卡，本轮已刷 {GROUP_LIMIT - left} 次"
                )
                estimate = f"，按可扫关卡还需 {remaining_runs} 次" if plan else ""
                progress(context, f"{goal.label}{reason}，还缺{missing}{estimate}")
                break
            stage, needed = plan[0]
            wanted = min(needed, left)
            stage_label = f"第{stage.name}层" if goal.kind == "修为" else stage.name
            batch_label = f"{goal.label} · {stage_label}"
            logger.info(
                f"【库存保持】{goal.label}还缺{missing}。按可扫关卡预计还需 {remaining_runs} 次，本批计划{stage_label} {wanted} 次"
            )
            child = context.clone()
            end = open_stage(child, goal, stage)
            if end == CLOSED:
                progress(
                    context,
                    f"{goal.label}未开放，本轮已刷 {GROUP_LIMIT - left} 次，还缺{missing}",
                )
                go_home(context)
                break
            if end == LOCKED:
                logger.info(f"【库存保持】{batch_label}不可扫，重新选关")
                unavailable.add(stage.name)
            elif end not in (ENERGY, QUOTA):
                count = affordable_count(child, wanted)
                if count:
                    end = submit(
                        child,
                        stage,
                        count,
                        stock,
                        ledger,
                        target,
                        names,
                        upload_settings,
                        cloud_baselines,
                    )
                    if end == SETTLED:
                        left -= count
                        updated = "、".join(
                            f"{names[k]} {stock.counts[k]}" for k in stage.rewards
                        )
                        progress(
                            context,
                            f"{batch_label}计划 {wanted} 次，实际结算 {count} 次，本轮已刷 {GROUP_LIMIT - left} 次。记账后库存：{updated}",
                        )
                else:
                    end = ENERGY
            go_home(context)
            if end == ENERGY:
                progress(
                    context,
                    f"体力不足，结束库存保持。{goal.label}本轮已刷 {GROUP_LIMIT - left} 次，还缺{missing}，按可扫关卡还需 {remaining_runs} 次",
                )
                return
            if end == QUOTA:
                progress(
                    context,
                    f"{goal.label}次数已用完，本轮已刷 {GROUP_LIMIT - left} 次，还缺{missing}，按可扫关卡还需 {remaining_runs} 次",
                )
                break


def execute(context, config, root=REPO_ROOT):
    goals = load_goals(root, config)
    if not goals:
        logger.info("【库存保持】未勾选目标，本轮扫荡 0 次")
        return
    mode = config["stock_source"]
    if (
        mode not in ("local_report", "yuanhub")
        or type(config["scan_if_missing"]) is not bool
    ):
        raise ValueError("库存来源或背包识别配置无效")
    names = _item_names(root / "agent/items.json")
    wanted = {k: names[k] for goal in goals for k in (goal.targets or BOOK_XP)}
    directory = root / "data/inventory-maintenance"
    with ExitStack() as locks:
        device = report_device_scope(context)
        if not device:
            raise RuntimeError("无法读取稳定的设备标识，不能核对先前的扫荡记录")
        device_key = f"device:{device}"
        locks.enter_context(maintenance_lock(directory, device_key))
        settings = read_upload_settings(context, resolve_connection=False)
        unassigned = SweepLedger(directory, device_key)
        account = None
        cloud = mode == "yuanhub"
        if settings.token:
            binding_key = sha256(
                f"{settings.base_url}\0{settings.token}".encode()
            ).hexdigest()
            binding = unassigned.local_bindings.get(binding_key)
            if not cloud and binding:
                account = BoundAccount(**binding)
            else:
                try:
                    account = get_bound_account(
                        replace(settings, mode=AUTO_UPLOAD_MODE)
                    )
                except Exception as exc:
                    progress(context, f"读取库存账号失败：{exc}")
        elif cloud:
            progress(context, f"{TOKEN_REQUIRED_HINT}，以确定云库存归属")
        allow_local_profile = (
            not settings.token and unassigned.local_profile != "scan_required"
        )
        explicit_file = (
            settings.report_filename
            if not cloud
            and allow_local_profile
            and unassigned.local_profile == "legacy"
            else None
        )
        if account:
            target = ReportTarget(
                resolve_inventory_report_destination(
                    None, bound_account_report_filename(account), root
                ),
                account.id,
                report_device_scope(context, settings.token),
            )
        else:
            path = (
                resolve_inventory_report_destination(None, explicit_file, root)
                if explicit_file
                else directory / "unassigned" / f"{device}.txt"
            )
            target = ReportTarget(path, None, device)

        legacy = {
            "unresolved:yuanhub",
            f"unresolved:yuanhub:device:{device}",
            "unresolved:local_report",
            "unresolved:local_report:",
            f"file:{(root / 'DailyRewards.txt').resolve()}",
        }
        if settings.token:
            legacy.add(
                "unresolved:yuanhub:" + sha256(settings.token.encode()).hexdigest()
            )
        if settings.report_filename:
            alias = resolve_inventory_report_destination(
                None, settings.report_filename, root
            )
            legacy.update(
                (f"unresolved:local_report:{settings.report_filename}", f"file:{alias}")
            )
        unassigned.import_legacy(legacy)
        ledger = unassigned
        if account:
            verified = {"id": account.id, "name": account.name}
            if binding != verified or unassigned.local_profile != "scan_required":
                unassigned.local_bindings[binding_key] = verified
                unassigned.local_profile = "scan_required"
                unassigned.local_since = None
                unassigned.save()
            account_key = f"account:{settings.base_url}:{account.id}"
            locks.enter_context(maintenance_lock(directory, account_key))
            ledger = SweepLedger(directory, account_key)
            ledger.import_legacy({account.id})

        upload_settings = settings if cloud and account else None
        if upload_settings:
            for batch in ledger.batches.values():
                if (
                    batch.document
                    and batch.upload_to == settings.base_url
                    and not batch.received
                ):
                    sync_sweep_report(batch, ledger, target.rewards, upload_settings)
        try:
            restore_reports(ledger, target, names)
        except (OSError, ValueError) as exc:
            logger.warning(f"【库存保持】无法补齐 TXT 报告：{exc}")

        stock = Stock()
        stock_source = "YuanHub 云库存" if cloud else "本地库存报告"
        try:
            if cloud and account:
                stock = cloud_stock(account.id, settings, wanted)
            elif not cloud and (account or allow_local_profile):
                since = None
                if not account and unassigned.local_profile == "device_report":
                    if not unassigned.local_since:
                        last_scan = max(
                            (
                                row.time
                                for row in report_records(target.rewards, names)
                                if row.kind == "库存快照" and row.channel == "背包-道具"
                            ),
                            default=None,
                        )
                        if last_scan is None:
                            unassigned.local_profile = "scan_required"
                            unassigned.save()
                            raise ValueError("设备报告需要重新盘点")
                        unassigned.local_since = last_scan.isoformat()
                        unassigned.save()
                    since = timestamp(unassigned.local_since)
                stock = local_stock(
                    root,
                    settings
                    if account
                    else replace(settings, report_filename=explicit_file),
                    wanted,
                    target,
                    since=since,
                )
        except HTTPError as exc:
            reason = (
                "连接码缺少查看当前库存权限" if exc.code == 403 else f"HTTP {exc.code}"
            )
            progress(context, f"读取 YuanHub 库存失败：{reason}")
        except Exception as exc:
            progress(context, f"读取库存失败：{exc}")

        previous_cloud_counts = stock.counts.copy() if cloud else {}
        cloud_baselines = stock.baselines.copy() if cloud else {}
        previously_known = stock.counts.keys() & wanted.keys()
        ledger.mask_unverified(stock, cloud=cloud, same_scope=True)
        if ledger is not unassigned:
            unassigned.mask_unverified(stock, cloud=cloud, same_scope=False)
        if unverified := previously_known - stock.counts.keys():
            items = "、".join(names[item] for item in sorted(unverified))
            logger.info(f"【库存保持】{items}的旧读数无法覆盖待核对结算，需要更新盘点")
        if config["scan_if_missing"] and any(
            goal.gaps(stock.counts) is None for goal in goals
        ):
            logger.info(f"【库存保持】{stock_source}缺少可用读数，开始识别养成背包")
            try:
                scanned = scan_backpack(context, target, names)
                stock_source = (
                    f"本次养成背包盘点及{stock_source}"
                    if stock.counts.keys() - scanned.counts.keys()
                    else "本次养成背包盘点"
                )
                stock.counts.update(scanned.counts)
                stock.baselines.update(scanned.baselines)
                ledger.observe(scanned, previous_cloud_counts if account else None)
                if ledger is not unassigned:
                    unassigned.observe(scanned)
                elif not settings.token and unassigned.local_profile == "scan_required":
                    unassigned.local_profile = "device_report"
                    unassigned.local_since = min(scanned.baselines.values()).isoformat()
                    unassigned.save()
            except Exception as exc:
                progress(context, f"背包盘点失败：{exc}")
            go_home(context)
        logger.info(f"【库存保持】库存来源：{stock_source}")
        for goal in goals:
            log_inventory(goal, stock.counts, names)
        train(
            context,
            goals,
            stock,
            ledger,
            target,
            names,
            upload_settings,
            cloud_baselines,
        )


@AgentServer.custom_action("InventoryMaintenance")
class InventoryMaintenance(CustomAction):
    def run(
        self, context: Context, argv: CustomAction.RunArg
    ) -> CustomAction.RunResult:
        try:
            execute(context, context.get_node_data(ENTRY)["attach"])
            return CustomAction.RunResult(success=True)
        except Exception as exc:
            logger.exception(f"库存保持已停止：{exc}")
            return CustomAction.RunResult(success=False)
