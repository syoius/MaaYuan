"""Compose inventory reports, the backpack scanner and the existing training tasks."""

from __future__ import annotations

import re
import uuid
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import replace
from urllib.error import HTTPError

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from custom.action.fixed_reward_reporting import FixedRewardPlan, _item_names, save_fixed_rewards
from custom.action.inventory_reporting import (
    AUTO_UPLOAD_MODE,
    AUTH_NODE_NAME,
    LOCAL_ONLY_MODE,
    TOKEN_REQUIRED_HINT,
    bound_account_report_filename,
    get_bound_account,
    read_upload_settings,
    report_device_scope,
    resolve_inventory_report_destination,
)
from custom.action.maintenance_stock import (
    ReportTarget,
    Stock,
    SweepHistory,
    cloud_stock,
    local_stock,
    maintenance_lock,
    now,
    report_records,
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


def scan_backpack(context, target, names):
    child = context.clone()
    scan_id = uuid.uuid4().hex
    params = _parse_params(child.get_node_data(SCAN)["action"]["param"]["custom_action_param"])
    overrides = {
        AUTH_NODE_NAME: {"attach": {"mode": LOCAL_ONLY_MODE, "inventory_report_filename": ""}},
        "背包识别-已在物品页": {"action": NO_ACTION},
        SCAN: {
            "next": [],
            "action": {
                "param": {
                    "custom_action_param": {
                        **params,
                        "inventory_report_path": str(target.rewards),
                        "invocation_id": scan_id,
                        "local_account_id": target.account,
                    }
                }
            },
        },
    }
    if terminal(child, "背包识别-start", overrides) != SCAN:
        raise ValueError("背包未完成养成页扫描")
    for row in report_records(target.rewards, names, record_id=f"myshare:{scan_id}"):
        if row.kind == "库存快照" and row.channel == "背包-道具" and row.counts:
            return Stock(row.counts, dict.fromkeys(row.counts, row.time))
    raise ValueError("本次养成页没有可用的数量")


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
    read_count = {COUNTER: {"recognition": {"param": {"expected": [SWEEP_COUNT_PATTERN]}}}}
    expected_after_minus = None
    while not child.tasker.stopping:
        image = child.tasker.controller.post_screencap().wait().get()
        if image is None:
            raise RuntimeError("读取扫荡界面截图失败")
        detail = child.run_recognition(COUNTER, image, read_count)
        digits = {r.text.strip() for r in _ocr_results(detail)} if detail and detail.hit else set()
        number = digits.pop() if len(digits) == 1 else ""
        if not re.fullmatch(SWEEP_COUNT_PATTERN, number):
            raw = [r.text for r in getattr(detail, "all_results", [])]
            raise ValueError(f"无法确认扫荡次数，计划 {wanted} 次，次数区域 OCR 候选 {raw!r}")
        count = int(number)
        if expected_after_minus is not None and count != expected_after_minus:
            raise ValueError(f"减少扫荡次数后应为 {expected_after_minus}，界面读到 {count}")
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
            energy = "不足" if red.hit else "足够"
            logger.info(
                f"【库存保持】界面选中 {count} 次，计划 {wanted} 次，体力{energy}，自动减次"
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


def submit(child, stage, count, history, target, settings, names, cloud_baselines):
    invocation_id, started_at = history.begin(stage.rewards, cloud_baselines)
    try:
        # The existing result OCR gates the shared fixed-reward writer below.
        end = terminal(
            child,
            START,
            {
                START: {"next": [ENERGY, QUOTA, SETTLED], "on_error": [], "timeout": 12000},
                ENERGY: {"next": []},
                QUOTA: {"next": []},
                SETTLED: {"action": NO_ACTION, "next": [], "on_error": []},
            },
        )
        if end not in (ENERGY, QUOTA, SETTLED):
            raise RuntimeError(f"扫荡停止于 {end}")
    except Exception as exc:
        history.finish(invocation_id)
        raise RuntimeError(f"本批设置 {count} 次，扫荡结算未确认，实际次数需用新库存核对") from exc
    if end != SETTLED:
        history.finish(invocation_id, rejected=True)
        return end

    settled_at = now()
    plan = FixedRewardPlan(
        stage.override[CONFIG]["attach"]["acquisition_channel"], count, tuple(stage.rewards.items())
    )
    received = False
    try:
        received = save_fixed_rewards(
            plan,
            names,
            target.rewards,
            target.account,
            settings,
            target.device_scope,
            invocation_id=invocation_id,
            effective_at=started_at.isoformat(timespec="milliseconds"),
        )
    finally:
        history.finish(invocation_id, ended_at=settled_at, confirmed=received)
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
            f"{names[k]} {counts.get(k, '未知')}/{target}" for k, target in goal.targets.items()
        )
        logger.info(f"【库存保持】{goal.label}库存（当前/目标）：{items}")


def train(context, goals, stock, history, target, names, settings, cloud_baselines):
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
            if end not in (CLOSED, LOCKED, ENERGY, QUOTA):
                count = affordable_count(child, wanted)
                end = (
                    submit(child, stage, count, history, target, settings, names, cloud_baselines)
                    if count
                    else ENERGY
                )
                if end == SETTLED:
                    left -= count
                    for item, per_sweep in stage.rewards.items():
                        stock.counts[item] += per_sweep * count
                    updated = "、".join(f"{names[k]} {stock.counts[k]}" for k in stage.rewards)
                    progress(
                        context,
                        f"{batch_label}计划 {wanted} 次，实际结算 {count} 次，本轮已刷 {GROUP_LIMIT - left} 次。记账后库存：{updated}",
                    )
            terminal(context, HOME)
            if end == SETTLED:
                continue
            if end == LOCKED:
                logger.info(f"【库存保持】{batch_label}不可扫，重新选关")
                unavailable.add(stage.name)
                continue
            reason = {ENERGY: "体力不足，结束库存保持", QUOTA: "次数已用完", CLOSED: "未开放"}[end]
            progress(
                context,
                f"{goal.label}{reason}，本轮已刷 {GROUP_LIMIT - left} 次，还缺{missing}，按可扫关卡还需 {remaining_runs} 次",
            )
            if end == ENERGY:
                return
            break


def execute(context, config, root=REPO_ROOT):
    goals = load_goals(root, config)
    if not goals:
        logger.info("【库存保持】未勾选目标，本轮扫荡 0 次")
        return
    mode = config["stock_source"]
    if mode not in ("local_report", "yuanhub") or type(config["scan_if_missing"]) is not bool:
        raise ValueError("库存来源或背包识别配置无效")
    names = _item_names(root / "agent/items.json")
    wanted = {k: names[k] for goal in goals for k in (goal.targets or BOOK_XP)}
    directory = root / "data/inventory-maintenance"
    settings = read_upload_settings(context, resolve_connection=False)
    cloud = mode == "yuanhub"
    device = report_device_scope(context)
    scope = report_device_scope(context, settings) if settings.token else device
    if not device or not scope:
        raise RuntimeError("无法读取稳定的设备标识，不能核对先前的扫荡记录")
    with ExitStack() as locks:
        locks.enter_context(maintenance_lock(directory, "device:" + device))
        if settings.token:
            locks.enter_context(maintenance_lock(directory, "code:" + settings.connection_key))
        history = locks.enter_context(closing(SweepHistory(directory, device, settings)))
        account = history.cached_account() if settings.token and not cloud else None
        if settings.token and not account:
            try:
                account = get_bound_account(replace(settings, mode=AUTO_UPLOAD_MODE))
            except Exception as exc:
                progress(context, f"读取库存账号失败：{exc}")
        elif cloud and not settings.token:
            progress(context, TOKEN_REQUIRED_HINT)
        if account:
            locks.enter_context(
                maintenance_lock(directory, f"account:{settings.base_url}:{account.id}")
            )
            path = resolve_inventory_report_destination(
                None, bound_account_report_filename(account), settings.bound_directory(root)
            )
        elif not settings.token and settings.report_filename:
            path = resolve_inventory_report_destination(None, settings.report_filename, root)
        else:
            path = directory / "unassigned" / f"{scope}.txt"
        target = ReportTarget(path, account.id if account else None, scope)

        stock = Stock()
        source = "YuanHub 云库存" if cloud else "本地库存报告"
        try:
            if cloud and account:
                stock = cloud_stock(account.id, settings, wanted)
            elif not cloud:
                stock = local_stock(
                    root,
                    settings,
                    wanted,
                    target,
                    since=None if settings.token else history.local_since,
                )
        except HTTPError as exc:
            reason = "连接码缺少查看当前库存权限" if exc.code == 403 else f"HTTP {exc.code}"
            progress(context, f"读取 YuanHub 库存失败：{reason}")
        except Exception as exc:
            progress(context, f"读取库存失败：{exc}")
        if account:
            history.bind(account, stock.user_id)
        cloud_baselines = stock.baselines.copy() if cloud else {}
        original = stock.counts.copy()
        history.mask(stock, cloud=cloud)
        if missing := original.keys() - stock.counts.keys():
            logger.info(
                f"【库存保持】{'、'.join(names[k] for k in sorted(missing))}的旧读数无法覆盖待核对结算，需要更新盘点"
            )
        if config["scan_if_missing"] and any(g.gaps(stock.counts) is None for g in goals):
            try:
                scanned = scan_backpack(context, target, names)
                if account:
                    history.observe(scanned, original if cloud else {})
                source = (
                    f"本次养成背包盘点及{source}"
                    if stock.counts.keys() - scanned.counts.keys()
                    else "本次养成背包盘点"
                )
                stock.counts.update(scanned.counts)
            except Exception as exc:
                progress(context, f"背包盘点失败：{exc}")
            terminal(context, HOME)
        logger.info(f"【库存保持】库存来源：{source}")
        for goal in goals:
            log_inventory(goal, stock.counts, names)
        report_settings = replace(
            settings, mode=AUTO_UPLOAD_MODE if cloud and account else LOCAL_ONLY_MODE
        )
        train(context, goals, stock, history, target, names, report_settings, cloud_baselines)


@AgentServer.custom_action("InventoryMaintenance")
class InventoryMaintenance(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
        try:
            execute(context, context.get_node_data(ENTRY)["attach"])
            return CustomAction.RunResult(success=True)
        except Exception as exc:
            logger.exception(f"库存保持已停止：{exc}")
            return CustomAction.RunResult(success=False)
