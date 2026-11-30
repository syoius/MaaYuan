import time
import json
import difflib
from zhconv import convert
from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction
from utils import logger


DEFAULT_PRIORITY = ("短刀", "绣衣楼标记", "酒盏", "鸢羽", "竹叶")


@AgentServer.custom_action("HisRumorsPriority")
class HisRumorsPriority(CustomAction):
    def __init__(self):
        super().__init__()
        # Similarity threshold for text matching (0.0 - 1.0)
        self.similarity_threshold = 0.6

    @staticmethod
    def normalize_text(text) -> str:
        """
        统一文本到简体中文，便于 OCR 繁简混用时匹配。
        """
        return convert(str(text or "").strip(), "zh-cn")

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            # 兼容仍使用 custom_action_param 的旧配置，当前节点的 attach 优先。
            raw_param = argv.custom_action_param
            try:
                legacy_params = json.loads(raw_param) if isinstance(raw_param, str) else raw_param
            except json.JSONDecodeError:
                legacy_params = {}
            params = dict(legacy_params) if isinstance(legacy_params, dict) else {}

            node_data = context.get_node_data(argv.node_name) or {}
            attach = node_data.get("attach")
            if isinstance(attach, dict):
                params.update(attach)

            priority_enabled = str(params.get("enabled", True)).lower() != "false"
            priority_list = [
                self.normalize_text(params.get(f"priority_{index}"))
                for index in range(1, 6)
            ]
            priority_list = [item for item in priority_list if item]
            # 将未配置的默认项追加到末尾，以便仍能匹配这些选项。
            priority_list += [item for item in DEFAULT_PRIORITY if item not in priority_list]
            logger.info(f"传闻优先级列表: {priority_list}")

            # 等待 1.5 秒，确保游戏 UI 和文字已完全渲染
            time.sleep(1.5)

            # 截取屏幕
            img = context.tasker.controller.post_screencap().wait().get()
            if img is None:
                logger.error("HisRumorsPriority: 截图失败。")
                return False

            override_config = {
                "HisRumorsPriority_TempOCR": {
                    "recognition": {
                        "type": "OCR",
                        "param": {
                            "roi": [79, 515, 520, 51]
                        },
                    }
                }
            }
            
            # 运行动态生成的 OCR 任务
            ocr_result = context.run_recognition("HisRumorsPriority_TempOCR", img, override_config)
            
            if ocr_result is None:
                logger.error("HisRumorsPriority: 动态 OCR 运行失败，返回为 None。")
                return False

            # 兼容处理属性名称，防止拼写差异导致报错
            results = getattr(ocr_result, 'filtered_results', getattr(ocr_result, 'filterd_results', None))

            if not results:
                logger.warning("HisRumorsPriority: OCR 运行成功，但屏幕上未检测到任何文字。")
                return False

            # 不启用优先级时，直接点击最左侧选项
            if not priority_enabled:
                leftmost = min(results, key=lambda r: r.box[0])
                x, y, w, h = leftmost.box
                context.tasker.controller.post_click(x + w // 2, y + h // 2).wait()
                logger.info(f"未启用优先级，点击最左侧选项: '{leftmost.text}' at ({x}, {y})")
                return True

            # 4. 筛选并匹配选项
            visible_options = []
            for res in results:
                raw_text = str(res.text or "").strip()
                if not raw_text:
                    continue
                text = self.normalize_text(raw_text)
                
                # 精确或模糊匹配优先级列表
                match_index = self.find_priority_index(text, priority_list)
                if match_index != -1:
                    visible_options.append({
                        "raw_text": raw_text,
                        "text": text,
                        "box": res.box,
                        "priority": match_index
                    })
                    logger.info(
                        f"模糊匹配成功: 原文 '{raw_text}' / 归一化 '{text}' -> 优先级 {match_index} ({priority_list[match_index]})"
                    )

            if not visible_options:
                # 优先级选项未在屏幕上，回退点击最左侧选项
                leftmost = min(results, key=lambda r: r.box[0])
                x, y, w, h = leftmost.box
                context.tasker.controller.post_click(x + w // 2, y + h // 2).wait()
                logger.info(f"优先级选项本轮未出现，回退点击最左侧选项: '{leftmost.text}'")
                return True

            # 5. 选择最优选项 (Index 越小优先级越高)
            visible_options.sort(key=lambda x: x["priority"])
            best_option = visible_options[0]

            logger.info(f"点击选项 '{best_option['text']}' (优先级 {best_option['priority']})")

            # 6. 点击选项
            x, y, w, h = best_option["box"]
            cx = x + w // 2
            cy = y + h // 2
            
            context.tasker.controller.post_click(cx, cy).wait()
            
            return True

        except Exception as e:
            logger.error(f"HisRumorsPriority 发生错误: {e}")
            return False

    def find_priority_index(self, text, priority_list):
        """
        查找匹配文本的优先级索引。如果未找到则返回 -1。
        """
        text = self.normalize_text(text)
        # 1. 精确或子串匹配
        for idx, p_text in enumerate(priority_list):
            p_text = self.normalize_text(p_text)
            if p_text in text or text in p_text:
                return idx
        
        # 2. 模糊匹配
        for idx, p_text in enumerate(priority_list):
            p_text = self.normalize_text(p_text)
            ratio = difflib.SequenceMatcher(None, p_text, text).ratio()
            if ratio >= self.similarity_threshold:
                return idx
                
        return -1
