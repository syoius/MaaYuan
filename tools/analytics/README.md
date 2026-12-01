# 角色物品与数量识别使用说明

本文说明如何准备 `*-bag.png` 模板、生成 `.npz` 索引，以及在 Maa Pipeline 中调用 `AgentItemRecognition` 批量识别密探、道具和数量。

所有命令均假定当前目录为项目根目录 `.\MaaY`。

## 新增心纸图片：一键更新两个索引

将新增的独立心纸图标放入 `tools/analytics/xinzhi-update/`，然后运行：

```powershell
python tools\analytics\update_xinzhi_indexes.py
```

脚本每批从 https://api-hub.maayuan.com/open-api/operator/catalog 获取角色资料，按角色名、`name_en`、`alt_name` 或完整 ID 匹配文件名。例如 `陈琳.png`、`char_130_chenlin.png` 均可；同名角色请使用 ID。文件名匹配和两个索引构建共用本次获取的数据，不再依赖或修改本地 `agent/operators.json`。新角色需已登记在接口中；接口请求失败或资料无效时停止处理，保留原图和现有索引。

- 支持 PNG、JPG/JPEG、BMP、WebP。输入应为独立正方形心纸图标，或已裁好的 `70×58` 模板；文件名可带 `-bag` 后缀。全屏背包截图请使用下文的提取工具。
- 正方形图标复用 `crop_bag_icons.py` 的规则：缩放至 `108×108`，裁取 `[18,20,70,58]`，存为 `bag-templates/<角色ID>-bag.png`。
- 保留已有密探和派遣道具，重建 `agent/bag-agent-index.npz`（1.00 比例）和 `agent/dispatch-reward-index.npz`（比例与道具遵循派遣清单）。两个索引均通过 Top-1 自检及回读校验后才写入正式文件。
- 原图按批次保存在 `tools/analytics/xinzhi-archive/<时间戳>-<批次ID>/originals/`，同目录的 `report.json` 记录角色映射、原图 SHA-256、自检结果和处理状态；`previous/` 保留更新前的索引及被替换的模板。
- 更新和归档成功后，仅移除本批次已处理的原图，保留空的 `xinzhi-update/` 目录。空目录再次运行会直接退出。处理中新增的文件留到下一次处理。
- 无法匹配的名字、重复角色、无效图片、子目录或非图片文件会导致本批次停止，输入文件保留。构建或归档失败时不更新正式索引；写入失败时尝试回滚，原文件备份仍在归档目录中。

可先完整预演；已有模板内容不同时，需要显式允许替换：

```powershell
python tools\analytics\update_xinzhi_indexes.py --dry-run
python tools\analytics\update_xinzhi_indexes.py --overwrite
```

`--input`、`--archive` 可指定其他待处理和归档目录；默认路径根据脚本位置定位，不依赖运行时所在目录。脚本禁止并发更新；若进程被强制终止，确认进程已停止后，可删除 `tools/analytics/.xinzhi-update.lock` 再重试。

## 派遣索引极简更新 SOP

1. 新密探模板放入 `tools/analytics/bag-templates/`，文件名必须为 `<operators.json 中的 id>-bag.png`，尺寸 `70×58`。
2. 派遣需要关注的道具在 `tools/analytics/dispatch-reward-index.json` 的 `item_ids` 中维护；图片路径和中文名继续以 `agent/items.json` 为准，不复制模板。
3. 在项目根目录运行：

```powershell
python tools\analytics\build_dispatch_reward_index.py
```

命令显示三个比例均为 `Top-1 条目数/条目数` 即完成。发布文件是 `agent/dispatch-reward-index.npz`；运行时不需要打包源 PNG 或两个 JSON。当前索引包含全部寿春密探，以及白金币、茱萸、鸡炙、麻籽、蛇肉。

## 文件说明

- `extract_bag_portraits.py`：从全屏背包截图中定位名称包含“心纸”的条目，并裁出 `70×58` 角色模板。
- `extract_bag_items.py`：按截图顺序提取普通道具模板，遇到第一个“心纸”时停止。
- `crop_bag_icons.py`：将独立的圆形角色图标（解包素材）转换成统一的 `70×58` 模板。
- `update_xinzhi_indexes.py`：从 `xinzhi-update/` 一键导入新增心纸图标，更新背包与派遣索引后归档原图。
- `build_shouchun_agent_index.py`：从模板生成运行时使用的压缩 NPZ 索引。
- `build_dispatch_reward_index.py`：按 `dispatch-reward-index.json` 一键生成派遣密探/道具混合索引。
- `build_bag_item_index.py`：根据 `agent/items.json` 递归校验并生成普通道具索引。
- `build_agent_item_digit_index.py`：从已确认截图生成轻量的 `0–9` 数字字形索引。
- `bag-templates/`：以 `operator id` 命名的密探 `*-bag.png` 原模板。
- `../../agent/custom/reco/agent_item.py`：运行时 Custom Recognition。
- `../../assets/resource/base/pipeline/shouchun_reward.json`：single 和 batch 调用示例。

## 环境与依赖

先安装项目已有依赖：

```powershell
python -m pip install -r requirements.txt
```

这些脚本和识别器只使用项目已有的 `maafw`、`opencv-python` 和 NumPy，不需要新增第三方库。NumPy 会随 OpenCV 安装。

模板提取 OCR 默认使用项目配置的 `ppocr_v6/small`。角色物品的运行时数量识别默认使用数字字形索引，不调用 OCR；`ppocr_v6/small` 仅用于模板提取和可选的旧 OCR 模式。源码模型位于：

```text
assets/MaaCommonAssets/OCR/ppocr_v6/small
```

发布后的默认模型位于：

```text
resource/base/model/ocr/
```

## 一、从全屏背包截图提取模板

脚本只保留 OCR 文本中含“心纸”（同时兼容“心紙”）的条目。未包含该标记的物品、被遮挡的不完整条目和无法映射到 `operators.json` 的条目不会作为有效模板写入。

处理指定截图：

```powershell
python tools\analytics\extract_bag_portraits.py `
  tools\analytics\bag-template-1.png `
  tools\analytics\bag-template-2.png `
  -o tools\analytics\bag-templates-new `
  --debug
```

处理 glob 或整个目录：

```powershell
python tools\analytics\extract_bag_portraits.py `
  "tools\analytics\bag-template-*.png" `
  -o tools\analytics\bag-templates-new `
  --overwrite `
  --debug
```

常用参数：

- `-o/--output`：输出目录，必填。
- `--overwrite`：允许覆盖已有同名模板。
- `--recursive`：输入目录时递归扫描。
- `--debug`：在输出目录的 `debug/` 下保存带 OCR 框和裁切框的图片。
- `--model`：覆盖离线 OCR 模型目录。
- `--ocr-threshold`：调整名称 OCR 的最低置信度。
- `--safe-top`、`--safe-bottom`：调整用于排除顶部或底部遮挡条目的安全范围。

输出内容包括：

- `<operator_id>-bag.png`：统一的 `70×58` BGR 模板。
- `bag-extraction-report.json`、`bag-extraction-report.csv`：每个候选的识别、映射和裁切状态。
- `missing-operators.csv`：`operators.json` 中尚未获得模板的角色。

建议先查看调试图和报告，再将确认无误的模板合并到 `tools/analytics/bag-templates/`。

### 提取“心纸”之前的普通道具

`extract_bag_items.py` 使用 OCR 原文命名道具模板，按文件名自然顺序、从上到下、从左到右处理；遇到第一个含“心纸”或“心紙”的名称时，不导出该项并停止处理后续内容：

```powershell
python tools\analytics\extract_bag_items.py `
  "tools\analytics\bag-items-sample-*.png" `
  -o tools\analytics\bag-items-extracted `
  --debug
```

默认每张截图只接受顶部四个完整的四列行，以避开底部装饰截断的第五行。第 1–3 张截图底部项目会在下一张顶部完整出现，因此不会遗漏或重复；当前四张样例会导出 51 个模板，并在 `bag-items-sample-4.png` 第一行第四列的“心纸【司马徽】”处停止。

输出文件默认为 `<OCR名称>-bag.png`，尺寸为 `70×58`。传入 `--output-suffix ""` 可改为 `<OCR名称>.png`。`bag-items-extraction-report.json` 和 `.csv` 会记录 OCR 原文、置信度、来源、行列及裁切框；使用 `--debug` 时还会生成定位图。运行后应先人工检查 OCR 文件名，尤其是生僻道具名。

相关参数：

- `--max-full-rows`：每张截图接受的完整行数，默认 `4`。
- `--label-to-crop-top`：名称框顶边到模板顶边的距离，默认 `96`。
- `--crop-width`、`--crop-height`：模板尺寸，默认 `70×58`。
- `--ocr-threshold`、`--model`：OCR 阈值和模型目录。
- `--overwrite`：允许覆盖运行前已有的同名文件；同一次运行内的重名仍会自动添加 `-2`、`-3`。

## 二、转换独立角色图标

如果输入是独立圆形图标（解包素材），而不是全屏背包截图，可以使用：

```powershell
python tools\analytics\crop_bag_icons.py `
  tools\analytics\standalone-icons `
  -o tools\analytics\bag-templates-new `
  --recursive
```

输出仍为 `<原文件名>-bag.png`，并生成 `crop-bag-icons-report.json`。合并前请确认文件名中的角色名能映射到 `agent/operators.json`。

## 三、生成 NPZ 索引

### 派遣奖励界面：统一混合索引（推荐）

寿春、洛阳和快速派遣奖励使用同一个 `agent/dispatch-reward-index.npz`。索引包含 `bag-templates/` 中全部密探和清单中需要记录的道具；普通寿春画面自然只会命中密探，普通洛阳画面自然只会命中目标道具，快速派遣可以在一次扫描中同时命中两类对象，不需要由调用方切换模式：

```powershell
python tools\analytics\build_dispatch_reward_index.py
```

源清单是 `tools/analytics/dispatch-reward-index.json`。密探模板统一从 `bag-templates/` 读取；道具清单只保存稳定 ID，图片路径和中文名从 `agent/items.json` 读取。默认生成 `0.89/0.90/0.91` 三个比例。

### 寿春派遣奖励界面：0.9 比例

默认命令生成 `0.89/0.90/0.91` 三组模板，并写入 `agent/shouchun-agent-index.npz`：

```powershell
python tools\analytics\build_shouchun_agent_index.py
```

三组相邻比例用于容忍寿春派遣奖励界面的轻微缩放差异。

### 原始背包界面：1.0 比例

`*-bag.png` 本身就是从背包界面原尺寸截取的，因此只需要一组 `1.00` 模板：

```powershell
python tools\analytics\build_shouchun_agent_index.py `
  --scales 1.0 `
  --output agent\bag-agent-index.npz
```

生成的索引只包含 `templates_100`，比三比例索引更小，匹配时也只执行一次完整模板验证。

### 普通道具索引与 items.json

普通道具使用 `agent/items.json` 维护稳定的拼音 ID、中文名、分类和模板路径。运行时所需信息会直接写入 NPZ，因此发布识别不需要再次读取 JSON；JSON 用于生成期校验和后续维护：

```powershell
python tools\analytics\build_bag_item_index.py
```

默认递归扫描 `tools/analytics/bag-items/` 和 `tools/analytics/bag-items-more/`，并输出 `agent/bag-item-index.npz`。所有递归发现的 `*-bag.png` 必须在 `items.json` 中恰好登记一次，文件名必须为 `<拼音-id>-bag.png`；有遗漏、重复、中文文件名、尺寸不是 `70×58` 或 ID 与文件名不一致时会直接报错。

符传和天机符传的原始提取图保留在 `bag-items-extracted/`；索引使用它们在 `bag-items/招募道具/` 下的副本，分别命名为 `fuchuan-bag.png` 和 `tianjifuchuan-bag.png`。

`items.json` 中的 `refine_groups` 会随索引写入。当前六种金锁共用 `element-jinsuo` 复核组：第一次完整匹配命中任一金锁后，识别器自动扩展六个候选，并对模板右下角 `[43,29,27,29]` 做彩色 NCC 复核。该组最低分为 `0.87`、最小分差为 `0.018`；这能覆盖真实背包截图中怀阴金锁 `0.8950` 和天风金锁 `0.8729 / 0.0227` 的复核结果。

背包数量扫描（`bag_consensus`）对怀阴金锁、阳明金锁、天风金锁、火源金锁、水心金锁、载地金锁，以及列表识别为陈纪、张仲景的心纸强制点击详情，核对名称和拥有数量；列表高置信度或多帧一致均不能替代详情确认。两位密探心纸的详情名称必须与列表识别身份一致，不一致时不记录。同次扫描同一格已确认且无数量冲突时可复用详情结果。详情失败且后续仍未取得有效详情证据，或达到每次扫描 60 次详情上限时，跳过该格并保留原库存数量，不采用列表投票覆盖。

背包扫描在滑动完成后按 `swipe_wait_ms` 等待（默认 700ms），再结合多个格子的身份、外观和整页位移建立前后对应关系，允许局部漏检、圆心抖动和边缘缺格。对应失败先重新截图，再尝试一次反向一行的回滚，恢复后改为向前一行；最多四次对页尝试，超过8秒后不再新增操作。恢复失败或达到页数上限时只保存此前已确认条目，不补缺项的零；同一物品重复且数量一致时去重，数量冲突时保留旧库存。完整覆盖且身份全部确认后仍可处理真正不存在的物品。截图、滑动失败、页面异常、详情无法关闭或用户停止仍停止提交。

六种金锁在每次点击前都重新截图，利用整页对应关系找到原格子，不沿用旧圆心的半图标距离限制；周边证据不足时，已明确的单一图标身份仍可帮助重新定位。具体元素识别失败但已对应格子外观一致时也可尝试详情，不降低全局模板阈值。详情名称必须唯一对应六种金锁之一，最终身份和数量均以详情为准。定位最多尝试三次，超过6秒后不再新增尝试；后续重叠页取得的有效详情可以修复先前定位失败。名称不明、最终定位失败或数量冲突时保留原库存。

同一页的详情候选先合并识别成功和未确认两类格子，再按行、列从上到下、从左到右处理；不需要详情或已核对的格子仍跳过。点击日志附一基行列号 `cell=R…C…`，重叠页补扫仍以该页位置排序。上传的背包页诊断增加格子边框、行列号、已确认/待确认/非本分区状态、候选名称和分数；模板分数与元素复核分数分别标明，不作为概率。详情处理结束后刷新本页标注，最终跨页冲突以诊断读数和日志为准。标注只生成诊断副本，继续沿用现有裁剪区域、图片配额和诊断开关。

列表数量的两路 OCR 必须一致；只要数字模板给出的数量与 OCR 不同（包括 2/27、1/11 这类位数不同的冲突），就转入详情核数。详情名称与数量校验通过后，优先采用详情数量，不要求它与列表读数一致。

用户日志显示当前录入分类（背包物品、养成材料、密探心纸）、正在核对的物品、核对成功的“物品名 × 数量”，以及分类识别结束的种类数和同步结果。投票读数、一致性、逐页技术统计及可疑读数只写入本地调试日志。扫描结束后仍无法确认数量的物品，用户日志统一提示“已跳过并保留原库存”；诊断上报和最终库存上报不受影响。

### 自定义输入与输出

```powershell
python tools\analytics\build_shouchun_agent_index.py `
  --templates tools\analytics\bag-templates `
  --operators agent\operators.json `
  --scales 1.0 `
  --feature-scale 1.0 `
  --output agent\bag-agent-index.npz
```

说明：

- `--scales` 接受一个或多个比例，最多保留两位小数。
- `--feature-scale` 必须是 `--scales` 中的某一项；省略时取中间项。
- 模板必须统一为 `70×58`，文件名必须以 `-bag.png` 结尾。
- 每个密探模板文件名必须是 `operators.json` 中的完整 `operator id`。
- 生成结束时会进行 Top-1 自检；不是全部通过时脚本会报错退出。

发布时将索引放在发布目录的 `agent/` 下。项目的安装脚本会复制整个 `agent` 目录。

## 四、在 Pipeline 中调用识别器

### 自适应布局模式（推荐）

当物品起始高度、行距或行数会变化时，使用 `layout_mode: "auto"`。识别器会在 ROI 内检测圆形物品底板，自动聚类成行并按从左到右、从上到下识别，不需要传入 `grid`：

```json
{
  "recognition": {
    "type": "Custom",
    "param": {
      "custom_recognition": "AgentItemRecognition",
      "custom_recognition_param": {
        "index_path": "agent/dispatch-reward-index.npz",
        "layout_mode": "auto",
        "roi": [33, 400, 655, 650],
        "top_k": 5,
        "count_box": [-40, 16, 110, 50],
        "count_binary_threshold": 155,
        "count_min_roi_bottom_distance": 70
      }
    }
  }
}
```

自动模式下，ROI 只负责排除标题、基础奖励和其他圆形 UI，不再负责计算格子中心。`grid` 可以省略；也可以传列数（例如 `4`）或 `[列数, 行数]` 作为期望上限。检测结果超过该上限时会拒绝本次布局，便于发现 ROI 混入了其他圆形控件。

圆形半径默认根据所加载索引的模板比例推断。其他尺寸的界面可以用 `auto_circle_radius: [最小半径, 最大半径]` 覆盖默认范围。

自动模式默认使用 `top_k: 20`、`feature_y_offsets: [-4, 0, 4]` 和稍宽的局部模板搜索框，以吸收圆检测约数个像素的误差；参数显式传入时以传入值为准。寿春/派遣可以显式使用 `top_k: 5` 降低开销。

### 可滚动列表的分页识别 Action

当奖励列表需要滑动才能看全时，使用 `PagedItemRecognition` Custom Action。它会在内部重复执行自动布局识别、滑动列表、对齐相邻页面的重叠行，并在确认到达底部后生成一次去重后的库存交换记录：

```json
{
  "派遣奖励分页记录": {
    "action": {
      "type": "Custom",
      "param": {
        "custom_action": "PagedItemRecognition",
        "custom_action_param": {
          "index_path": "agent/dispatch-reward-index.npz",
          "layout_mode": "auto",
          "roi": [33, 400, 655, 650],
          "top_k": 5,
          "count_box": [-40, 16, 110, 50],
          "count_binary_threshold": 155,
          "count_min_roi_bottom_distance": 70,
          "acquisition_channel": "派遣",
          "record_type": "reward_delta"
        }
      }
    }
  }
}
```

不要在这个节点的 `recognition` 中再次配置 `AgentItemRecognition`；分页 Action 会直接调用相同的底层识别函数，并且只在整个列表扫描完成后生成一次记录。

分页参数：

- `acquisition_channel`：正式分页记录必填的获取渠道。推荐使用稳定值 `背包`、`据点情报`、`派遣`。
- `entity_type_filter`：可选值 `agent` 或 `item`，只保留并保存/上报指定类型；省略、`null` 或空字符串时不过滤。过滤不影响完整页面的圆形布局、滑动和重叠判断。
- `record_type`：`reward_delta`（默认，奖励增量）或 `stock_snapshot`（背包绝对库存）。
- `stamina_cost_roi`：派遣结算消耗体力数字的固定区域，默认 `[510, 375, 50, 48]`。仅当 `record_type` 为 `reward_delta` 且 `acquisition_channel` 包含“派遣”时读取；识别失败会停止本条记录，不会填 `0`。
- `stamina_cost_ocr_model`、`stamina_cost_ocr_threshold`、`stamina_cost_ocr_scale`：派遣体力 OCR 参数；阈值和缩放默认分别为 `0.45`、`4`。
- `snapshot_scope`：`stock_snapshot` 必填，取 `full` 或 `listed`；奖励记录不得设置。只有从首行开始并确认完整覆盖该类型背包时才能使用 `full`。
- `snapshot_list`：背包分区库存预设，可选 `tab1`、`tab3-1`、`tab3-2`。设置后自动使用 `stock_snapshot + listed`，并自动限定对象类型，无需再传 `record_type`、`snapshot_scope` 或 `entity_type_filter`。Action 只记录预设范围内实际识别到的对象，未识别对象省略并保留 Hub 原库存；游戏中用光后不显示的物品不会自动归零。没有可上报条目时跳过报告和上传，继续后续流程。
- `inventory_report_path`：用户库存报告路径，默认是项目根目录的 `DailyRewards.txt`；相对路径从项目根目录解析，且必须是 `.txt`。
- `swipe`：可选的 `[x1, y1, x2, y2, duration_ms]`。省略时每页会根据自动布局结果动态计算：X 取最靠近 ROI 中央的两列间隙，Y 从末行中心向上滑动，避免手势起止点落在物品上。只有一行时，Y 才回退到 ROI 高度的 `82% → 37%`。
- `swipe_rows`：自动滑动时前进的行数，可使用小数；省略时从末行中心滑到首行中心。背包长列表推荐 `2`，会按当前页检测到的中位行距计算位移并保留充分重叠。显式设置 `swipe` 时本参数不生效。
- `swipe_duration`：省略 `swipe` 时或 `swipe` 只有四项时使用，默认 `500 ms`。
- `swipe_wait_ms`：滑动后的界面稳定等待，默认 `700 ms`。
- `max_pages`：最多截图页数，默认 `10`。达到上限但仍未确认底部时 Action 失败且不写入不完整报告。
- `overlap_threshold`：相邻页面逐行图像相似度阈值，默认 `0.90`。至少两个同列稳定 ID 一致时会将该行作为滚动偏移锚点，并允许同一重叠区内相邻的底部残缺行不单独通过；只有一个同列 ID 时还要求图像分数至多比本阈值低 `0.05`。没有稳定 ID 证据时仍严格使用本阈值。
- `stop_on_target_boundary`：默认 `false`，只能与 `snapshot_list` 一起使用。启用后，Action 至少发现过一个预设目标，并在当前页最后一个目标行之后发现一整行完整格子都不属于该预设时，会在当前位置结束而不再滑动。单个范围外道具、同一行中的空缺，或后续行重新出现预设目标都不会触发。

#### 本地保存与自动上报

正式分页模式从当前任务上下文的 `在线上传认证.attach` 读取运行时 override 后的配置：

```json
{
  "在线上传认证": {
    "attach": {
      "mode": "仅保存到本地",
      "token": "",
      "inventory_report_filename": "",
      "base_url": "https://api-hub.maayuan.com"
    }
  }
}
```

- `mode: "仅保存到本地"`：不访问网络；奖励记录默认追加 `DailyRewards.txt`，背包库存快照按节点配置追加 `StockReport.txt`。记录不预先绑定账号，补传时由用户明确选择目标账号。
- `mode: "自动上报"`：要求一个已经绑定库存子账号的新版 `token`，无需再填写账号 ID 或名称。Action 在正式扫描前携带 Token 请求 `GET /open-api/inventory/account`，把响应的 `data.id` 写入每条 v2 record，再请求 `POST /open-api/inventory/import`。
- `inventory_report_filename`：界面“保存到指定文件”通过与 Token 相同的 `在线上传认证.attach` 传入。例如 `大号`：奖励记录保存为 `DailyRewards-大号.txt`，带 `snapshot_list` 的本地背包扫描保存为 `StockReport-大号.txt`。不得包含 Windows 文件名非法字符；设置后优先于 Action 的 `inventory_report_path`。
- `base_url`：可选，默认是 `https://api-hub.maayuan.com`。本地后端联调时 override 为 `http://127.0.0.1:8080`。

绑定账号结果按 `(base_url, token)` 缓存在当前进程内；配置切换到另一个 Token 或服务地址时会重新查询。日志、TXT 和错误信息都不会输出完整 Token。Token 被删除或绑定账号被删除后，接口会返回 401/404，客户端只提示用户更新配置，不会调用 JWT 管理接口自动注册或签发 Token。

自动上报的本地记录按 Token 绑定账号分别保存，文件名为 `DailyRewards-<账号名称>-<account_id>.txt`。账号名称中的 Windows 非法字符会自动替换为 `_`，ID 始终保留以避免改名或清理后的名称发生混淆。Token 或服务地址变化并查询到另一个账号后，后续记录会自动切换到对应文件。

仅保存到本地时可以开启“保存到指定文件”。界面只要求填写用于区分账号的文件名部分：奖励识别入口共同写入 `DailyRewards-<文件名>.txt`，带 `snapshot_list` 的背包扫描共同写入 `StockReport-<文件名>.txt`；未开启时分别使用各节点的默认报告路径。

自动上报成功或失败都会保留同一份 TXT，且 token 永远不会写入文件。Token 绑定账号预查询失败时会输出 warning，并降级使用 Action 自身的本地报告路径继续扫描；扫描完成后仍会尝试上传，因此无效 Token、账号接口或网络故障不会阻止生成可手动补传的报告。上报完成后会根据 `record_id` 将原区块的 `上报状态：等待自动上报` 原位重写为最终状态，不再向文件末尾追加“上报状态更新”行。上传失败会输出 warning，但已经完整识别的 Action 仍返回成功，避免流水线重新扫描并生成另一个奖励记录；可以稍后用 TXT 手动补传。派遣记录会把首次识别的体力同时保存在正文和 TXT 引用中，网络重试直接复用首次序列化的正文。HTTP 409、422 等客户端错误不会重试，失败日志会包含 `record_id`、渠道、体力和响应错误。TXT 写入本身失败时，Action 返回失败且不会上传。

`DailyRewards.txt` 使用 UTF-8 BOM 并以易读形式列出时间、账号、中文名称、数量和渠道。新记录的每个区块还包含一行以 `#@MaaYInventoryRefV2 ` 开头的紧凑补充 JSON；在线上报直接发送完整 v2 `myshare-inventory-exchange` 文档，手动补传则由转换服务结合中文区块重构。自动上传和手动补传使用相同 `(account_id, record_id)`，后端会按幂等规则避免重复累加。已有的 v1 TXT 区块保持原样，补传时必须由用户明确选择目标账号后转换。

自动上报产生的紧凑补充格式为 `{"a":"acc_01J...","r":["record_id", ...],"s":"listed","c":30}`。`a` 来自 Token 绑定账号接口；本地仅保存的区块省略 `a`。`r` 中的记录顺序对应上方“密探/道具”区块；`s` 只在库存快照中出现，值为 `full` 或 `listed`；`c` 只在派遣奖励中出现，保存该区块每条 record 共用的 `stamina_cost`。转换服务从中文区块读取其他业务字段，把已有 `a` 或用户补传时选择的目标账号写入每条 record 的 `account_id`。自动上报和补传均可省略顶层 `accounts`。

正式库存记录要求 `recognize_count: true` 和 `count_required: true`。奖励界面中同一对象出现多次会在上传前合并数量；库存快照中出现重复对象会判定为无效快照。

使用混合派遣索引时，同一次扫描可以同时产生密探和道具结果。Action 会把它们拆成同一交换文档内的 `agent`、`item` 两条 record，一次保存并一次上报；TXT 中则在同一个时间/渠道区块下分列“密探”和“道具”。

TXT 中已识别项目按游戏画面的全局行、列顺序排列。混合结果仍按协议分成密探和道具区块，区块顺序取决于哪种类型先在画面中出现，各区块内部保持截图顺序。`snapshot_list` 中未识别到的项目不追加到报告，本次不覆盖其库存。

#### 本地图片调试模式

传入 `debug_image_path` 后，Action 不再从控制器截图或滑动，而是只识别指定的一张本地图片并立即写入报告。相对路径从项目根目录解析；图片应为与运行时相同尺寸的完整截图，因此 `roi` 仍使用原始屏幕坐标：

```json
{
  "custom_action": "PagedItemRecognition",
  "custom_action_param": {
    "debug_image_path": "tools/analytics/dispatch-reward-sample-1.png",
    "index_path": "agent/dispatch-reward-index.npz",
    "record_path": "PagedItemDebugReport.csv",
    "layout_mode": "auto",
    "roi": [33, 400, 655, 650],
    "top_k": 5,
    "count_box": [-40, 16, 110, 50],
    "count_binary_threshold": 155,
    "count_min_roi_bottom_distance": 70,
    "acquisition_channel": "派遣"
  }
}
```

调试模式不要求通过重复页面确认列表底部，忽略 `max_pages`、`swipe`、`swipe_rows`、`swipe_duration`、`swipe_wait_ms` 和 `overlap_threshold`，报告中的 `mode` 为 `debug_image`。它只使用 `record_path` 写入原有诊断报告，不读取在线认证节点，也不会生成库存交换记录或上传。

去重依据是“上一页末尾行与下一页开头行的实际物品图像”，不是简单的 `item_id + count`。因此同一角色在不同物理行真实重复出现时会保留，而滑动造成的同一格重复展示只写一次。再次滑动后整页内容不再变化时，Action 判定到达列表底部。报告中的 `mode` 为 `paged`，`row` 和 `slot` 是去重后的全局位置。Action 完成时列表会停留在底部。

### 固定 Batch 模式

```json
{
  "recognition": {
    "type": "Custom",
    "param": {
      "custom_recognition": "AgentItemRecognition",
      "custom_recognition_param": {
        "index_path": "agent/shouchun-agent-index.npz",
        "roi": [33, 816, 655, 112],
        "grid": [5, 1],
        "top_k": 5,
        "match_threshold": 0.9,
        "recognize_count": true
      }
    }
  }
}
```

固定模式是默认模式。`grid` 的格式为 `[列数, 行数]`，ROI 会被等分成对应网格，识别顺序为从左到右、从上到下。它适用于起始位置和行距都稳定的布局。

### Single 模式

```json
{
  "recognition": {
    "type": "Custom",
    "param": {
      "custom_recognition": "AgentItemRecognition",
      "custom_recognition_param": {
        "roi": [33, 816, 131, 112],
        "grid": 1,
        "recognize_count": true
      }
    }
  }
}
```

### 背包 1.0 索引

在当前 `debug` 背包截图上，可直接使用下面这组统一参数。纵向搜索偏移用来兼容滚动位置约 12 px 的变化：

```json
{
  "index_path": "agent/bag-agent-index.npz",
  "roi": [34, 245, 672, 940],
  "grid": [4, 5],
  "feature_y_offsets": [-2, 0, 2, 4, 6, 8, 10, 12],
  "match_search_box": [-41, -43, 82, 90],
  "recognize_count": true,
  "count_required": true,
  "count_mode": "digit_template",
  "count_max_digits": 6,
  "count_min_roi_bottom_distance": 150
}
```

### 数量字形索引

寿春和背包共用同一个 `0–9` 字形索引：

```powershell
python tools\analytics\build_agent_item_digit_index.py
```

默认输出为 `agent/agent-item-digit-index.npz`。运行时逐位分割和匹配数字，因此两位、三位或上万的数量使用同一套字形；只需通过 `count_max_digits` 设置允许的最大位数。构建样本包含背包软边缘的 `7`，用于区分 `1/7`，以及派遣白金币 `40`、背包浊酒 `600` 的生产截图，用于区分近似的 `0/6`；运行时若数量徽标左侧产生一个宽且低置信的前导噪声块，只会在其后至少有三位完整高置信数字时将其排除，不会静默丢弃普通的低置信首位。

## 五、识别参数

路径参数：

- `index_path`：NPZ 路径；也兼容 `npz_path` 和旧拼写 `npx_path`。
- `record_path`：Custom Recognition 和分页本地图片调试模式的诊断报告路径；也兼容 `output_path`。正式分页库存记录改用 `inventory_report_path`。
- 相对路径均从项目根目录解析。
- 默认索引为 `agent/shouchun-agent-index.npz`。
- 默认报告为项目根目录下的 `AgentItemReport.csv`。
- 报告路径没有扩展名时自动补 `.csv`。
- `.csv` 使用带表头的追加写入；`.txt` 和 `.jsonl` 使用每行一个 JSON 对象的追加写入。

匹配参数：

- `roi`：必填，格式为 `[x, y, width, height]`。
- `layout_mode`：`fixed`（默认）或 `auto`。`auto` 根据圆形物品底板定位实际中心。
- `grid`：固定模式下为 `1` 或 `[列数, 行数]`；自动模式下可省略，也可为列数或 `[列数, 行数]` 的期望上限。
- `auto_circle_radius`：自动模式的 `[最小半径, 最大半径]`；默认根据 NPZ 模板比例推断。
- `auto_circle_threshold`：圆检测累加阈值，默认 `35`；越高越严格。
- `auto_circle_min_distance`：两个圆心的最小距离；默认是推断最小半径的 `1.7` 倍。
- `auto_row_tolerance`、`auto_column_tolerance`：自动行列聚类容差；通常无需设置。
- `top_k`：粗筛后进行完整模板验证的候选数；固定模式默认 `5`，自动模式默认 `20`。
- `coarse_threshold`：粗筛最低分，默认 `0.0`。
- `match_threshold`：完整模板匹配最低分，默认 `0.90`。
- `match_low_threshold`：可选的完整模板放宽阈值；未设置时保持原有单阈值判定。设置后，分数位于该值与 `match_threshold` 之间的候选还必须满足 `match_min_margin`。
- `match_min_margin`：启用 `match_low_threshold` 时，完整模板第一名相对第二名的最小分差，默认 `0.08`。
- `recognize_count`：是否识别数量，默认 `true`。
- `count_required`：数量失败时是否整格无效，默认 `true`。
- `count_mode`：默认 `digit_template`；可设为 `ocr` 使用旧 OCR 路径。
- `digit_index_path`：默认 `agent/agent-item-digit-index.npz`。
- `count_max_digits`：允许的最大位数，默认 `6`；寿春建议 `2`。
- `count_digit_threshold`：单个数字最低匹配分，默认 `0.45`。
- `count_binary_threshold`：亮色数字分割阈值，默认从数字索引读取，当前为 `170`。
- `count_binary_fallback_thresholds`：模板模式始终探测的备用阈值，默认 `[170, 175]`。共享识别器仍保留多位成功的主结果；背包分页会汇总 `count_readings` 重新选值并记录分歧诊断。
- `count_fallback_min_score`：备用结果覆盖已成功的单数字结果时，每位数字最低分，默认 `0.78`；备用结果还必须包含更多位数。
- `count_badge_threshold`：灰色数量徽标阈值，默认从数字索引读取，当前为 `190`。
- `count_min_value`：允许的最小数量，默认 `1`。
- `count_min_roi_bottom_distance`：角色实际中心到 ROI 底边的最小安全距离；默认 `0`（关闭）。距离不足时整格以 `count-too-close-to-roi-bottom` 排除。
- `feature_y_offsets`：粗筛框需要检查的纵向偏移数组；滚动背包建议使用下文参数。
- `enable_refine`：是否启用索引内定义的条件复核组，默认 `true`。
- `refine_threshold`、`refine_min_margin`：覆盖索引内的复核最低分和第一/第二名最小分差。
- `count_ocr_model`、`count_ocr_threshold`、`count_ocr_scale`：仅在 `count_mode: "ocr"` 时使用。

头像粗筛框和搜索框相对于网格单元中心：

```json
{
  "feature_box": [-24, -27, 48, 44],
  "match_search_box": [-41, -38, 82, 71]
}
```

完整模板命中后，识别器会从实际 `match_box` 反算头像中心；数量框相对于这个校正后的头像中心，而不是原始网格中心。数字索引当前默认数量框为 `[-35, 20, 95, 44]`。`match_search_box` 必须完整容纳目标模板；1.0 模板尺寸为 `70×58`。

### 派遣奖励界面识别推荐参数

寿春、洛阳和快速派遣的物品尺寸与数量样式相同，统一使用以下匹配和数量参数。`roi` 只需覆盖当前节点中“额外奖励”的可滚动区域；示例坐标对应 `dispatch-reward-sample-*.png`。若同一界面在另一个任务节点中的弹窗纵向位置不同，只调整 `roi`，不更换索引或识别模式。

```json
{
  "index_path": "agent/dispatch-reward-index.npz",
  "layout_mode": "auto",
  "roi": [33, 400, 655, 650],
  "top_k": 5,
  "count_box": [-40, 16, 110, 50],
  "count_binary_threshold": 155,
  "count_min_roi_bottom_distance": 70
}
```

这里省略的 `match_threshold: 0.9`、`recognize_count: true`、`count_mode: "digit_template"`、`count_required: true` 和 `count_max_digits: 6` 都是默认值。保留六位数量上限可覆盖白金币，不会影响一两位密探心纸数量。当前 5 个道具以外的奖励会正常参与布局和分页重叠判断，但不会保存或上报。

### 背包界面识别推荐参数

背包分区库存扫描推荐只通过 `snapshot_list` 选择覆盖范围：

- `tab1`：扫描符传、天机符传和鸡炙、麻籽、蛇肉、茱萸 4 种鸟食，使用 `bag-item-index.npz`。扫描结束后，调用 `背包-白金币识别` 节点，从最后一张截图顶部 `[408,60,102,38]` 读取白金币数量，与这 6 种道具一起保存或上报为库存快照。白金币使用英文 OCR（`model: en`、`only_rec: true`）识别，不参与格子扫描，读到真实 `0` 仍可上报；识别失败时输出 warning，仅保存或上报符传和鸟食，保留已有白金币库存。
- `tab3-1`：固定为当前维护的其他 53 种道具，不包含符传、天机符传、4 种鸟食和白金币，使用 `bag-item-index.npz`。
- `tab3-2`：优先读取已同步的 `agent/operators.remote.json`，缓存不可用时回退到 `agent/operators.json`，并排除 `char_084_chendengsp`、`char_085_shizimiaosp` 两个 SP；后续新增密探会自动进入预设。

心纸分区在加载内置索引后、扫描第一页前，尝试在线补全名单中缺失且具有 `xinzhi_url`、`xinzhi_sha256` 的密探。仅从 HTTPS 的 `api-hub.maayuan.com` 下载，校验 SHA-256、PNG、140×140 四通道后，叠加随客户端发布的 `agent/resources/xinzhi-q5.png`，缩放裁剪并按内置索引参数建模板；通过灰度粗筛和完整模板 Top-1 自检，且与所有内置模板的最高匹配分数不超过 `0.80` 才启用。补充索引只追加条目，保留内置模板及复核组，不影响派遣奖励索引。该流程读取现有目录同步结果，不额外拉取目录。

运行时缓存位于 `agent/xinzhi-cache/`：图片为 `{operatorId}-{sha前16位}.png`，补充索引为 `supplement.npz`，`manifest.json` 记录内置索引和底图指纹、目录条目及图片 SHA。清单全部匹配时直接复用补充索引；目录或内置资源变更、缓存损坏时重建，并复用校验通过的已下载图片。下载、校验或模板自检失败会逐名告警并跳过；其他密探继续识别，未补全条目不写入库存。缓存写入失败时本次仍可使用已生成模板；未全部补全时，下次扫描会重试。

三个分区正常完成后，默认在库存保存及自动上报尝试后异步发送 `inventory_bag_scan` 识别诊断；物品页漏扫符传或任一分区数量可疑时触发，无库存条目时也可发送。扫描在内存暂存最多 30 页的 ROI JPEG（每张 ≤512 KiB），最终优先选择可疑格所在页，漏扫补入前 12 页，合计最多 12 张。需配置连接码并开启同步至 YuanHub；「背包识别诊断」可关闭，关闭或仅本地保存后在下次扫描清除背包待传队列。中止、失败或未确认列表边界不提交，诊断失败不影响库存任务。契约字段及限制见[背包新增统计项适配说明](../../docs/5.2-背包新增统计项适配说明.md#背包识别诊断)。

同一全局格汇总所有页、所有阈值：仅 `count` 非空且分数 ≥0.70 的读数可成为候选；其他读数的非空 `raw` 等于候选值或是其前缀、后缀时各计一条支持，低分及识别失败的读数也可支持。按支持数、主阈值出现次数、非底部风险区、位数、分数依次择优；最终值须有其他读数支持或本身在主阈值出现过，否则省略该项，不补 0、不覆盖库存。跨页冲突沿用同一规则，不直接拒绝能相互印证的截断数。原有 `page_conflict`、`threshold_disagree`、`edge_zone` 诊断标记保留；风险区仍为校正头像中心到 ROI 底边距离在 `[count_min_roi_bottom_distance,150)`，现有 70px 拒绝线不变。

兼容旧行为：没有任何分数 ≥0.70 的候选时，若所有非空 `count` 完全一致、至少有一条，且存在非空主阈值读数，则保留该值；否则仍省略。识别失败的空 `count` 不参与一致性比较。

物品页使用 `swipe_rows: 2`、`max_pages: 30`，保留重叠以覆盖页签和底部安全线之间的完整行。诊断图片会优先排列可疑格所在页，其编号不是原始扫描顺序；确认完整翻页过程应使用本地 `page-XX.json`。

测试版可开启「背包调试截图 → 保存每页截图和读数到 debug/bag-count」（默认关闭），仅通过「背包调试截图配置」的 `attach.debug_page_dir` 设置基目录，不覆盖节点的 `custom_action_param`。Action自身未指定 `debug_page_dir` 时读取配置，按分区拼接 `tab1`、`tab3-1`、`tab3-2`，读取失败按关闭处理。每次运行目录保存完整 PNG、含 `count_readings` 的 `page-XX.json`、含 `bag_cells` 的 `collected.json`，以及物品区域标注图 `page-XX-annotated.jpg`。标注在本页详情处理后刷新，翻页对应失败另存 `alignment-XXX-annotated.jpg`，不依赖诊断上传开关、连接码或同步模式；“仅保存到本地”也能生成。标注保存失败仅记日志，不阻断扫描。本地完整截图包含顶栏，不自动上传这些调试文件。

道具节点示例：

物品页启用 `match_threshold: 0.9`、`match_low_threshold: 0.85`、`match_min_margin: 0.08`：分数不足 0.9 时，必须同时达到 0.85 且领先第二候选至少 0.08。实际天机符传截图匹配分数为 0.8768、候选差距为 0.2463，采用此规则后可正确读取数量 8；使用默认 0.9 硬门槛会拒绝图标，使该项在本次库存快照中省略。

```json
{
  "index_path": "agent/bag-item-index.npz",
  "layout_mode": "auto",
  "roi": [34, 245, 672, 940],
  "top_k": 8,
  "match_threshold": 0.9,
  "match_low_threshold": 0.85,
  "match_min_margin": 0.08,
  "count_min_roi_bottom_distance": 150,
  "acquisition_channel": "背包",
  "snapshot_list": "tab1"
}
```

扫描另一个道具分区时只需将其改为 `"snapshot_list": "tab3-1"`。预设范围外的识别结果不会保存或上传，并会输出 warning。

`tab3-1` 会在道具列表后直接衔接密探心纸，推荐使用以下完整参数。数字阈值来自 `debug/bag-3-1` 四张样图的 58 个可见目标验证；`overlap_threshold: 0.88` 用于覆盖样图中最低为 `0.8984` 的真实重复行：

```json
{
  "index_path": "agent/bag-item-index.npz",
  "layout_mode": "auto",
  "roi": [34, 245, 672, 940],
  "top_k": 8,
  "match_threshold": 0.9,
  "match_low_threshold": 0.85,
  "match_min_margin": 0.08,
  "enable_refine": true,
  "recognize_count": true,
  "count_mode": "digit_template",
  "count_required": true,
  "count_max_digits": 6,
  "count_binary_threshold": 165,
  "count_badge_threshold": 200,
  "count_min_roi_bottom_distance": 70,
  "overlap_threshold": 0.88,
  "swipe_rows": 2,
  "swipe_wait_ms": 700,
  "max_pages": 10,
  "stop_on_target_boundary": true,
  "acquisition_channel": "背包",
  "snapshot_list": "tab3-1"
}
```

密探节点示例：

```json
{
  "index_path": "agent/bag-agent-index.npz",
  "layout_mode": "auto",
  "roi": [34, 245, 672, 940],
  "top_k": 20,
  "match_threshold": 0.9,
  "match_low_threshold": 0.8,
  "match_min_margin": 0.08,
  "feature_y_offsets": [-4, -2, 0, 2, 4],
  "recognize_count": true,
  "count_mode": "digit_template",
  "count_required": true,
  "count_max_digits": 6,
  "count_min_roi_bottom_distance": 150,
  "acquisition_channel": "背包",
  "snapshot_list": "tab3-2"
}
```

自动布局不依赖每次滚动停止位置。背包角色索引建议使用 `top_k: 20`，因为少数角色的灰度粗筛排名低于 12；完整模板验证仍能明确区分候选。`feature_y_offsets: [-4,-2,0,2,4]` 会补足自动圆心与头像之间的细小纵向偏差；实测陈应只在加入 `-2` 偏移后进入前 20 个粗筛候选，因此不需要提高 `top_k`。心纸节点采用两段式判定：分数达到 `0.90` 直接通过；分数在 `0.80–0.90` 时，仅当第一名相对第二名至少高 `0.08` 才通过。这样可以接纳不同设备上偏低但区分明确的真实匹配（曹植为 `0.8257`、分差 `0.1859`；历史正确样本张郃为 `0.8846`），同时拒绝候选接近的模糊结果。分页调试 JSON 会记录 `match_runner_up_agent_id`、`match_runner_up_score` 和 `match_margin`。数字模板始终探测默认备用阈值 `170、175` 并保留各次读数；共享识别器保留多位成功的主结果，背包分页按上述互相印证规则选值。可通过 `count_binary_fallback_thresholds` 整数数组覆盖，传空数组禁用。历史截图底行中心到 ROI 底边仅 `85–94 px`，属于数量风险区；当前养成页保留 `70 px` 拒绝线，以避免列表末行永远无法读取，只有风险区观测时仍记录可疑诊断。

### 普通道具背包识别推荐参数

普通道具截图的首行纵向位置变化比角色截图更大，因此需要更宽的搜索框和 `8–54` 的偶数偏移：

```json
{
  "index_path": "agent/bag-item-index.npz",
  "layout_mode": "auto",
  "roi": [34, 245, 672, 940],
  "top_k": 8,
  "match_threshold": 0.9,
  "enable_refine": true,
  "recognize_count": true,
  "count_mode": "digit_template",
  "count_required": true,
  "count_max_digits": 6,
  "count_min_roi_bottom_distance": 150
}
```

自动布局会直接使用实际圆心，不再需要为不同首行高度列出大量 `feature_y_offsets`。该参数在背包样图上会自动推断 `4×5` 布局；`count_min_roi_bottom_distance` 仍负责排除数量被底边截断的最后一行。

## 六、报告内容

每个成功识别的格子写入一行，主要字段包括：

- `timestamp`：带时区的识别时间。
- `invocation_id`：同一次 single/batch 调用的唯一 ID。
- `mode`：固定布局为 `single` 或 `batch`，自动布局为 `auto`。
- `acquisition_channel`：`PagedItemRecognition` 配置的获取渠道；其他识别或未配置时为空。
- `slot`、`row`、`column`：网格位置。
- `entity_type`、`item_id`、`item_name`：通用条目类型、稳定 ID 和中文名。
- `agent_id`、`operator_id`、`operator_name`：向后兼容的角色字段；普通道具索引中与对应 item 字段一致。
- `count`、`count_score`、`count_raw`：数量及逐位模板匹配信息。
- `coarse_score`、`match_score`、`match_scale`：角色匹配诊断信息。
- `refined`、`refine_group`、`refine_score`、`refine_margin`：条件复核状态和分数。
- `cell_box`、`match_box`、`item_center`、`count_box`：实际使用的坐标和校正后头像中心。
- `index_path`：本次识别使用的索引。

Custom Recognition 返回的 `detail.layout` 还会包含自动模式的 `detected_count`、`inferred_grid`、行列中心以及每个检测圆心，便于定位 ROI 或圆检测参数问题。CSV 中自动布局调用的 `mode` 为 `auto`。

只有成功通过角色匹配阈值的格子会写入报告。未识别格子的原因会包含在 Custom Recognition 返回的 `detail.rejected` 中。

## 七、常见问题

### 新界面完全识别不到角色

依次检查：

1. 是否使用了正确比例的索引：寿春界面用 0.9，原始背包界面用 1.0。
2. 自动模式检查 `detail.layout` 是否检测到正确数量的圆；固定模式检查 `roi` 和 `grid` 是否让每个格子的中心落在正确位置。
3. `feature_box` 是否位于头像内部。
4. `match_search_box` 是否完整覆盖头像且大于模板尺寸。
5. 临时降低 `match_threshold` 查看最佳候选及分数，再决定是否调整阈值。

### 角色正确但数量为空

确认发布包中存在 `agent/agent-item-digit-index.npz`，并检查 `count_box` 是否覆盖完整的灰色数量徽标。默认 `count_required: true`，因此没有可见数量、数字分割不完整或任一位低于阈值时，该格会以 `count-not-recognized` 进入 `detail.rejected`，不会写入报告。

### 新增模板后识别器没有更新

把模板放入 `bag-templates/` 后必须重新生成对应 NPZ，并确保 Pipeline 指向新文件。识别器会按文件修改时间和大小缓存索引；文件更新后会自动重新加载。

背包库存快照会省略存在可信候选但未确认的条目，并输出提示；金锁复核有歧义时同时保护分差门槛内的候选。同一格在后续页识别成功后使用成功结果，其他已确认条目正常上报；未出现且没有可信候选的预设条目也省略，本次不覆盖其库存，日志记录未识别对象的省略数量。
