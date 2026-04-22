from __future__ import annotations

import argparse
import json
import re
import textwrap
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT_DIR = Path(__file__).resolve().parents[2]

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["font.monospace"] = ["Consolas", "DejaVu Sans Mono", "Courier New"]
plt.rcParams["axes.unicode_minus"] = False


STRATEGY_LABEL_ZH = {
    "baseline_direct": "直接生成",
    "workflow": "工作流",
    "agent_heuristic": "启发式 Agent",
}


@dataclass(frozen=True)
class CaseConfig:
    strategy_label: str
    strategy_key: str
    sample_id: str
    log_path: Path
    output_name: str
    accent: str
    model_label: str | None = None
    question_zh_override: str | None = None
    hint_zh_override: str | None = None
    observation_override: str | None = None
    trace_title_override: str | None = None
    trace_lines_override: tuple[str, ...] | None = None


CASES: tuple[CaseConfig, ...] = (
    CaseConfig(
        strategy_label="Direct",
        strategy_key="baseline_direct",
        sample_id="bird_dev_51",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_baseline_direct_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_direct_bird_dev_51.png",
        accent="#8A3B32",
        question_zh_override="找出阅读平均分最低的学校所在的邮寄街道地址，并给出学校名称。",
        observation_override=(
            "Direct 选错了学校名称字段，并漏掉了 AvgScrRead 的空值过滤，"
            "所以最小值落在了无效记录上。"
        ),
        trace_title_override="执行轨迹",
        trace_lines_override=(
            "完整 schema 下一次性生成。",
            "返回前没有 execute_sql 验证。",
        ),
    ),
    CaseConfig(
        strategy_label="Workflow",
        strategy_key="workflow",
        sample_id="bird_dev_51",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_workflow_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_workflow_bird_dev_51.png",
        accent="#2F5D7E",
        question_zh_override="找出阅读平均分最低的学校所在的邮寄街道地址，并给出学校名称。",
        observation_override=(
            "Workflow 虽保留了正确的表，但第二阶段仍使用错误学校名称字段，"
            "并漏掉了空值过滤；第三阶段又误判为正确。"
        ),
        trace_title_override="工作流阶段",
        trace_lines_override=(
            "阶段 1 保留了 schools 的关键信息。",
            "阶段 2 仍用了错误学校名称字段。",
            "阶段 3 误判为 CORRECT。",
        ),
    ),
    CaseConfig(
        strategy_label="Agent Heuristic",
        strategy_key="agent_heuristic",
        sample_id="bird_dev_51",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_agent_heuristic_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_agent_bird_dev_51.png",
        accent="#2F6B4F",
        question_zh_override="找出阅读平均分最低的学校所在的邮寄街道地址，并给出学校名称。",
        observation_override=(
            "Agent 通过执行探测发现未过滤查询返回空学校名，随后补上过滤并修正了草稿。"
        ),
        trace_title_override="Agent 轨迹",
        trace_lines_override=(
            "探测 1 返回了空学校名称。",
            "探测 2 补上了非空过滤。",
            "最终采用第二版 SQL。",
        ),
    ),
    CaseConfig(
        strategy_label="Direct",
        strategy_key="baseline_direct",
        sample_id="bird_dev_114",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_baseline_direct_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_direct_bird_dev_114.png",
        accent="#8A3B32",
        question_zh_override="找出在 Prague 开户最早的客户对应的 account_id。",
        hint_zh_override="A3 表示地区名称。",
        observation_override=(
            "Direct 始终沿着 account-district 的最短路径推理，并按开户日期排序，"
            "所以首版草稿就与 gold query 一致。"
        ),
        trace_title_override="执行轨迹",
        trace_lines_override=(
            "一次性生成首版草稿。",
            "直接沿最短路径完成求解。",
        ),
    ),
    CaseConfig(
        strategy_label="Workflow",
        strategy_key="workflow",
        sample_id="bird_dev_114",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_workflow_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_workflow_bird_dev_114.png",
        accent="#2F5D7E",
        question_zh_override="找出在 Prague 开户最早的客户对应的 account_id。",
        hint_zh_override="A3 表示地区名称。",
        observation_override=(
            "Workflow 一度把 account_id 错连到 client_id，但复核阶段识别出了这个问题，"
            "最终改回了更短的 account-district 路径。"
        ),
        trace_title_override="工作流阶段",
        trace_lines_override=(
            "阶段 1 拉入了 account、client、district。",
            "阶段 2 误写成了 account-client 连接。",
            "阶段 3 删除 client 表并改正。",
        ),
    ),
    CaseConfig(
        strategy_label="Agent Heuristic",
        strategy_key="agent_heuristic",
        sample_id="bird_dev_114",
        log_path=ROOT_DIR
        / "log"
        / "experiments"
        / "bird_agent_heuristic_gemini-3.1-flash-lite-preview_task-gemini-lite-cosql-bird-full-20260330.jsonl",
        output_name="case_agent_bird_dev_114.png",
        accent="#2F6B4F",
        question_zh_override="找出在 Prague 开户最早的客户对应的 account_id。",
        hint_zh_override="A3 表示地区名称。",
        observation_override=(
            "Agent 把本可短路径求解的问题过度扩展到 client-account 链路，"
            "并误把看似合理的单值结果当成了正确验证。"
        ),
        trace_title_override="Agent 轨迹",
        trace_lines_override=(
            "Schema 探查又拉入了 client 与 disp。",
            "草稿过滤成了客户所属地区。",
            "单值结果误导了验证过程。",
        ),
    ),
)


BOX_BG = "#FBFAF6"
PAGE_BG = "#F4F0E8"
TEXT_COLOR = "#1F2430"
MUTED_TEXT = "#57606A"
EDGE_COLOR = "#D6D0C6"
GOLD_HIGHLIGHT = "#D9F2E4"
MODEL_HIGHLIGHT = "#FBE1DB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis-ready SQL case figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "论文" / "论文初稿" / "figures",
        help="Directory used to store generated PNG files.",
    )
    return parser.parse_args()


def load_record(log_path: Path, sample_id: str) -> dict:
    with log_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            record = json.loads(raw_line)
            if record.get("sample_id") == sample_id:
                return record
    raise ValueError(f"Could not locate {sample_id} in {log_path}")


def split_question(question_text: str) -> tuple[str, str | None]:
    lines = [line.strip() for line in question_text.splitlines() if line.strip()]
    question = lines[0].removeprefix("Question:").strip() if lines else ""
    hint = None
    for line in lines[1:]:
        if line.startswith("Hint:"):
            hint = line.removeprefix("Hint:").strip()
            break
    return question, hint


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def format_sql(sql: str, width: int = 46) -> list[str]:
    compact = normalize_whitespace(sql).rstrip(";")
    compound_patterns = (
        "UNION ALL",
        "INNER JOIN",
        "LEFT JOIN",
        "RIGHT JOIN",
        "GROUP BY",
        "ORDER BY",
    )
    single_patterns = (
        "SELECT",
        "FROM",
        "WHERE",
        "HAVING",
        "LIMIT",
        "WITH",
    )
    for clause in compound_patterns:
        compact = re.sub(
            rf"\s+({re.escape(clause)})\b",
            lambda match: "\n" + match.group(1).upper(),
            compact,
            flags=re.IGNORECASE,
        )
    compact = re.sub(
        r"\s+((?<!INNER )(?<!LEFT )(?<!RIGHT )JOIN)\b",
        lambda match: "\n" + match.group(1).upper(),
        compact,
        flags=re.IGNORECASE,
    )
    for clause in single_patterns:
        compact = re.sub(
            rf"\s+({re.escape(clause)})\b",
            lambda match: "\n" + match.group(1).upper(),
            compact,
            flags=re.IGNORECASE,
        )
    compact = re.sub(r"\s+(AND|OR)\b", lambda match: "\n  " + match.group(1).upper(), compact, flags=re.IGNORECASE)
    raw_lines = [line.strip() for line in compact.splitlines() if line.strip()]

    wrapped_lines: list[str] = []
    for raw_line in raw_lines:
        indent = "  " if raw_line.startswith(("AND ", "OR ")) else ""
        line_width = max(24, width - len(indent))
        segments = textwrap.wrap(
            raw_line,
            width=line_width,
            break_long_words=False,
            break_on_hyphens=False,
            subsequent_indent=indent + "  ",
        )
        wrapped_lines.extend(segments or [raw_line])
    return wrapped_lines


def build_diff_flags(gold_lines: list[str], model_lines: list[str]) -> tuple[list[bool], list[bool]]:
    gold_flags = [False] * len(gold_lines)
    model_flags = [False] * len(model_lines)
    matcher = SequenceMatcher(a=gold_lines, b=model_lines)
    for tag, gold_start, gold_end, model_start, model_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        for index in range(gold_start, gold_end):
            gold_flags[index] = True
        for index in range(model_start, model_end):
            model_flags[index] = True
    return gold_flags, model_flags


def draw_box(ax, x: float, y: float, width: float, height: float, facecolor: str, edgecolor: str, linewidth: float = 1.2) -> None:
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        linewidth=linewidth,
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)


def draw_chip(ax, x: float, y: float, text: str, fill: str) -> float:
    chip_width = 0.012 + len(text) * 0.0082
    chip = FancyBboxPatch(
        (x, y),
        chip_width,
        0.038,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        linewidth=0,
        facecolor=fill,
        transform=ax.transAxes,
    )
    ax.add_patch(chip)
    ax.text(
        x + 0.009,
        y + 0.019,
        text,
        fontsize=9.5,
        color=TEXT_COLOR,
        va="center",
        ha="left",
        transform=ax.transAxes,
    )
    return chip_width


def draw_sql_panel(
    ax,
    *,
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    lines: list[str],
    flags: list[bool],
    highlight_color: str,
) -> None:
    draw_box(ax, x, y, width, height, BOX_BG, EDGE_COLOR)
    ax.text(
        x + 0.02,
        y + height - 0.035,
        title,
        fontsize=11,
        fontweight="bold",
        color=TEXT_COLOR,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )

    max_lines = max(1, len(lines))
    if max_lines <= 10:
        font_size = 9.8
        line_height = 0.040
    elif max_lines <= 14:
        font_size = 8.9
        line_height = 0.034
    else:
        font_size = 8.2
        line_height = 0.029

    start_y = y + height - 0.085
    text_width = width - 0.04
    for index, line in enumerate(lines):
        line_y = start_y - index * line_height
        if flags[index]:
            highlight = FancyBboxPatch(
                (x + 0.013, line_y - line_height * 0.72),
                text_width,
                line_height * 0.92,
                boxstyle="round,pad=0.002,rounding_size=0.006",
                linewidth=0,
                facecolor=highlight_color,
                transform=ax.transAxes,
            )
            ax.add_patch(highlight)
        ax.text(
            x + 0.02,
            line_y,
            line,
            fontsize=font_size,
            fontfamily="monospace",
            color=TEXT_COLOR,
            ha="left",
            va="top",
            transform=ax.transAxes,
        )


def build_trace_excerpt(record: dict) -> str:
    output = record["output"]
    intermediate = output.get("intermediate_outputs", {})
    pieces: list[str] = []

    phase3 = intermediate.get("phase3_response")
    if phase3:
        phase3_line = normalize_whitespace(str(phase3))
        status_match = re.search(r"Status:\s*(CORRECT|INCORRECT)", phase3_line)
        if status_match:
            pieces.append(f"Review verdict: {status_match.group(1)}.")

    step_count = len(intermediate.get("steps", []))
    if step_count:
        pieces.append(f"Trace steps: {step_count}.")

    if not pieces:
        metrics = output.get("metrics", {})
        api_calls = metrics.get("api_calls")
        if api_calls is not None:
            pieces.append(f"API calls: {api_calls}.")

    return " ".join(pieces)


def _parse_tool_result(raw_result: str | None) -> dict | None:
    if not raw_result:
        return None
    try:
        return json.loads(raw_result)
    except json.JSONDecodeError:
        return None


def _compact_schema_selection(text: str, limit: int = 5) -> str:
    match = re.search(r"Relevant Columns:\s*\[(.*?)\]", text, flags=re.DOTALL)
    if not match:
        return normalize_whitespace(text)
    columns = [part.strip() for part in match.group(1).split(",") if part.strip()]
    preview = ", ".join(columns[:limit])
    if len(columns) > limit:
        preview += ", ..."
    return preview


def build_process_lines(config: CaseConfig, record: dict) -> tuple[str, list[str]]:
    if config.trace_lines_override:
        return (
            config.trace_title_override or "执行轨迹",
            list(config.trace_lines_override),
        )

    output = record["output"]
    intermediate = output.get("intermediate_outputs", {})

    if config.strategy_key == "baseline_direct":
        return (
            "执行轨迹",
            [
                "只进行一次性生成。",
                "返回草稿前没有 execute_sql 验证。",
            ],
        )

    if config.strategy_key == "workflow":
        return (
            "工作流阶段",
            [
                "阶段 1 同时保留了两个候选学校名称字段。",
                "阶段 2 仍使用 T1.sname，并漏掉空值过滤。",
                "阶段 3 依旧输出了 Status CORRECT。",
            ],
        )

    steps = intermediate.get("steps", []) or []
    execute_results: list[tuple[str, dict]] = []
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "execute_sql":
            continue
        parsed = _parse_tool_result(step.get("result"))
        if parsed:
            execute_results.append((str(step.get("query") or ""), parsed))

    trace_lines: list[str] = []
    if execute_results:
        trace_lines.append("第一次探测执行了未做空值过滤的草稿。")
    if len(execute_results) > 1:
        trace_lines.append("第二次探测补上了 AvgScrRead IS NOT NULL。")
    trace_lines.append("最终答案复用了第二次探测验证过的 SQL。")
    return ("Agent 轨迹", trace_lines)


def build_observation_text(config: CaseConfig, evaluation: dict, reflection_text: str) -> str:
    if config.observation_override:
        return config.observation_override
    if config.strategy_key == "baseline_direct":
        return "Direct 同时选错了投影字段并漏掉了空值过滤，因此最小值是从无效记录上算出来的。"
    if config.strategy_key == "workflow":
        return "Workflow 保留了与 Direct 相同的字段错误，而且复核阶段没有修正它，反而把草稿判成了正确答案。"
    if config.strategy_key == "agent_heuristic" and evaluation.get("execution_match"):
        return "Agent Heuristic 是在执行探测后发现未过滤查询返回了空学校名称，才进一步修正草稿的。"
    return reflection_text


def strategy_label_zh(strategy_key: str) -> str:
    return STRATEGY_LABEL_ZH.get(strategy_key, strategy_key)


def draw_multiline(ax, x: float, y: float, width_chars: int, lines: list[str], fontsize: float) -> None:
    cursor_y = y
    line_step = 0.018 if fontsize <= 8.5 else 0.0195 if fontsize <= 8.9 else 0.021
    bullet_gap = 0.002
    for line in lines:
        wrapped = wrap_text_lines(line, max(12, width_chars - 2)) or [line]
        for index, segment in enumerate(wrapped):
            prefix = "- " if index == 0 else "  "
            ax.text(
                x,
                cursor_y,
                f"{prefix}{segment}",
                fontsize=fontsize,
                color=TEXT_COLOR,
                ha="left",
                va="top",
                transform=ax.transAxes,
            )
            cursor_y -= line_step
        cursor_y -= bullet_gap


def _display_width(text: str) -> int:
    width = 0
    for char in text:
        width += 2 if unicodedata.east_asian_width(char) in {"W", "F"} else 1
    return width


def wrap_text_lines(text: str, width_chars: int) -> list[str]:
    normalized = re.sub(r"\s+", " ", text.replace("\n", " ")).strip()
    if not normalized:
        return []

    lines: list[str] = []
    current = ""
    last_break_index = -1
    break_chars = set(" ，。、；：,.!?！？;:()（）[]{}<>《》/|-")

    for char in normalized:
        candidate = current + char
        if current and _display_width(candidate) > width_chars:
            if last_break_index != -1:
                line = current[: last_break_index + 1].rstrip()
                remainder = current[last_break_index + 1 :].lstrip()
                lines.append(line)
                current = remainder + ("" if char == " " else char)
            else:
                lines.append(current.rstrip())
                current = "" if char == " " else char
            last_break_index = -1
            for index, existing_char in enumerate(current):
                if existing_char in break_chars:
                    last_break_index = index
            continue

        current = candidate
        if char in break_chars:
            last_break_index = len(current) - 1

    if current:
        lines.append(current.rstrip())
    return lines


def draw_paragraph(ax, x: float, y: float, width_chars: int, text: str, fontsize: float, color: str = TEXT_COLOR) -> float:
    cursor_y = y
    line_step = 0.019 if fontsize <= 8.5 else 0.0205 if fontsize <= 8.9 else 0.022 if fontsize <= 9.8 else 0.024
    for line in wrap_text_lines(text, width_chars):
        ax.text(
            x,
            cursor_y,
            line,
            fontsize=fontsize,
            color=color,
            ha="left",
            va="top",
            transform=ax.transAxes,
        )
        cursor_y -= line_step
    return cursor_y


def render_case_figure(config: CaseConfig, output_dir: Path) -> Path:
    record = load_record(config.log_path, config.sample_id)
    output = record["output"]
    question, hint = split_question(record["question"])
    question_zh = config.question_zh_override
    hint_zh = config.hint_zh_override
    gold_lines = format_sql(record["gold_sql"])
    model_sql = output.get("final_answer_sql") or output.get("predicted_sql") or "[missing SQL]"
    model_lines = format_sql(model_sql)
    gold_flags, model_flags = build_diff_flags(gold_lines, model_lines)
    evaluation = output.get("evaluation", {})
    metrics = output.get("metrics", {})
    reflection = output.get("reflection", {}) or {}
    reflection_text = reflection.get("explanation", "No reflection text recorded.")
    observation_text = build_observation_text(config, evaluation, reflection_text)
    trace_title, trace_lines = build_process_lines(config, record)

    fig, ax = plt.subplots(figsize=(13.6, 8.0), dpi=180)
    fig.patch.set_facecolor(PAGE_BG)
    ax.set_facecolor(PAGE_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    draw_box(ax, 0.03, 0.03, 0.94, 0.94, "#FFFDF9", "#E4DDD2", linewidth=1.4)
    header = FancyBboxPatch(
        (0.05, 0.905),
        0.90,
        0.055,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        linewidth=0,
        facecolor=config.accent,
        transform=ax.transAxes,
    )
    ax.add_patch(header)
    ax.text(
        0.07,
        0.932,
        f"{config.strategy_label}（{strategy_label_zh(config.strategy_key)}） | {config.sample_id} | {record['db_id']}",
        fontsize=15,
        fontweight="bold",
        color="white",
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    ax.text(
        0.93,
        0.932,
        config.model_label or record.get("model", "unknown-model"),
        fontsize=10.2,
        color="white",
        ha="right",
        va="center",
        transform=ax.transAxes,
    )

    chip_x = 0.07
    chip_y = 0.855
    exec_label = "执行正确" if evaluation.get("execution_match") else "执行错误"
    chip_x += draw_chip(ax, chip_x, chip_y, exec_label, "#E7F0FF" if evaluation.get("execution_match") else "#FDE8E3") + 0.01
    chip_x += draw_chip(ax, chip_x, chip_y, f"API 调用 {metrics.get('api_calls', 0)}", "#EEF3E6") + 0.01
    chip_x += draw_chip(ax, chip_x, chip_y, f"输入 Token {metrics.get('total_input_tokens', 0)}", "#F3EDE6") + 0.01
    elapsed_s = metrics.get("execution_time_ms", 0) / 1000
    draw_chip(ax, chip_x, chip_y, f"耗时 {elapsed_s:.1f}s", "#EDE7F6")

    question_box_x = 0.05
    question_box_y = 0.69
    question_box_w = 0.90
    question_box_h = 0.14
    draw_box(ax, question_box_x, question_box_y, question_box_w, question_box_h, BOX_BG, EDGE_COLOR)
    ax.text(
        0.07,
        question_box_y + question_box_h - 0.028,
        "问题",
        fontsize=11,
        fontweight="bold",
        color=MUTED_TEXT,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    question_cursor_y = question_box_y + question_box_h - 0.056
    if question_zh:
        question_cursor_y = draw_paragraph(ax, 0.07, question_cursor_y, 52, question_zh, 10.6, TEXT_COLOR)
        question_cursor_y -= 0.004
    question_cursor_y = draw_paragraph(ax, 0.07, question_cursor_y, 66, f"原题: {question}", 9.1, MUTED_TEXT)
    if hint_zh:
        question_cursor_y -= 0.002
        question_cursor_y = draw_paragraph(ax, 0.07, question_cursor_y, 66, f"提示: {hint_zh}", 8.9, MUTED_TEXT)
    elif hint:
        question_cursor_y -= 0.002
        question_cursor_y = draw_paragraph(ax, 0.07, question_cursor_y, 66, f"提示: {hint}", 8.9, MUTED_TEXT)

    draw_sql_panel(
        ax,
        x=0.05,
        y=0.23,
        width=0.43,
        height=0.43,
        title="标准 SQL",
        lines=gold_lines,
        flags=gold_flags,
        highlight_color=GOLD_HIGHLIGHT,
    )
    draw_sql_panel(
        ax,
        x=0.52,
        y=0.23,
        width=0.43,
        height=0.43,
        title="策略输出",
        lines=model_lines,
        flags=model_flags,
        highlight_color=MODEL_HIGHLIGHT,
    )

    draw_box(ax, 0.05, 0.05, 0.90, 0.15, BOX_BG, EDGE_COLOR)
    ax.text(
        0.07,
        0.176,
        "关键信息" if not evaluation.get("execution_match") else "验证结果",
        fontsize=11,
        fontweight="bold",
        color=MUTED_TEXT,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    draw_paragraph(ax, 0.07, 0.146, 44, observation_text, 8.6, TEXT_COLOR)

    ax.plot([0.50, 0.50], [0.065, 0.18], color="#DDD6CB", linewidth=1.0, transform=ax.transAxes)
    ax.text(
        0.53,
        0.176,
        trace_title,
        fontsize=11,
        fontweight="bold",
        color=MUTED_TEXT,
        ha="left",
        va="center",
        transform=ax.transAxes,
    )
    draw_multiline(ax, 0.53, 0.146, 38, trace_lines, 8.1)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / config.output_name
    fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return output_path


def main() -> None:
    args = parse_args()
    for case in CASES:
        render_case_figure(case, args.output_dir)
    print(f"Generated {len(CASES)} case figures in {args.output_dir}")


if __name__ == "__main__":
    main()