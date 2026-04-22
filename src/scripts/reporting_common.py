from __future__ import annotations

from typing import Optional

import matplotlib
import numpy as np
from numpy.typing import ArrayLike


matplotlib.use("Agg")


MODEL_ELO: dict[str, Optional[float]] = {
    "deepseek-chat": 1424,
    "deepseek-v3.2": 1424,
    "gpt-4o-mini": 1286,
    "gemini-2.0-flash": 1354,
    "gemini-2.0-flash-lite": 1329,
    "gemini-2.5-flash-lite": 1368,
    "gemini-3-flash": 1475,
    "gemini-3-flash-preview": 1475,
    "gemini-3-pro": 1486,
    "gemini-3-pro-preview": 1486,
    "gemini-3.1-pro": 1493,
    "gemini-3.1-pro-preview": 1493,
    "gemini-3.1-flash-lite-preview": 1426,
    "LongCat-Flash-Lite": 1300,
    "LongCat-Flash-Chat": 1421,
    "LongCat-Flash-Thinking": 1000,
    "LongCat-Flash-Thinking-2601": 1001,
}

STRATEGY_DISPLAY_NAMES: dict[str, str] = {
    "baseline_direct": "Direct",
    "baseline_fewshot": "Few-shot",
    "baseline_fewshot_pro": "Few-shot Pro",
    "self_correction": "Self-Correction",
    "workflow": "Workflow",
    "agent_heuristic": "Agent",
    "agent_multi_role": "Multi-Role Agent",
    "framework_vanna": "Vanna",
}

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "LongCat-Flash-Lite": "LongCat Flash-Lite",
    "LongCat-Flash-Chat": "LongCat Flash-Chat",
    "LongCat-Flash-Thinking": "LongCat Flash-Thinking",
    "LongCat-Flash-Thinking-2601": "LongCat Flash-Thinking-2601",
    "gemini-2.0-flash-lite": "Gemini 2.0 FL",
    "gemini-2.5-flash-lite": "Gemini 2.5 FL",
    "gemini-3.1-flash-lite-preview": "Gemini 3.1 FL",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
}

STRATEGY_COLOR_MAP: dict[str, str] = {
    "baseline_direct": "#155eef",
    "baseline_fewshot": "#06aed5",
    "baseline_fewshot_pro": "#7c3aed",
    "self_correction": "#dc6803",
    "workflow": "#039855",
    "agent_heuristic": "#c4320a",
    "agent_multi_role": "#7a271a",
    "framework_vanna": "#344054",
}

LINE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

PERF_ELO_BASE = 1200
PERF_ELO_SCALE = 400
ACC_CLIP_MIN = 0.001
ACC_CLIP_MAX = 0.999


def setup_cjk_font() -> None:
    import matplotlib.font_manager as font_manager

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "WenQuanYi Micro Hei",
        "AR PL UMing CN",
        "SimHei",
        "Microsoft YaHei",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


def accuracy_to_perf_elo(
    accuracy: ArrayLike,
    base: float = PERF_ELO_BASE,
    scale: float = PERF_ELO_SCALE,
) -> float | np.ndarray:
    accuracy_arr = np.asarray(accuracy, dtype=float)
    clipped = np.clip(accuracy_arr, ACC_CLIP_MIN, ACC_CLIP_MAX)
    perf_elo = base + scale * np.log10(clipped / (1.0 - clipped))
    if np.isscalar(accuracy):
        return float(perf_elo)
    return perf_elo


def format_model_name(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def format_strategy_name(strategy: str) -> str:
    return STRATEGY_DISPLAY_NAMES.get(strategy, strategy)
