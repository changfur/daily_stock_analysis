# -*- coding: utf-8 -*-
"""
===================================
A股自选股智能分析系统 - 通知层
===================================

职责：
1. 汇总分析结果生成日报
2. 支持 Markdown 格式输出
3. 多渠道推送（自动识别）：
   - 企业微信 Webhook
   - 飞书 Webhook
   - Telegram Bot
   - 邮件 SMTP
   - Pushover（手机/桌面推送）
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple, TYPE_CHECKING
from enum import Enum

from src.config import Config, get_config
from src.enums import ReportType
from src.market_phase_summary import format_public_market_status_line, format_public_phase_pack_excerpt
from src.notification_routing import (
    get_notification_route_config,
    split_notification_route_channels,
)
from src.notification_contracts import is_feishu_static_configured
from src.notification_noise import (
    NotificationNoiseDecision,
    evaluate_notification_noise,
    record_notification_noise,
    release_notification_noise,
)
from src.report_language import (
    get_localized_stock_name,
    get_report_labels,
    get_signal_level,
    get_chip_unavailable_reason,
    is_chip_structure_unavailable,
    localize_chip_health,
    localize_conflict_severity,
    localize_consensus_level,
    localize_operation_advice,
    localize_strategy_signal,
    localize_strategy_skill,
    localize_strategy_conflict_description,
    localize_strategy_synthesis_summary,
    localize_trend_prediction,
    normalize_report_language,
    normalize_strategy_synthesis_payload,
    strategy_invalid_opinion_count,
)
from src.schemas.decision_action import (
    display_action_fields_for_result,
    display_decision_type_for_result,
    display_operation_advice_for_result,
)
from bot.models import BotMessage
from src.utils.sanitize import sanitize_diagnostic_text
from src.formatters import strip_hidden_markdown_metadata
from src.utils.data_processing import (
    signal_attribution_has_content,
    signal_attribution_weight_items,
    normalize_model_used,
)
from src.notification_sender import (
    AstrbotSender,
    CustomWebhookSender,
    DingtalkSender,
    DiscordSender,
    EmailSender,
    FeishuSender,
    GotifySender,
    NtfySender,
    PushoverSender,
    PushplusSender,
    Serverchan3Sender,
    SlackSender,
    TelegramSender,
    WechatSender,
    WECHAT_IMAGE_MAX_BYTES,
    resolve_gotify_message_endpoint,
    resolve_ntfy_endpoint,
)

logger = logging.getLogger(__name__)


def _safe_float(value: Any) -> Optional[float]:
    """Best-effort float conversion; handles `"3.2%"` and `"1,234"` shapes."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    text = str(value).strip().replace(",", "")
    if text.endswith("%"):
        text = text[:-1].strip()
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _format_strategy_skill_items(items: Any, report_language: str = "zh") -> str:
    none_text = get_report_labels(report_language).get("none_label", "None")
    if not isinstance(items, list):
        return none_text
    formatted: List[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        skill_id = str(item.get("skill_id") or "").strip()
        signal = str(item.get("signal") or "").strip()
        confidence = item.get("confidence")
        if not skill_id:
            continue
        suffix = f"/{localize_strategy_signal(signal, report_language)}" if signal else ""
        if isinstance(confidence, (int, float)):
            suffix += f"/{confidence:.0%}"
        formatted.append(f"{localize_strategy_skill(skill_id, report_language)}{suffix}")
    return "、".join(formatted) if formatted else none_text


def _append_strategy_synthesis_block(lines: List[str], strategy_synthesis: Any, labels: Dict[str, str], report_language: str) -> None:
    strategy_synthesis = normalize_strategy_synthesis_payload(strategy_synthesis)
    if not strategy_synthesis:
        return
    confidence = strategy_synthesis.get("confidence")
    confidence_text = f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "N/A"
    lines.extend([
        f"### 🧩 {labels['strategy_synthesis_heading']}",
        "",
        (
            f"- {labels['strategy_final_signal_label']}: "
            f"{localize_strategy_signal(strategy_synthesis.get('final_signal', 'N/A'), report_language)} | "
            f"{labels['strategy_consensus_level_label']}: "
            f"{localize_consensus_level(strategy_synthesis.get('consensus_level', 'N/A'), report_language)} | "
            f"{labels['strategy_conflict_label']}: "
            f"{localize_conflict_severity(strategy_synthesis.get('conflict_severity', 'none'), report_language)} "
            f"({strategy_synthesis.get('conflict_count', 0)}) | "
            f"{labels['strategy_confidence_label']}: {confidence_text}"
        ),
    ])
    summary = localize_strategy_synthesis_summary(strategy_synthesis, report_language)
    if summary:
        lines.append(f"- {labels['strategy_summary_label']}: {summary}")
    lines.append(
        f"- {labels['strategy_supporting_skills_label']}: "
        f"{_format_strategy_skill_items(strategy_synthesis.get('supporting_skills'), report_language)}"
    )
    lines.append(
        f"- {labels['strategy_opposing_skills_label']}: "
        f"{_format_strategy_skill_items(strategy_synthesis.get('opposing_skills'), report_language)}"
    )
    invalid_opinion_count = strategy_invalid_opinion_count(strategy_synthesis)
    if invalid_opinion_count:
        invalid_label = labels.get("strategy_invalid_opinions_label", "")
        if invalid_label:
            lines.append(f"- {invalid_label.format(count=invalid_opinion_count)}")
    for conflict in (strategy_synthesis.get("conflicts") or [])[:3]:
        if isinstance(conflict, dict) and conflict.get("conflict_type"):
            participants = conflict.get("participants") or []
            participant_text = "、".join(localize_strategy_skill(participant, report_language) for participant in participants)
            suffix = f"（{participant_text}）" if participant_text else ""
            lines.append(
                f"- {localize_conflict_severity(conflict.get('severity', 'medium'), report_language)}: "
                f"{localize_strategy_conflict_description(conflict.get('conflict_type'), report_language)}{suffix}"
            )
    lines.append("")

if TYPE_CHECKING:
    from src.analyzer import AnalysisResult


class NotificationChannel(Enum):
    """通知渠道类型"""
    WECHAT = "wechat"      # 企业微信
    DINGTALK = "dingtalk"
    FEISHU = "feishu"      # 飞书
    TELEGRAM = "telegram"  # Telegram
    EMAIL = "email"        # 邮件
    PUSHOVER = "pushover"  # Pushover（手机/桌面推送）
    NTFY = "ntfy"          # ntfy
    GOTIFY = "gotify"      # Gotify
    PUSHPLUS = "pushplus"  # PushPlus（国内推送服务）
    SERVERCHAN3 = "serverchan3"  # Server酱3（手机APP推送服务）
    CUSTOM = "custom"      # 自定义 Webhook
    DISCORD = "discord"    # Discord 机器人 (Bot)
    SLACK = "slack"        # Slack
    ASTRBOT = "astrbot"
    UNKNOWN = "unknown"    # 未知


@dataclass
class ChannelAttemptResult:
    """One static notification channel send attempt."""

    channel: str
    success: bool
    error_code: Optional[str] = None
    retryable: bool = False
    latency_ms: Optional[int] = None
    diagnostics: Optional[str] = None


@dataclass
class NotificationDispatchResult:
    """Structured result for notification dispatch diagnostics."""

    dispatched: bool
    success: bool
    status: str
    channel_results: List[ChannelAttemptResult] = field(default_factory=list)
    message: Optional[str] = None


class ChannelDetector:
    """
    渠道检测器 - 简化版

    根据配置直接判断渠道类型（不再需要 URL 解析）
    """

    @staticmethod
    def get_channel_name(channel: NotificationChannel) -> str:
        """获取渠道中文名称"""
        names = {
            NotificationChannel.WECHAT: "企业微信",
            NotificationChannel.FEISHU: "飞书",
            NotificationChannel.DINGTALK: "钉钉",
            NotificationChannel.TELEGRAM: "Telegram",
            NotificationChannel.EMAIL: "邮件",
            NotificationChannel.PUSHOVER: "Pushover",
            NotificationChannel.NTFY: "ntfy",
            NotificationChannel.GOTIFY: "Gotify",
            NotificationChannel.PUSHPLUS: "PushPlus",
            NotificationChannel.SERVERCHAN3: "Server酱3",
            NotificationChannel.CUSTOM: "自定义Webhook",
            NotificationChannel.DISCORD: "Discord机器人",
            NotificationChannel.SLACK: "Slack",
            NotificationChannel.ASTRBOT: "ASTRBOT机器人",
            NotificationChannel.UNKNOWN: "未知渠道",
        }
        return names.get(channel, "未知渠道")


class NotificationService(
    AstrbotSender,
    CustomWebhookSender,
    DingtalkSender,
    DiscordSender,
    EmailSender,
    FeishuSender,
    GotifySender,
    NtfySender,
    PushoverSender,
    PushplusSender,
    Serverchan3Sender,
    SlackSender,
    TelegramSender,
    WechatSender
):
    """
    通知服务

    职责：
    1. 生成 Markdown 格式的分析日报
    2. 向所有已配置的渠道推送消息（多渠道并发）
    3. 支持本地保存日报

    支持的渠道：
    - 企业微信 Webhook
    - 飞书 Webhook
    - Telegram Bot
    - 邮件 SMTP
    - Pushover（手机/桌面推送）

    注意：所有已配置的渠道都会收到推送
    """

    def __init__(self, source_message: Optional[BotMessage] = None):
        """
        初始化通知服务

        检测所有已配置的渠道，推送时会向所有渠道发送
        """
        config = get_config()
        self._config = config
        self._source_message = source_message
        self._context_channels: List[str] = []

        # Markdown 转图片（Issue #289）
        self._markdown_to_image_channels = set(
            getattr(config, 'markdown_to_image_channels', []) or []
        )
        self._markdown_to_image_max_chars = getattr(
            config, 'markdown_to_image_max_chars', 15000
        )

        # 仅分析结果摘要（Issue #262）：true 时只推送汇总，不含个股详情
        self._report_summary_only = getattr(config, 'report_summary_only', False)
        self._report_show_llm_model = getattr(config, 'report_show_llm_model', True)
        self._history_compare_cache: Dict[Tuple[int, str, Tuple[Tuple[str, str], ...]], Dict[str, List[Dict[str, Any]]]] = {}

        # 初始化各渠道
        AstrbotSender.__init__(self, config)
        CustomWebhookSender.__init__(self, config)
        DiscordSender.__init__(self, config)
        EmailSender.__init__(self, config)
        FeishuSender.__init__(self, config)
        GotifySender.__init__(self, config)
        NtfySender.__init__(self, config)
        PushoverSender.__init__(self, config)
        PushplusSender.__init__(self, config)
        Serverchan3Sender.__init__(self, config)
        SlackSender.__init__(self, config)
        TelegramSender.__init__(self, config)
        WechatSender.__init__(self, config)
        DingtalkSender.__init__(self, config)

        # 检测所有已配置的渠道
        self._available_channels = self._detect_all_channels()
        if self._extract_dingtalk_session_webhook() is not None:
            self._context_channels.append("钉钉会话")
        if self._extract_feishu_reply_info() is not None:
            self._context_channels.append("飞书会话")

        if not self._available_channels and not self._context_channels:
            logger.warning("No valid notification channels configured; push notifications will not be sent")
        else:
            channel_names = [ChannelDetector.get_channel_name(ch) for ch in self._available_channels]
            channel_names.extend(self._context_channels)
            logger.info(f"Configured {len(channel_names)} notification channel(s): {', '.join(channel_names)}")

    def _normalize_report_type(self, report_type: Any) -> ReportType:
        """Normalize string/enum input into ReportType."""
        if isinstance(report_type, ReportType):
            return report_type
        return ReportType.from_str(report_type)

    def _get_report_language(self, payload: Optional[Any] = None) -> str:
        """Resolve report language from result payload or global config."""
        if isinstance(payload, list):
            for item in payload:
                language = getattr(item, "report_language", None)
                if language:
                    return normalize_report_language(language)
        elif payload is not None:
            language = getattr(payload, "report_language", None)
            if language:
                return normalize_report_language(language)

        return normalize_report_language(getattr(get_config(), "report_language", "zh"))

    def _get_labels(self, payload: Optional[Any] = None) -> Dict[str, str]:
        return get_report_labels(self._get_report_language(payload))

    def _get_display_name(self, result: AnalysisResult, language: Optional[str] = None) -> str:
        report_language = normalize_report_language(language or self._get_report_language(result))
        return self._escape_md(
            get_localized_stock_name(result.name, result.code, report_language)
        )

    def _get_history_compare_context(self, results: List[AnalysisResult]) -> Dict[str, Any]:
        """Fetch and cache history comparison data for markdown rendering."""
        config = get_config()
        history_compare_n = getattr(config, 'report_history_compare_n', 0)
        compact_unchanged = bool(
            getattr(
                getattr(self, "_config", None),
                "report_compact_unchanged",
                getattr(config, "report_compact_unchanged", False),
            )
        )
        effective_n = max(history_compare_n, 1 if compact_unchanged else 0)
        self._history_compare_for_compact_only = bool(history_compare_n <= 0 and effective_n > 0)
        if effective_n <= 0 or not results:
            return {"history_by_code": {}}

        report_language = self._get_report_language(results)

        cache_key = (
            effective_n,
            report_language,
            tuple(sorted((r.code, getattr(r, 'query_id', '') or '') for r in results)),
        )
        if cache_key in self._history_compare_cache:
            return {"history_by_code": self._history_compare_cache[cache_key]}

        try:
            from src.services.history_comparison_service import get_signal_changes_batch

            exclude_ids = {
                r.code: r.query_id
                for r in results
                if getattr(r, 'query_id', None)
            }
            codes = list(dict.fromkeys(r.code for r in results))
            history_by_code = get_signal_changes_batch(
                codes,
                limit=effective_n,
                exclude_query_ids=exclude_ids,
                report_language=report_language,
            )
        except Exception as e:
            logger.debug("History comparison skipped: %s", e)
            history_by_code = {}

        self._history_compare_cache[cache_key] = history_by_code
        return {"history_by_code": history_by_code}

    @staticmethod
    def _empty_news_disclosure(result: "AnalysisResult", language: str = "zh") -> Optional[str]:
        """新闻检索未执行或零命中时返回对应披露文案。

        判定与文案由 src/services/empty_news 统一持有；字符串拼接渲染器与模板
        渲染链路共用同一实现，避免同一份分析结果在部分渠道披露、另一些渠道沉默。
        """
        from src.services.empty_news import empty_news_disclosure

        return empty_news_disclosure(result, language)

    @staticmethod
    def _append_data_sources_line(
        lines: List[str],
        result: AnalysisResult,
        labels: Dict[str, str],
    ) -> bool:
        data_sources = getattr(result, "data_sources", None)
        if not isinstance(data_sources, str):
            return False
        data_sources = data_sources.strip()
        if not data_sources:
            return False
        lines.append(f"*📋 {labels['data_sources_label']}：{data_sources}*")
        return True

    def generate_aggregate_report(
        self,
        results: List[AnalysisResult],
        report_type: Any,
        report_date: Optional[str] = None,
    ) -> str:
        """Generate the aggregate report content used by merge/save/push paths."""
        normalized_type = self._normalize_report_type(report_type)
        if normalized_type == ReportType.BRIEF:
            return self.generate_brief_report(results, report_date=report_date)
        return self.generate_dashboard_report(results, report_date=report_date)

    def _collect_models_used(self, results: List[AnalysisResult]) -> List[str]:
        if not self._should_show_llm_model():
            return []
        models: List[str] = []
        for result in results:
            model = normalize_model_used(getattr(result, "model_used", None))
            if model:
                models.append(model)
        return list(dict.fromkeys(models))

    def _public_phase_pack_excerpt(self, result: AnalysisResult, report_language: str) -> str:
        return format_public_phase_pack_excerpt(
            getattr(result, "market_phase_summary", None),
            getattr(result, "analysis_context_pack_overview", None),
            source=getattr(result, "analysis_visibility_source", None) or "evaluator_snapshot",
            report_language=report_language,
        )

    def _public_market_status_line(self, results: List[AnalysisResult], report_language: str) -> str:
        for result in results or []:
            line = format_public_market_status_line(
                getattr(result, "market_phase_summary", None),
                report_language=report_language,
            )
            if line:
                return line
        return ""

    def _append_market_status_line(
        self,
        lines: List[str],
        results: List[AnalysisResult],
        report_language: str,
    ) -> None:
        status_line = self._public_market_status_line(results, report_language)
        if status_line:
            lines.extend([status_line, ""])
        elif lines and lines[-1] != "":
            lines.append("")

    def _should_show_llm_model(self) -> bool:
        return bool(getattr(self._config, "report_show_llm_model", self._report_show_llm_model))

    @staticmethod
    def detect_configured_channels(config: Config) -> List[NotificationChannel]:
        """
        Detect statically configured notification channels from Config.

        This intentionally mirrors sender availability without instantiating
        sender objects, so diagnostics and runtime use the same channel truth.
        Runtime-only context channels are handled by instance methods.
        """
        channels = []

        if getattr(config, "wechat_webhook_url", None):
            channels.append(NotificationChannel.WECHAT)
        if getattr(config, "dingtalk_webhook_url", None):
            channels.append(NotificationChannel.DINGTALK)    

        if is_feishu_static_configured(config):
            channels.append(NotificationChannel.FEISHU)

        if (
            getattr(config, "telegram_bot_token", None)
            and getattr(config, "telegram_chat_id", None)
        ):
            channels.append(NotificationChannel.TELEGRAM)

        if getattr(config, "email_sender", None) and getattr(config, "email_password", None):
            channels.append(NotificationChannel.EMAIL)

        if (
            getattr(config, "pushover_user_key", None)
            and getattr(config, "pushover_api_token", None)
        ):
            channels.append(NotificationChannel.PUSHOVER)

        ntfy_server_url, ntfy_topic = resolve_ntfy_endpoint(getattr(config, "ntfy_url", None))
        if ntfy_server_url and ntfy_topic:
            channels.append(NotificationChannel.NTFY)

        gotify_endpoint = resolve_gotify_message_endpoint(getattr(config, "gotify_url", None))
        if gotify_endpoint and (getattr(config, "gotify_token", None) or "").strip():
            channels.append(NotificationChannel.GOTIFY)

        if getattr(config, "pushplus_token", None):
            channels.append(NotificationChannel.PUSHPLUS)

        if getattr(config, "serverchan3_sendkey", None):
            channels.append(NotificationChannel.SERVERCHAN3)

        if getattr(config, "custom_webhook_urls", None):
            channels.append(NotificationChannel.CUSTOM)

        if (
            getattr(config, "discord_webhook_url", None)
            or (
                getattr(config, "discord_bot_token", None)
                and getattr(config, "discord_main_channel_id", None)
            )
        ):
            channels.append(NotificationChannel.DISCORD)

        if (
            getattr(config, "slack_webhook_url", None)
            or (
                getattr(config, "slack_bot_token", None)
                and getattr(config, "slack_channel_id", None)
            )
        ):
            channels.append(NotificationChannel.SLACK)

        if getattr(config, "astrbot_url", None):
            channels.append(NotificationChannel.ASTRBOT)

        return channels

    def _detect_all_channels(self) -> List[NotificationChannel]:
        """
        检测所有已配置的渠道

        Returns:
            已配置的渠道列表
        """
        return self.detect_configured_channels(self._config)

    def is_available(self) -> bool:
        """检查通知服务是否可用（至少有一个渠道或上下文渠道）"""
        return len(self._available_channels) > 0 or self._has_context_channel()

    def get_available_channels(self) -> List[NotificationChannel]:
        """获取所有已配置的渠道"""
        return self._available_channels

    def get_channels_for_route(
        self,
        route_type: Optional[str],
        channels: Optional[List[NotificationChannel]] = None,
    ) -> List[NotificationChannel]:
        """Return channels allowed for a route type.

        ``route_type=None`` keeps the legacy behavior and returns all supplied
        static channels. Empty route config also keeps all supplied channels.
        Non-empty route config that matches no enabled channel returns an empty
        list.
        """
        target_channels = list(channels if channels is not None else self._available_channels)
        if route_type is None:
            return target_channels

        route_config = get_notification_route_config(route_type)
        if route_config is None:
            logger.warning("Unknown notification route type %s, falling back to all configured channels", route_type)
            return target_channels

        configured_route_channels = getattr(self._config, route_config["config_attr"], []) or []
        if not configured_route_channels:
            return target_channels

        valid_channels, invalid_channels = split_notification_route_channels(configured_route_channels)
        if invalid_channels:
            logger.warning(
                "%s contains unknown notification channels, ignoring: %s",
                route_config["env_key"],
                ", ".join(invalid_channels),
            )

        allowed = set(valid_channels)
        return [channel for channel in target_channels if channel.value in allowed]

    def get_channel_names(self) -> str:
        """获取所有已配置渠道的名称"""
        names = [ChannelDetector.get_channel_name(ch) for ch in self._available_channels]
        if self._has_context_channel():
            names.append("钉钉会话")
        return ', '.join(names)

    def evaluate_noise_control(
        self,
        content: str,
        *,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
    ) -> NotificationNoiseDecision:
        """Evaluate static-channel notification noise controls."""
        return evaluate_notification_noise(
            self._config,
            content=content,
            route_type=route_type,
            severity=severity,
            dedup_key=dedup_key,
            cooldown_key=cooldown_key,
        )

    @staticmethod
    def record_noise_control(decision: NotificationNoiseDecision) -> None:
        """Record static-channel notification noise state after a successful send."""
        record_notification_noise(decision)

    @staticmethod
    def release_noise_control(decision: NotificationNoiseDecision) -> None:
        """Release static-channel in-flight noise reservation after send failure."""
        release_notification_noise(decision)

    # ===== Context channel =====
    def _has_context_channel(self) -> bool:
        """判断是否存在基于消息上下文的临时渠道（如钉钉会话、飞书会话、企微智能机器人会话）"""
        return (
            self._extract_dingtalk_session_webhook() is not None
            or self._extract_feishu_reply_info() is not None
            or self._extract_telegram_context_chat_id() is not None
            or self._extract_wecom_aibot_context() is not None
        )

    def _source_platform(self) -> str:
        """Return normalized platform from the source bot message."""
        platform = getattr(self._source_message, "platform", "")
        if hasattr(platform, "value"):
            platform = platform.value
        return str(platform or "").lower()

    def _extract_telegram_context_chat_id(self) -> Optional[str]:
        """从来源消息中提取 Telegram 上下文 chat_id（用于异步回复）。"""
        if not isinstance(self._source_message, BotMessage):
            return None
        if self._source_platform() != "telegram":
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        for candidate in (
            getattr(self._source_message, "chat_id", ""),
            raw_data.get("chat_id"),
            raw_data.get("message", {}).get("chat", {}).get("id") if isinstance(raw_data.get("message"), dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
            if candidate is not None and not isinstance(candidate, str):
                candidate_text = str(candidate).strip()
                if candidate_text:
                    return candidate_text
        return None

    def should_broadcast_static_channels(self) -> bool:
        """Whether static notification channels should receive this dispatch."""
        return not self._has_context_channel()

    def _extract_wecom_aibot_context(self) -> Optional[Dict[str, str]]:
        """从来源消息中提取企微智能机器人会话标识（用于 aibot_send_msg 异步回复）。

        会话键：群聊为回调帧携带的 chatid，单聊为 from.userid（官方协议：单聊
        主动推送 chatid 即填用户 userid；非超管创建的机器人该值为密文，原样
        透传——见 bot/platforms/wecom_aibot.py 的已知限制说明）。
        """
        if not isinstance(self._source_message, BotMessage):
            return None
        if self._source_platform() != "wecom":
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        for candidate in (
            getattr(self._source_message, "chat_id", ""),
            raw_data.get("_wecom_chat_id") if isinstance(raw_data, dict) else None,
        ):
            if isinstance(candidate, str) and candidate.strip():
                return {"chat_id": candidate.strip()}
        return None

    def _extract_dingtalk_session_webhook(self) -> Optional[str]:
        """从来源消息中提取钉钉会话 Webhook（用于 Stream 模式回复）"""
        if not isinstance(self._source_message, BotMessage):
            return None
        raw_data = getattr(self._source_message, "raw_data", {}) or {}
        if not isinstance(raw_data, dict):
            return None
        session_webhook = (
            raw_data.get("_session_webhook")
            or raw_data.get("sessionWebhook")
            or raw_data.get("session_webhook")
            or raw_data.get("session_webhook_url")
        )
        if not session_webhook and isinstance(raw_data.get("headers"), dict):
            session_webhook = raw_data["headers"].get("sessionWebhook")
        return session_webhook

    def _extract_feishu_reply_info(self) -> Optional[Dict[str, str]]:
        """
        从来源消息中提取飞书回复信息（用于 Stream 模式回复）

        Returns:
            包含 chat_id 的字典，或 None
        """
        if not isinstance(self._source_message, BotMessage):
            return None
        if getattr(self._source_message, "platform", "") != "feishu":
            return None
        chat_id = getattr(self._source_message, "chat_id", "")
        if not chat_id:
            return None
        return {"chat_id": chat_id}

    def send_to_context(self, content: str) -> bool:
        """
        向基于消息上下文的渠道发送消息（例如钉钉 Stream 会话）

        Args:
            content: Markdown 格式内容
        """
        return self._send_via_source_context(content)

    def _send_via_source_context(self, content: str) -> bool:
        """
        使用消息上下文（如钉钉/飞书会话）发送一份报告

        主要用于从机器人 Stream 模式触发的任务，确保结果能回到触发的会话。
        """
        success = False

        # 尝试钉钉会话
        session_webhook = self._extract_dingtalk_session_webhook()
        if session_webhook:
            try:
                if self._send_dingtalk_chunked(session_webhook, content, max_bytes=20000):
                    logger.info("Report sent via DingTalk session (Stream)")
                    success = True
                else:
                    logger.error("Failed to send via DingTalk session (Stream)")
            except Exception as e:
                logger.error(f"DingTalk session (Stream) send exception: {e}")

        # 尝试飞书会话
        feishu_info = self._extract_feishu_reply_info()
        if feishu_info:
            try:
                sanitized_content = strip_hidden_markdown_metadata(content).strip()
                if self._send_feishu_stream_reply(feishu_info["chat_id"], sanitized_content):
                    logger.info("Report sent via Feishu session (Stream)")
                    success = True
                else:
                    logger.error("Failed to send via Feishu session (Stream)")
            except Exception as e:
                logger.error(f"Feishu session (Stream) send exception: {e}")

        # 尝试 Telegram 会话上下文（按来源 chat_id 回执）
        telegram_chat_id = self._extract_telegram_context_chat_id()
        if telegram_chat_id:
            try:
                if self.send_to_telegram(content, chat_id=telegram_chat_id):
                    logger.info("Report sent via Telegram context session")
                    success = True
                else:
                    logger.error("Failed to send via Telegram context session")
            except Exception as e:
                logger.error(f"Telegram context session send exception: {e}")

        # 尝试企微智能机器人会话上下文（aibot_send_msg 回来源会话）
        wecom_context = self._extract_wecom_aibot_context()
        if wecom_context:
            try:
                if self._send_wecom_aibot_reply(
                    wecom_context["chat_id"], content
                ):
                    logger.info("Report sent via WeCom AI Bot session")
                    success = True
                else:
                    logger.error("Failed to send via WeCom AI Bot session")
            except Exception as e:
                logger.error(f"WeCom AI Bot session send exception: {e}")

        return success

    def _send_wecom_aibot_reply(self, chat_id: str, content: str) -> bool:
        """通过企微智能机器人长连接（aibot_send_msg）发送消息到来源会话。

        前置条件（官方协议）：目标用户/会话须先与机器人建过会话；长连接客户端
        须在运行（WECOM_AIBOT_ENABLED=true 且 SDK 可用）。违反时由适配器回执
        errcode 非零并记日志，此处按失败返回。
        """
        try:
            from bot.platforms.wecom_aibot import (
                WECOM_AIBOT_SDK_AVAILABLE,
                get_wecom_aibot_client,
            )
            if not WECOM_AIBOT_SDK_AVAILABLE:
                logger.warning("WeCom AI Bot SDK unavailable, cannot reply to source session")
                return False

            client = get_wecom_aibot_client()
            if client is None:
                logger.warning(
                    "WeCom AI Bot client not ready (disabled or WECOM_AIBOT_BOT_ID/"
                    "WECOM_AIBOT_SECRET not configured), cannot reply to source session"
                )
                return False

            sanitized_content = strip_hidden_markdown_metadata(content).strip()
            if not sanitized_content:
                logger.warning("WeCom AI Bot reply content is empty, skipping")
                return False

            return client.send_to_chat(chat_id, sanitized_content)
        except ImportError as e:
            logger.error(f"Failed to import WeCom AI Bot module: {e}")
            return False
        except Exception as e:
            logger.error(f"WeCom AI Bot session reply exception: {e}")
            return False

    def _send_feishu_stream_reply(self, chat_id: str, content: str) -> bool:
        """
        通过飞书 Stream 模式发送消息到指定会话

        Args:
            chat_id: 飞书会话 ID
            content: 消息内容

        Returns:
            是否发送成功
        """
        try:
            from bot.platforms.feishu_stream import FeishuReplyClient, FEISHU_SDK_AVAILABLE
            if not FEISHU_SDK_AVAILABLE:
                logger.warning("Feishu SDK unavailable, cannot send Stream reply")
                return False

            from src.config import get_config
            config = get_config()

            app_id = getattr(config, 'feishu_app_id', None)
            app_secret = getattr(config, 'feishu_app_secret', None)

            if not app_id or not app_secret:
                logger.warning("Feishu APP_ID or APP_SECRET not configured")
                return False

            # 创建回复客户端
            reply_client = FeishuReplyClient(app_id, app_secret)

            # 飞书文本消息有长度限制，需要分批发送
            max_bytes = getattr(config, 'feishu_max_bytes', 20000)
            content = strip_hidden_markdown_metadata(content).strip()
            content_bytes = len(content.encode('utf-8'))

            if content_bytes > max_bytes:
                return self._send_feishu_stream_chunked(reply_client, chat_id, content, max_bytes)

            return reply_client.send_to_chat(chat_id, content)

        except ImportError as e:
            logger.error(f"Failed to import Feishu Stream module: {e}")
            return False
        except Exception as e:
            logger.error(f"Feishu Stream reply exception: {e}")
            return False

    def _send_feishu_stream_chunked(
        self,
        reply_client,
        chat_id: str,
        content: str,
        max_bytes: int
    ) -> bool:
        """
        分批发送长消息到飞书（Stream 模式）

        Args:
            reply_client: FeishuReplyClient 实例
            chat_id: 飞书会话 ID
            content: 完整消息内容
            max_bytes: 单条消息最大字节数

        Returns:
            是否全部发送成功
        """
        import time

        def get_bytes(s: str) -> int:
            return len(s.encode('utf-8'))

        # 按段落或分隔线分割
        if "\n---\n" in content:
            sections = content.split("\n---\n")
            separator = "\n---\n"
        elif "\n### " in content:
            parts = content.split("\n### ")
            sections = [parts[0]] + [f"### {p}" for p in parts[1:]]
            separator = "\n"
        else:
            # 按行分割
            sections = content.split("\n")
            separator = "\n"

        chunks = []
        current_chunk = []
        current_bytes = 0
        separator_bytes = get_bytes(separator)

        for section in sections:
            section_bytes = get_bytes(section) + separator_bytes

            if current_bytes + section_bytes > max_bytes:
                if current_chunk:
                    chunks.append(separator.join(current_chunk))
                current_chunk = [section]
                current_bytes = section_bytes
            else:
                current_chunk.append(section)
                current_bytes += section_bytes

        if current_chunk:
            chunks.append(separator.join(current_chunk))

        # 发送每个分块
        success = True
        for i, chunk in enumerate(chunks):
            if i > 0:
                time.sleep(0.5)  # 避免请求过快

            if not reply_client.send_to_chat(chat_id, chunk):
                success = False
                logger.error(f"Feishu Stream chunk {i+1}/{len(chunks)} send failed")

        return success

    def _format_report_now(self, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
        """Format current timestamp in configured/local display timezone.

        Uses ``NOTIFICATION_TIMEZONE`` or ``TZ`` when configured. On UTC cloud
        runners (e.g. GitHub Actions where host offset is 0 and neither env var
        is set), defaults to ``Asia/Taipei`` to stay consistent with the
        historical signal comparison table.
        """
        import os
        from datetime import timedelta
        from zoneinfo import ZoneInfo

        cfg = getattr(self, "_config", None)
        tz_name = (
            str(getattr(cfg, "notification_timezone", "") or "").strip()
            or (os.getenv("NOTIFICATION_TIMEZONE") or "").strip()
            or (os.getenv("TZ") or "").strip()
        )
        if tz_name:
            try:
                return datetime.now(ZoneInfo(tz_name)).strftime(fmt)
            except Exception:
                pass
        local_now = datetime.now().astimezone()
        if local_now.utcoffset() == timedelta(0):
            try:
                return local_now.astimezone(ZoneInfo("Asia/Taipei")).strftime(fmt)
            except Exception:
                pass
        return local_now.strftime(fmt)

    def generate_daily_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None
    ) -> str:
        """
        生成 Markdown 格式的日报（详细版）

        Args:
            results: 分析结果列表
            report_date: 报告日期（默认今天）

        Returns:
            Markdown 格式的日报内容
        """
        if report_date is None:
            report_date = self._format_report_now('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        # 标题
        report_lines = [
            f"# 📅 {report_date} {labels['report_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit']} | "
            f"{labels['generated_at_label']}：{self._format_report_now('%H:%M:%S')}",
        ]
        self._append_market_status_line(report_lines, results, report_language)
        report_lines.extend(["---", ""])

        # 按评分排序（高分在前）
        sorted_results = sorted(
            results,
            key=lambda x: x.sentiment_score,
            reverse=True
        )

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        avg_score = sum(r.sentiment_score for r in results) / len(results) if results else 0

        report_lines.extend([
            f"## 📊 {labels['summary_heading']}",
            "",
            "| 指标 | 数值 |",
            "|------|------|",
            f"| 🟢 {labels['buy_label']} | **{buy_count}** {labels['stock_unit_compact']} |",
            f"| 🟡 {labels['watch_label']} | **{hold_count}** {labels['stock_unit_compact']} |",
            f"| 🔴 {labels['sell_label']} | **{sell_count}** {labels['stock_unit_compact']} |",
            f"| 📈 {labels['avg_score_label']} | **{avg_score:.1f}** |",
            "",
            "---",
            "",
        ])

        # Issue #262: summary_only 时仅输出摘要，跳过个股详情
        if self._report_summary_only:
            report_lines.extend([f"## 📊 {labels['summary_heading']}", ""])
            for r in sorted_results:
                signal_text, emoji, _ = self._get_signal_level(r)
                report_lines.append(
                    f"{emoji} **{self._get_display_name(r, report_language)}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                news_disclosure = self._empty_news_disclosure(r, report_language)
                if news_disclosure:
                    report_lines.append(news_disclosure)
        else:
            report_lines.extend([f"## 📈 {labels['report_title']}", ""])
            # 逐个股票的详细分析
            for result in sorted_results:
                signal_text, emoji, _ = self._get_signal_level(result)
                confidence_stars = result.get_confidence_stars() if hasattr(result, 'get_confidence_stars') else '⭐⭐'

                report_lines.extend([
                    f"### {emoji} {self._get_display_name(result, report_language)} ({result.code})",
                    "",
                    f"**{labels['action_advice_label']}：{signal_text}** | "
                    f"**{labels['score_label']}：{result.sentiment_score}** | "
                    f"**{labels['trend_label']}：{localize_trend_prediction(result.trend_prediction, report_language)}** | "
                    f"**Confidence：{confidence_stars}**",
                    "",
                ])
                self._append_market_snapshot(report_lines, result)

                # 核心看点
                if hasattr(result, 'key_points') and result.key_points:
                    report_lines.extend([
                        f"**🎯 核心看点**：{result.key_points}",
                        "",
                    ])

                # 买入/卖出理由
                if hasattr(result, 'buy_reason') and result.buy_reason:
                    report_lines.extend([
                        f"**💡 操作理由**：{result.buy_reason}",
                        "",
                    ])

                # 走势分析
                if hasattr(result, 'trend_analysis') and result.trend_analysis:
                    report_lines.extend([
                        "#### 📉 走势分析",
                        f"{result.trend_analysis}",
                        "",
                    ])

                # 短期/中期展望
                outlook_lines = []
                if hasattr(result, 'short_term_outlook') and result.short_term_outlook:
                    outlook_lines.append(f"- **短期（1-3日）**：{result.short_term_outlook}")
                if hasattr(result, 'medium_term_outlook') and result.medium_term_outlook:
                    outlook_lines.append(f"- **中期（1-2周）**：{result.medium_term_outlook}")
                if outlook_lines:
                    report_lines.extend([
                        "#### 🔮 市场展望",
                        *outlook_lines,
                        "",
                    ])

                # 技术面分析
                tech_lines = []
                if result.technical_analysis:
                    tech_lines.append(f"**综合**：{result.technical_analysis}")
                if hasattr(result, 'ma_analysis') and result.ma_analysis:
                    tech_lines.append(f"**均线**：{result.ma_analysis}")
                if hasattr(result, 'volume_analysis') and result.volume_analysis:
                    tech_lines.append(f"**量能**：{result.volume_analysis}")
                if hasattr(result, 'pattern_analysis') and result.pattern_analysis:
                    tech_lines.append(f"**形态**：{result.pattern_analysis}")
                if tech_lines:
                    report_lines.extend([
                        "#### 📊 技术面分析",
                        *tech_lines,
                        "",
                    ])

                # 基本面分析
                fund_lines = []
                if hasattr(result, 'fundamental_analysis') and result.fundamental_analysis:
                    fund_lines.append(result.fundamental_analysis)
                if hasattr(result, 'sector_position') and result.sector_position:
                    fund_lines.append(f"**板块地位**：{result.sector_position}")
                if hasattr(result, 'company_highlights') and result.company_highlights:
                    fund_lines.append(f"**公司亮点**：{result.company_highlights}")
                if fund_lines:
                    report_lines.extend([
                        "#### 🏢 基本面分析",
                        *fund_lines,
                        "",
                    ])

                # 消息面/情绪面
                news_lines = []
                if result.news_summary:
                    news_lines.append(f"**新闻摘要**：{result.news_summary}")
                if hasattr(result, 'market_sentiment') and result.market_sentiment:
                    news_lines.append(f"**市场情绪**：{result.market_sentiment}")
                if hasattr(result, 'hot_topics') and result.hot_topics:
                    news_lines.append(f"**相关热点**：{result.hot_topics}")
                news_disclosure = self._empty_news_disclosure(result, report_language)
                if news_lines or news_disclosure:
                    report_lines.append("#### 📰 消息面/情绪面")
                    if news_disclosure:
                        report_lines.append(news_disclosure)
                    report_lines.extend(news_lines)
                    report_lines.append("")

                # 综合分析
                if result.analysis_summary:
                    report_lines.extend([
                        "#### 📝 综合分析",
                        result.analysis_summary,
                        "",
                    ])

                # 风险提示
                if hasattr(result, 'risk_warning') and result.risk_warning:
                    report_lines.extend([
                        f"⚠️ **风险提示**：{result.risk_warning}",
                        "",
                    ])

                # 数据来源说明
                if hasattr(result, 'search_performed') and result.search_performed:
                    report_lines.append("*🔍 已执行联网搜索*")
                self._append_data_sources_line(report_lines, result, labels)

                # 错误信息（如果有）
                if not result.success and result.error_message:
                    report_lines.extend([
                        "",
                        f"❌ **分析异常**：{result.error_message[:100]}",
                    ])

                report_lines.extend([
                    "",
                    "---",
                    "",
                ])

        # 底部信息（去除免责声明）
        report_lines.extend([
            "",
            f"*{labels['generated_at_label']}：{self._format_report_now('%Y-%m-%d %H:%M:%S')}*",
        ])

        return "\n".join(report_lines)

    @staticmethod
    def _escape_md(name: str) -> str:
        """Escape markdown special characters in stock names (e.g. *ST → \\*ST)."""
        return name.replace('*', r'\*') if name else name

    @staticmethod
    def _strip_redundant_prefix(value: Any, prefixes: Tuple[str, ...]) -> str:
        """Remove a duplicated leading label prefix (e.g. '空仓者建议：') when already rendered by the field label."""
        if value is None:
            return 'N/A'
        text = str(value).strip()
        if not text or text == 'N/A':
            return text
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix.lower()):
                remainder = text[len(prefix):].lstrip()
                if not remainder.startswith((":", "：")):
                    continue
                stripped = remainder.lstrip(" ：:").strip()
                if stripped:
                    return stripped
        return text

    @staticmethod
    def _clean_sniper_value(value: Any) -> str:
        """Normalize sniper point values and remove redundant label prefixes."""
        if value is None:
            return 'N/A'
        if isinstance(value, (int, float)):
            return str(value)
        if not isinstance(value, str):
            return str(value)
        text = value.strip()
        if not text or text == 'N/A':
            return text
        prefixes = (
            '理想买入点：', '理想买入点:', '理想買入點：', '理想買入點:',
            '理想入场位：', '理想入场位:', '理想入場位：', '理想入場位:',
            '第一买入点：', '第一买入点:', '第一買入點：', '第一買入點:',
            '次优买入点：', '次优买入点:', '次優買入點：', '次優買入點:',
            '次优入场位：', '次优入场位:', '次優入場位：', '次優入場位:',
            '第二买入点：', '第二买入点:', '第二買入點：', '第二買入點:',
            '止损位：', '止损位:', '止損位：', '止損位:',
            '止损价：', '止损价:', '止損價：', '止損價:',
            '目标位：', '目标位:', '目標位：', '目標位:',
            '目标价：', '目标价:', '目標價：', '目標價:',
            '止盈位：', '止盈位:', '止盈价：', '止盈價：',
            'Ideal Entry:', 'Secondary Entry:', 'Stop Loss:', 'Take Profit:', 'Target:',
        )
        lowered = text.lower()
        for prefix in prefixes:
            if lowered.startswith(prefix.lower()):
                stripped = text[len(prefix):].strip()
                return stripped or text
        return text

    @staticmethod
    def _phase_decision_list(value: Any) -> List[str]:
        if not isinstance(value, list):
            return []
        return [str(item).strip() for item in value if str(item).strip()]

    @classmethod
    def _phase_decision_has_content(cls, phase_decision: Dict[str, Any]) -> bool:
        text_keys = (
            "action_window",
            "immediate_action",
            "next_check_time",
            "confidence_reason",
        )
        if any(str(phase_decision.get(key) or "").strip() for key in text_keys):
            return True
        return bool(
            cls._phase_decision_list(phase_decision.get("watch_conditions"))
            or cls._phase_decision_list(phase_decision.get("data_limitations"))
        )

    def _append_phase_decision_block(
        self,
        report_lines: List[str],
        dashboard: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        phase_decision = dashboard.get("phase_decision") if dashboard else None
        if not isinstance(phase_decision, dict):
            return
        if not self._phase_decision_has_content(phase_decision):
            return

        watch_conditions = self._phase_decision_list(phase_decision.get("watch_conditions"))
        data_limitations = self._phase_decision_list(phase_decision.get("data_limitations"))

        report_lines.extend([
            f"### 🛡️ {labels['phase_decision_heading']}",
            "",
            f"| {labels['action_window_label']} | {labels['immediate_action_label']} | {labels['next_check_time_label']} |",
            "|---------|---------|---------|",
            f"| {phase_decision.get('action_window') or 'N/A'} | "
            f"{phase_decision.get('immediate_action') or 'N/A'} | "
            f"{phase_decision.get('next_check_time') or 'N/A'} |",
            "",
        ])

        if watch_conditions:
            report_lines.append(f"**{labels['watch_conditions_label']}**:")
            for condition in watch_conditions:
                report_lines.append(f"- {condition}")
            report_lines.append("")

        confidence_reason = str(phase_decision.get("confidence_reason") or "").strip()
        if confidence_reason:
            report_lines.extend([
                f"**{labels['confidence_reason_label']}**: {confidence_reason}",
                "",
            ])

        if data_limitations:
            report_lines.append(f"**{labels['data_limitations_label']}**:")
            for limitation in data_limitations:
                report_lines.append(f"- {limitation}")
            report_lines.append("")

    def _get_display_operation_advice(
        self,
        result: AnalysisResult,
        report_language: Optional[str] = None,
    ) -> str:
        return display_operation_advice_for_result(
            result,
            report_language=report_language or self._get_report_language(result),
        )

    def _count_display_decisions(
        self,
        results: List[AnalysisResult],
        report_language: Optional[str] = None,
    ) -> Tuple[int, int, int]:
        language = report_language or self._get_report_language(results)
        buckets = [
            display_decision_type_for_result(result, report_language=language)
            for result in results
        ]
        buy_count = sum(1 for bucket in buckets if bucket == "buy")
        sell_count = sum(1 for bucket in buckets if bucket == "sell")
        hold_count = len(buckets) - buy_count - sell_count
        return buy_count, sell_count, hold_count

    def _get_signal_level(self, result: AnalysisResult) -> tuple:
        """Get display text and signal metadata from the resolved action."""
        report_language = self._get_report_language(result)
        display_fields = display_action_fields_for_result(
            result,
            report_language=report_language,
        )
        signal_advice = {
            "buy": "buy",
            "add": "buy",
            "hold": "hold",
            "reduce": "reduce",
            "sell": "sell",
            "watch": "watch",
            "avoid": "hold",
            "alert": "sell",
        }.get(display_fields["action"])
        _, emoji, signal_tag = get_signal_level(
            signal_advice or self._get_display_operation_advice(result, report_language),
            result.sentiment_score,
            report_language,
        )
        return (
            self._get_display_operation_advice(result, report_language),
            emoji,
            signal_tag,
        )

    def generate_dashboard_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None
    ) -> str:
        """
        生成决策仪表盘格式的日报（详细版）

        格式：市场概览 + 重要信息 + 核心结论 + 数据透视 + 作战计划

        Args:
            results: 分析结果列表
            report_date: 报告日期（默认今天）

        Returns:
            Markdown 格式的决策仪表盘日报
        """
        config = get_config()
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        def _nlabel(en: str, zh: str, ko: str) -> str:
            if report_language == "en":
                return en
            if report_language == "ko":
                return ko
            return zh

        reason_label = _nlabel("Rationale", "操作理由", "판단 근거")
        risk_warning_label = _nlabel("Risk Warning", "风险提示", "리스크 경고")
        technical_heading = _nlabel("Technicals", "技术面", "기술적 분석")
        ma_label = _nlabel("Moving Averages", "均线", "이동평균")
        volume_analysis_label = _nlabel("Volume", "量能", "거래량")
        news_heading = _nlabel("News Flow", "消息面", "뉴스 흐름")
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='markdown',
                results=results,
                report_date=report_date,
                summary_only=self._report_summary_only,
                extra_context={
                    **self._get_history_compare_context(results),
                    "report_language": report_language,
                },
            )
            if out:
                return out

        if report_date is None:
            report_date = datetime.now().strftime('%Y-%m-%d')

        history_by_code = self._get_history_compare_context(results).get("history_by_code", {})

        # 按评分排序（高分在前）
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)

        report_lines = [
            f"# 🎯 {report_date} {labels['dashboard_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count}",
        ]
        self._append_market_status_line(report_lines, results, report_language)

        # === 新增：15 秒重点异动导读（仅在有信号翻倍/大幅评分跳动/事件倒数/触发价位时渲染）===
        highlight_codes: set[str] = set()
        if results:
            highlight_codes = self._append_actionable_highlights(
                report_lines, sorted_results, history_by_code, report_language
            )

        # === 新增：分析结果摘要 (Issue #112) ===
        if results:
            report_lines.extend([
                f"## 📊 {labels['summary_heading']}",
                "",
            ])
            for r in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(r)
                display_name = self._get_display_name(r, report_language)
                report_lines.append(
                    f"{signal_emoji} **{display_name}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                if self._report_summary_only:
                    news_disclosure = self._empty_news_disclosure(r, report_language)
                    if news_disclosure:
                        report_lines.append(news_disclosure)
                    self._append_data_sources_line(report_lines, r, labels)
            report_lines.extend([
                "",
                "---",
                "",
            ])

        # 逐个股票的决策仪表盘（Issue #262: summary_only 时跳过详情）
        if not self._report_summary_only:
            compact_enabled = bool(
                getattr(
                    getattr(self, "_config", None),
                    "report_compact_unchanged",
                    getattr(config, "report_compact_unchanged", False),
                )
            )
            full_results: List[AnalysisResult] = []
            compact_results: List[AnalysisResult] = []
            for r in sorted_results:
                if compact_enabled and len(sorted_results) > 1 and self._should_collapse_unchanged_stock(
                    r,
                    history_by_code=history_by_code,
                    highlight_codes=highlight_codes,
                    report_language=report_language,
                ):
                    compact_results.append(r)
                else:
                    full_results.append(r)

            for result in full_results:
                signal_text, signal_emoji, signal_tag = self._get_signal_level(result)
                dashboard = result.dashboard if hasattr(result, 'dashboard') and result.dashboard else {}

                # 股票名称（优先使用 dashboard 或 result 中的名称，转义 *ST 等特殊字符）
                stock_name = self._get_display_name(result, report_language)

                report_lines.extend([
                    f"## {signal_emoji} {stock_name} ({result.code})",
                    "",
                ])
                # ========== 舆情与基本面概览（放在最前面）==========
                intel = dashboard.get('intelligence', {}) if dashboard else {}
                if intel:
                    report_lines.extend([
                        f"### 📰 {labels['info_heading']}",
                        "",
                    ])
                    # 舆情情绪总结
                    if intel.get('sentiment_summary'):
                        report_lines.append(f"**💭 {labels['sentiment_summary_label']}**: {intel['sentiment_summary']}")
                    # 业绩预期
                    if intel.get('earnings_outlook'):
                        report_lines.append(f"**📊 {labels['earnings_outlook_label']}**: {intel['earnings_outlook']}")
                    # 风险警报（醒目显示）
                    risk_alerts = intel.get('risk_alerts', [])
                    if risk_alerts:
                        report_lines.append("")
                        report_lines.append(f"**🚨 {labels['risk_alerts_label']}**:")
                        for alert in risk_alerts:
                            report_lines.append(f"- {alert}")
                    # 利好催化
                    catalysts = intel.get('positive_catalysts', [])
                    if catalysts:
                        report_lines.append("")
                        report_lines.append(f"**✨ {labels['positive_catalysts_label']}**:")
                        for cat in catalysts:
                            report_lines.append(f"- {cat}")
                    # 最新消息
                    if intel.get('latest_news'):
                        report_lines.append("")
                        report_lines.append(f"**📢 {labels['latest_news_label']}**: {intel['latest_news']}")
                    report_lines.append("")

                # ========== 核心结论 ==========
                core = dashboard.get('core_conclusion', {}) if dashboard else {}
                one_sentence = core.get('one_sentence', result.analysis_summary)
                pos_advice = core.get('position_advice', {}) if isinstance(core, dict) else {}
                if (
                    isinstance(one_sentence, str)
                    and one_sentence.strip().lower() in {"观望", "觀望", "watch", "관망"}
                ):
                    caution_prefix = (
                        "[Cautious market] "
                        if report_language == "en"
                        else ("【大盘偏谨慎】" if report_language == "zh" else "[시장 신중] ")
                    )
                    phase_dec = dashboard.get("phase_decision") if isinstance(dashboard, dict) else None
                    lims = phase_dec.get("data_limitations") if isinstance(phase_dec, dict) else None
                    was_market_softened = isinstance(lims, list) and any(
                        any(
                            k in str(item).lower()
                            for k in (
                                "大盘环境偏谨慎",
                                "market context is conservative",
                                "시장 환경이 보수적",
                                "시장 환경이 신중",
                            )
                        )
                        for item in lims
                    )
                    if was_market_softened:
                        softened_fallback = (
                            str(pos_advice.get("no_position") or "").strip()
                            if isinstance(pos_advice, dict)
                            else ""
                        )
                        if not softened_fallback:
                            softened_fallback = (
                                "Buy signal softened to Watch; hold off on new entries until market risk eases."
                                if report_language == "en"
                                else (
                                    "매수 신호가 관망으로 완화되었습니다. 시장 위험 완화 전까지 신규 진입을 보류하세요."
                                    if report_language == "ko"
                                    else "原买入信号已软化为观望，暂不开新仓，等待风险缓解或确认信号。"
                                )
                            )
                        one_sentence = (
                            softened_fallback
                            if softened_fallback.startswith(caution_prefix)
                            else f"{caution_prefix}{softened_fallback}"
                        )
                    elif (
                        isinstance(getattr(result, "analysis_summary", None), str)
                        and result.analysis_summary.strip()
                        and result.analysis_summary.strip().lower() not in {"观望", "觀望", "watch", "관망"}
                    ):
                        one_sentence = result.analysis_summary.strip()
                time_sense = core.get('time_sensitivity', labels['default_time_sensitivity'])

                report_lines.extend([
                    f"### 📌 {labels['core_conclusion_heading']}",
                    "",
                    f"**{signal_emoji} {signal_text}** | {localize_trend_prediction(result.trend_prediction, report_language)}",
                    "",
                    f"> **{labels['one_sentence_label']}**: {one_sentence}",
                    "",
                    f"⏰ **{labels['time_sensitivity_label']}**: {time_sense}",
                    "",
                ])
                self._append_user_holding_callout(report_lines, dashboard, report_language)
                self._append_trailing_stop_callout(report_lines, dashboard, report_language)
                # 持仓分类建议（若已配置 MY_HOLDINGS，仅显示当前持股对应的持仓/空仓建议以减少干扰）
                if pos_advice:
                    uh = dashboard.get('user_holding') if isinstance(dashboard, dict) else None
                    uh_configured = isinstance(uh, dict) and bool(uh.get('configured'))
                    uh_is_held = bool(uh.get('is_held')) if uh_configured else False
                    advice_rows: List[str] = []
                    if not uh_configured or not uh_is_held:
                        no_pos_txt = self._strip_redundant_prefix(
                            pos_advice.get('no_position', self._get_display_operation_advice(result, report_language)),
                            ('空仓者建议', '空倉者建議', '空仓建议', '空倉建議', 'No Position', 'Advice for those without a position'),
                        )
                        advice_rows.append(
                            f"| 🆕 **{labels['no_position_label']}** | {no_pos_txt} |"
                        )
                    if not uh_configured or uh_is_held:
                        has_pos_txt = self._strip_redundant_prefix(
                            pos_advice.get('has_position', labels['continue_holding']),
                            ('持仓者建议', '持倉者建議', '持仓建议', '持倉建議', 'Holding', 'Advice for holders'),
                        )
                        advice_rows.append(
                            f"| 💼 **{labels['has_position_label']}** | {has_pos_txt} |"
                        )
                    if advice_rows:
                        report_lines.extend([
                            f"| {labels['position_status_label']} | {labels['action_advice_label']} |",
                            "|---------|---------|",
                            *advice_rows,
                            "",
                        ])

                self._append_market_snapshot(report_lines, result)

                # ========== 数据透视 ==========
                data_persp = dashboard.get('data_perspective', {}) if dashboard else {}
                if data_persp:
                    trend_data = data_persp.get('trend_status', {})
                    price_data = data_persp.get('price_position', {})
                    vol_data = data_persp.get('volume_analysis', {})
                    chip_data = data_persp.get('chip_structure', {})

                    report_lines.extend([
                        f"### 📊 {labels['data_perspective_heading']}",
                        "",
                    ])
                    # 趋势状态
                    if trend_data:
                        is_bullish = (
                            f"✅ {labels['yes_label']}"
                            if trend_data.get('is_bullish', False)
                            else f"❌ {labels['no_label']}"
                        )
                        report_lines.extend([
                            f"**{labels['ma_alignment_label']}**: {trend_data.get('ma_alignment', 'N/A')} | "
                            f"{labels['bullish_alignment_label']}: {is_bullish} | "
                            f"{labels['trend_strength_label']}: {trend_data.get('trend_score', 'N/A')}/100",
                            "",
                        ])
                    # 价格位置
                    if price_data:
                        def _fmt_price_metric(val: Any) -> Any:
                            if isinstance(val, bool):
                                return val
                            if isinstance(val, float):
                                return f"{val:.2f}"
                            if isinstance(val, str):
                                s = val.strip()
                                if "." in s and len(s.split(".", 1)[1]) > 2:
                                    try:
                                        return f"{float(s):.2f}"
                                    except ValueError:
                                        return s
                                return s or "N/A"
                            return val if val is not None else "N/A"

                        bias_status = price_data.get('bias_status', 'N/A')
                        report_lines.extend([
                            f"| {labels['price_metrics_label']} | {labels['current_price_label']} |",
                            "|---------|------|",
                            f"| {labels['current_price_label']} | {_fmt_price_metric(price_data.get('current_price', 'N/A'))} |",
                            f"| {labels['ma5_label']} | {_fmt_price_metric(price_data.get('ma5', 'N/A'))} |",
                            f"| {labels['ma10_label']} | {_fmt_price_metric(price_data.get('ma10', 'N/A'))} |",
                            f"| {labels['ma20_label']} | {_fmt_price_metric(price_data.get('ma20', 'N/A'))} |",
                            f"| {labels['bias_ma5_label']} | {_fmt_price_metric(price_data.get('bias_ma5', 'N/A'))}% {bias_status} |",
                            f"| {labels['support_level_label']} | {_fmt_price_metric(price_data.get('support_level', 'N/A'))} |",
                            f"| {labels['resistance_level_label']} | {_fmt_price_metric(price_data.get('resistance_level', 'N/A'))} |",
                            "",
                        ])
                    # 量能分析
                    if vol_data:
                        raw_turnover = vol_data.get('turnover_rate', 'N/A')
                        turnover_str = str(raw_turnover).strip() if raw_turnover is not None else 'N/A'
                        if not turnover_str:
                            turnover_str = 'N/A'
                        snap_turnover = (
                            result.market_snapshot.get('turnover_rate')
                            if isinstance(getattr(result, 'market_snapshot', None), dict)
                            else None
                        )
                        snap_turnover_missing = snap_turnover in (None, '', 'N/A')
                        if turnover_str.endswith('%'):
                            turnover_display = turnover_str
                            try:
                                if snap_turnover_missing and float(turnover_str[:-1].strip()) == 0.0:
                                    turnover_display = 'N/A'
                            except (TypeError, ValueError):
                                pass
                        else:
                            try:
                                parsed_turn = float(turnover_str)
                                if snap_turnover_missing and parsed_turn == 0.0:
                                    turnover_display = 'N/A'
                                else:
                                    turnover_display = f"{turnover_str}%"
                            except (TypeError, ValueError):
                                turnover_display = turnover_str
                        report_lines.extend([
                            f"**{labels['volume_label']}**: {labels['volume_ratio_label']} {vol_data.get('volume_ratio', 'N/A')} ({vol_data.get('volume_status', '')}) | "
                            f"{labels['turnover_rate_label']} {turnover_display}",
                            f"💡 *{vol_data.get('volume_meaning', '')}*",
                            "",
                        ])
                    # 筹码结构
                    if chip_data:
                        if is_chip_structure_unavailable(chip_data):
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {get_chip_unavailable_reason(chip_data, report_language)}",
                                "",
                            ])
                        else:
                            chip_health = localize_chip_health(chip_data.get('chip_health', 'N/A'), report_language)
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {chip_data.get('profit_ratio', 'N/A')} | {chip_data.get('avg_cost', 'N/A')} | "
                                f"{chip_data.get('concentration', 'N/A')} {chip_health}",
                                "",
                            ])
                    else:
                        chip_unavailable_reason = get_chip_unavailable_reason(data_persp, report_language)
                        if chip_unavailable_reason:
                            report_lines.extend([
                                f"**{labels['chip_label']}**: {chip_unavailable_reason}",
                                "",
                            ])

                self._append_phase_decision_block(report_lines, dashboard, labels)

                # ========== 作战计划 ==========
                battle = dashboard.get('battle_plan', {}) if dashboard else {}
                if battle:
                    report_lines.extend([
                        f"### 🎯 {labels['battle_plan_heading']}",
                        "",
                    ])
                    # 狙击点位
                    sniper = battle.get('sniper_points', {})
                    if sniper:
                        report_lines.extend([
                            f"**📍 {labels['action_points_heading']}**",
                            "",
                            f"| {labels['action_points_heading']} | {labels['current_price_label']} |",
                            "|---------|------|",
                            f"| 🎯 {labels['ideal_buy_label']} | {self._clean_sniper_value(sniper.get('ideal_buy', 'N/A'))} |",
                            f"| 🔵 {labels['secondary_buy_label']} | {self._clean_sniper_value(sniper.get('secondary_buy', 'N/A'))} |",
                            f"| 🛑 {labels['stop_loss_label']} | {self._clean_sniper_value(sniper.get('stop_loss', 'N/A'))} |",
                            f"| 🎊 {labels['take_profit_label']} | {self._clean_sniper_value(sniper.get('take_profit', 'N/A'))} |",
                            "",
                        ])
                    # 仓位策略
                    position = battle.get('position_strategy', {})
                    if position:
                        sugg_pos = self._strip_redundant_prefix(
                            position.get('suggested_position', 'N/A'),
                            ('建议仓位', '建議倉位', '仓位建议', '倉位建議', 'Suggested Position'),
                        )
                        entry_plan = self._strip_redundant_prefix(
                            position.get('entry_plan', 'N/A'),
                            ('分批建仓策略', '分批建倉策略', '建仓策略', '建倉策略', 'Entry Plan'),
                        )
                        risk_ctrl = self._strip_redundant_prefix(
                            position.get('risk_control', 'N/A'),
                            ('风控策略', '風控策略', '风控建议', '風控建議', 'Risk Control'),
                        )
                        report_lines.extend([
                            f"**💰 {labels['suggested_position_label']}**: {sugg_pos}",
                            f"- {labels['entry_plan_label']}: {entry_plan}",
                            f"- {labels['risk_control_label']}: {risk_ctrl}",
                            "",
                        ])
                    # 检查清单
                    checklist = battle.get('action_checklist', []) if battle else []
                    if checklist:
                        report_lines.extend([
                            f"**✅ {labels['checklist_heading']}**",
                            "",
                        ])
                        for item in checklist:
                            report_lines.append(f"- {item}")
                        report_lines.append("")

                # ========== 信号归因分析 ==========
                signal_attr = dashboard.get('signal_attribution', {}) if dashboard else {}
                if signal_attribution_has_content(signal_attr):
                    report_lines.extend([
                        f"### 🎯 {labels['signal_attribution_heading']}",
                        "",
                    ])
                    weight_items = signal_attribution_weight_items(signal_attr)
                    if weight_items:
                        report_lines.append(f"**{labels['attribution_weights_label']}**:")
                        weight_labels = {
                            "technical_indicators": ("📈", labels['technical_indicators_label']),
                            "news_sentiment": ("📰", labels['news_sentiment_label']),
                            "fundamentals": ("📊", labels['fundamentals_label']),
                            "market_conditions": ("🌐", labels['market_conditions_label']),
                        }
                        for key, value in weight_items:
                            icon, label = weight_labels[key]
                            report_lines.append(f"- {icon} {label}: {value}%")
                        report_lines.append("")

                    # 最强信号
                    if signal_attr.get('strongest_bullish_signal'):
                        report_lines.append(f"**🐂 {labels['strongest_bullish_signal_label']}**: {signal_attr['strongest_bullish_signal']}")
                    if signal_attr.get('strongest_bearish_signal'):
                        report_lines.append(f"**🐻 {labels['strongest_bearish_signal_label']}**: {signal_attr['strongest_bearish_signal']}")
                    report_lines.append("")

                # ========== 多策略综合 ==========
                strategy_synthesis = normalize_strategy_synthesis_payload(
                    dashboard.get('strategy_synthesis') if dashboard else None
                )
                _append_strategy_synthesis_block(report_lines, strategy_synthesis, labels, report_language)

                # 财务摘要 / 股东回报 / 关联板块（数据缺失时自动隐藏对应小节）
                self._append_fundamental_blocks(report_lines, result)

                # 历史信号对比（当 REPORT_HISTORY_COMPARE_N > 0 且存在历史记录时自动显示）
                self._append_history_comparison(
                    report_lines,
                    result,
                    history_by_code.get(result.code, []),
                    labels,
                    report_language,
                )

                # 如果没有 dashboard，显示传统格式
                if not dashboard:
                    # 操作理由
                    if result.buy_reason:
                        report_lines.extend([
                            f"**💡 {reason_label}**: {result.buy_reason}",
                            "",
                        ])
                    # 风险提示
                    if result.risk_warning:
                        report_lines.extend([
                            f"**⚠️ {risk_warning_label}**: {result.risk_warning}",
                            "",
                        ])
                    # 技术面分析
                    if result.ma_analysis or result.volume_analysis:
                        report_lines.extend([
                            f"### 📊 {technical_heading}",
                            "",
                        ])
                        if result.ma_analysis:
                            report_lines.append(f"**{ma_label}**: {result.ma_analysis}")
                        if result.volume_analysis:
                            report_lines.append(f"**{volume_analysis_label}**: {result.volume_analysis}")
                        report_lines.append("")
                    # 消息面
                    news_disclosure = self._empty_news_disclosure(result, report_language)
                    if result.news_summary or news_disclosure:
                        report_lines.append(f"### 📰 {news_heading}")
                        if news_disclosure:
                            report_lines.append(news_disclosure)
                        if result.news_summary:
                            report_lines.append(f"{result.news_summary}")
                        report_lines.append("")

                if self._append_data_sources_line(report_lines, result, labels):
                    report_lines.append("")

                report_lines.extend([
                    "---",
                    "",
                ])

            if compact_results:
                self._append_compact_unchanged_section(
                    report_lines,
                    compact_results,
                    history_by_code=history_by_code,
                    labels=labels,
                    report_language=report_language,
                )

        self._append_weekly_strategy_scorecard(report_lines, report_date, report_language, results=results)

        # 底部（去除免责声明）
        report_lines.extend([
            "",
            f"*{labels['generated_at_label']}：{self._format_report_now('%Y-%m-%d %H:%M:%S')}*",
        ])
        models = self._collect_models_used(results)
        if models:
            report_lines.append(f"*{labels['analysis_model_label']}：{', '.join(models)}*")

        return "\n".join(report_lines)

    def generate_wechat_dashboard(self, results: List[AnalysisResult]) -> str:
        """
        生成企业微信决策仪表盘精简版（控制在4000字符内）

        只保留核心结论和狙击点位

        Args:
            results: 分析结果列表

        Returns:
            精简版决策仪表盘
        """
        config = get_config()
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='wechat',
                results=results,
                report_date=datetime.now().strftime('%Y-%m-%d'),
                summary_only=self._report_summary_only,
                extra_context={"report_language": report_language},
            )
            if out:
                return out

        report_date = datetime.now().strftime('%Y-%m-%d')

        # 按评分排序
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)

        lines = [
            f"## 🎯 {report_date} {labels['dashboard_title']}",
            "",
            f"> {len(results)} {labels['stock_unit']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count}",
        ]
        self._append_market_status_line(lines, results, report_language)

        # Issue #262: summary_only 时仅输出摘要列表
        if self._report_summary_only:
            lines.append(f"**📊 {labels['summary_heading']}**")
            lines.append("")
            for r in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(r)
                stock_name = self._get_display_name(r, report_language)
                lines.append(
                    f"{signal_emoji} **{stock_name}({r.code})**: "
                    f"{signal_text} | "
                    f"{labels['score_label']} {r.sentiment_score} | "
                    f"{localize_trend_prediction(r.trend_prediction, report_language)}"
                )
                news_disclosure = self._empty_news_disclosure(r, report_language)
                if news_disclosure:
                    lines.append(news_disclosure)
        else:
            for result in sorted_results:
                signal_text, signal_emoji, _ = self._get_signal_level(result)
                dashboard = result.dashboard if hasattr(result, 'dashboard') and result.dashboard else {}
                core = dashboard.get('core_conclusion', {}) if dashboard else {}
                battle = dashboard.get('battle_plan', {}) if dashboard else {}
                intel = dashboard.get('intelligence', {}) if dashboard else {}

                # 股票名称
                stock_name = self._get_display_name(result, report_language)

                # 标题行：信号等级 + 股票名称
                lines.append(f"### {signal_emoji} **{signal_text}** | {stock_name}({result.code})")
                lines.append("")

                # 核心决策（一句话）
                one_sentence = core.get('one_sentence', result.analysis_summary) if core else result.analysis_summary
                if one_sentence:
                    lines.append(f"📌 **{one_sentence[:80]}**")
                    lines.append("")
                # 重要信息区（舆情+基本面）
                info_lines = []

                # 新闻零命中时必须披露，否则企业微信这一路会静默省略
                news_disclosure = self._empty_news_disclosure(result, report_language)
                if news_disclosure:
                    info_lines.append(news_disclosure)

                # 业绩预期
                if intel.get('earnings_outlook'):
                    outlook = str(intel['earnings_outlook'])[:60]
                    info_lines.append(f"📊 {labels['earnings_outlook_label']}: {outlook}")
                if intel.get('sentiment_summary'):
                    sentiment = str(intel['sentiment_summary'])[:50]
                    info_lines.append(f"💭 {labels['sentiment_summary_label']}: {sentiment}")
                if info_lines:
                    lines.extend(info_lines)
                    lines.append("")

                # 风险警报（最重要，醒目显示）
                risks = intel.get('risk_alerts', []) if intel else []
                if risks:
                    lines.append(f"🚨 **{labels['risk_alerts_label']}**:")
                    for risk in risks[:2]:  # 最多显示2条
                        risk_str = str(risk)
                        risk_text = risk_str[:50] + "..." if len(risk_str) > 50 else risk_str
                        lines.append(f"   • {risk_text}")
                    lines.append("")

                # 利好催化
                catalysts = intel.get('positive_catalysts', []) if intel else []
                if catalysts:
                    lines.append(f"✨ **{labels['positive_catalysts_label']}**:")
                    for cat in catalysts[:2]:  # 最多显示2条
                        cat_str = str(cat)
                        cat_text = cat_str[:50] + "..." if len(cat_str) > 50 else cat_str
                        lines.append(f"   • {cat_text}")
                    lines.append("")

                # 狙击点位
                sniper = battle.get('sniper_points', {}) if battle else {}
                if sniper:
                    ideal_buy = str(sniper.get('ideal_buy', ''))
                    stop_loss = str(sniper.get('stop_loss', ''))
                    take_profit = str(sniper.get('take_profit', ''))
                    points = []
                    if ideal_buy:
                        points.append(f"🎯{labels['ideal_buy_label']}:{ideal_buy[:15]}")
                    if stop_loss:
                        points.append(f"🛑{labels['stop_loss_label']}:{stop_loss[:15]}")
                    if take_profit:
                        points.append(f"🎊{labels['take_profit_label']}:{take_profit[:15]}")
                    if points:
                        lines.append(" | ".join(points))
                        lines.append("")

                # 持仓建议（已配置 MY_HOLDINGS 时仅显示对应状态）
                pos_advice = core.get('position_advice', {}) if core else {}
                if pos_advice:
                    uh = dashboard.get('user_holding') if isinstance(dashboard, dict) else None
                    uh_configured = isinstance(uh, dict) and bool(uh.get('configured'))
                    uh_is_held = bool(uh.get('is_held')) if uh_configured else False
                    no_pos = str(pos_advice.get('no_position', ''))
                    has_pos = str(pos_advice.get('has_position', ''))
                    if no_pos and (not uh_configured or not uh_is_held):
                        lines.append(f"🆕 {labels['no_position_label']}: {no_pos[:50]}")
                    if has_pos and (not uh_configured or uh_is_held):
                        lines.append(f"💼 {labels['has_position_label']}: {has_pos[:50]}")
                    lines.append("")

                # 多策略综合
                strategy_synthesis = normalize_strategy_synthesis_payload(
                    dashboard.get('strategy_synthesis') if dashboard else None
                )
                if strategy_synthesis:
                    lines.append(
                        f"🧩 **{labels['strategy_synthesis_heading']}**: "
                        f"{localize_strategy_signal(strategy_synthesis.get('final_signal', 'N/A'), report_language)} | "
                        f"{labels['strategy_consensus_level_label']} "
                        f"{localize_consensus_level(strategy_synthesis.get('consensus_level', 'N/A'), report_language)} | "
                        f"{labels['strategy_conflict_label']} "
                        f"{localize_conflict_severity(strategy_synthesis.get('conflict_severity', 'none'), report_language)}"
                        f"({strategy_synthesis.get('conflict_count', 0)})"
                    )
                    invalid_count = strategy_invalid_opinion_count(strategy_synthesis)
                    if invalid_count:
                        lines.append(
                            labels.get(
                                'strategy_invalid_opinions_label', ''
                            ).format(count=invalid_count)
                        )
                    summary = localize_strategy_synthesis_summary(strategy_synthesis, report_language)
                    if summary:
                        lines.append(summary[:80])
                    lines.append("")

                # 检查清单简化版
                checklist = battle.get('action_checklist', []) if battle else []
                if checklist:
                    # 只显示不通过的项目
                    failed_checks = [str(c) for c in checklist if str(c).startswith('❌') or str(c).startswith('⚠️')]
                    if failed_checks:
                        lines.append(f"**{labels['failed_checks_heading']}**:")
                        for check in failed_checks[:3]:
                            lines.append(f"   {check[:40]}")
                        lines.append("")

                lines.append("---")
                lines.append("")

        # 底部
        lines.append(f"*{labels['report_time_label']}: {self._format_report_now('%H:%M')}*")
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")

        content = "\n".join(lines)

        return content

    def generate_wechat_summary(self, results: List[AnalysisResult]) -> str:
        """
        生成企业微信精简版日报（控制在4000字符内）

        Args:
            results: 分析结果列表

        Returns:
            精简版 Markdown 内容
        """
        report_date = datetime.now().strftime('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)

        # 按评分排序
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)

        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        avg_score = sum(r.sentiment_score for r in results) / len(results) if results else 0

        lines = [
            f"## 📅 {report_date} {labels['report_title']}",
            "",
            f"> {labels['analyzed_prefix']} **{len(results)}** {labels['stock_unit_compact']} | "
            f"🟢{labels['buy_label']}:{buy_count} 🟡{labels['watch_label']}:{hold_count} 🔴{labels['sell_label']}:{sell_count} | "
            f"{labels['avg_score_label']}:{avg_score:.0f}",
        ]
        self._append_market_status_line(lines, results, report_language)

        # 每只股票精简信息（控制长度）
        for result in sorted_results:
            signal_text, emoji, _ = self._get_signal_level(result)

            # 核心信息行
            lines.append(f"### {emoji} {self._get_display_name(result, report_language)}({result.code})")
            lines.append(
                f"**{signal_text}** | "
                f"{labels['score_label']}:{result.sentiment_score} | "
                f"{localize_trend_prediction(result.trend_prediction, report_language)}"
            )
            news_disclosure = self._empty_news_disclosure(result, report_language)
            if news_disclosure:
                lines.append(news_disclosure)

            # 操作理由（截断）
            if hasattr(result, 'buy_reason') and result.buy_reason:
                reason = result.buy_reason[:80] + "..." if len(result.buy_reason) > 80 else result.buy_reason
                lines.append(f"💡 {reason}")

            # 核心看点
            if hasattr(result, 'key_points') and result.key_points:
                points = result.key_points[:60] + "..." if len(result.key_points) > 60 else result.key_points
                lines.append(f"🎯 {points}")

            # 风险提示（截断）
            if hasattr(result, 'risk_warning') and result.risk_warning:
                risk = result.risk_warning[:50] + "..." if len(result.risk_warning) > 50 else result.risk_warning
                lines.append(f"⚠️ {risk}")

            lines.append("")

        # 底部（模型行在 --- 之前，Issue #528）
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")
        lines.extend([
            "---",
            f"*{labels['not_investment_advice']}*",
            f"*{labels['details_report_hint']} reports/report_{report_date.replace('-', '')}.md*"
        ])

        content = "\n".join(lines)

        return content

    def generate_brief_report(
        self,
        results: List[AnalysisResult],
        report_date: Optional[str] = None,
    ) -> str:
        """
        Generate brief report (3-5 sentences per stock) for mobile/push.

        Args:
            results: Analysis results list (use [result] for single stock).
            report_date: Report date (default: today).

        Returns:
            Brief markdown content.
        """
        if report_date is None:
            report_date = datetime.now().strftime('%Y-%m-%d')
        report_language = self._get_report_language(results)
        labels = get_report_labels(report_language)
        config = get_config()
        if getattr(config, 'report_renderer_enabled', False) and results:
            from src.services.report_renderer import render
            out = render(
                platform='brief',
                results=results,
                report_date=report_date,
                summary_only=False,
                extra_context={"report_language": report_language},
            )
            if out:
                return out
        # Fallback: brief summary from dashboard report
        if not results:
            return f"# {report_date} {labels['brief_title']}\n\n{labels['no_results']}"
        sorted_results = sorted(results, key=lambda x: x.sentiment_score, reverse=True)
        buy_count, sell_count, hold_count = self._count_display_decisions(results, report_language)
        lines = [
            f"# {report_date} {labels['brief_title']}",
            "",
            f"> {len(results)} {labels['stock_unit_compact']} | 🟢{buy_count} 🟡{hold_count} 🔴{sell_count}",
        ]
        self._append_market_status_line(lines, results, report_language)
        for r in sorted_results:
            signal_text, emoji, _ = self._get_signal_level(r)
            name = self._get_display_name(r, report_language)
            dash = r.dashboard or {}
            core = dash.get('core_conclusion', {}) or {}
            one = (core.get('one_sentence') or r.analysis_summary or '')[:60]
            lines.append(
                f"**{name}({r.code})** {emoji} "
                f"{signal_text} | "
                f"{labels['score_label']} {r.sentiment_score} | {one}"
            )
            news_disclosure = self._empty_news_disclosure(r, report_language)
            if news_disclosure:
                lines.append(news_disclosure)
            if self._append_data_sources_line(lines, r, labels):
                lines.append("")
        lines.append("")
        lines.append(f"*{self._format_report_now('%Y-%m-%d %H:%M:%S')}*")
        models = self._collect_models_used(results)
        if models:
            lines.append(f"*{labels['analysis_model_label']}: {', '.join(models)}*")
        return "\n".join(lines)

    def generate_single_stock_report(self, result: AnalysisResult) -> str:
        """
        生成单只股票的分析报告（用于单股推送模式 #55）

        格式精简但信息完整，适合每分析完一只股票立即推送

        Args:
            result: 单只股票的分析结果

        Returns:
            Markdown 格式的单股报告
        """
        report_date = datetime.now().strftime('%Y-%m-%d %H:%M')
        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)
        signal_text, signal_emoji, _ = self._get_signal_level(result)
        dashboard = result.dashboard if hasattr(result, 'dashboard') and result.dashboard else {}
        core = dashboard.get('core_conclusion', {}) if dashboard else {}
        battle = dashboard.get('battle_plan', {}) if dashboard else {}
        intel = dashboard.get('intelligence', {}) if dashboard else {}

        # 股票名称（转义 *ST 等特殊字符）
        stock_name = self._get_display_name(result, report_language)

        lines = [
            f"## {signal_emoji} {stock_name} ({result.code})",
            "",
            f"> {report_date} | {labels['score_label']}: **{result.sentiment_score}** | {localize_trend_prediction(result.trend_prediction, report_language)}",
            "",
        ]

        excerpt = self._public_phase_pack_excerpt(result, report_language)
        if excerpt:
            lines.extend([excerpt, ""])

        self._append_market_snapshot(lines, result)

        # 核心决策（一句话）
        one_sentence = core.get('one_sentence', result.analysis_summary) if core else result.analysis_summary
        if one_sentence:
            lines.extend([
                f"### 📌 {labels['core_conclusion_heading']}",
                "",
                f"**{signal_text}**: {one_sentence}",
                "",
            ])
        self._append_user_holding_callout(lines, dashboard, report_language)
        self._append_trailing_stop_callout(lines, dashboard, report_language)

        # 重要信息（舆情+基本面）
        info_added = False
        news_disclosure = self._empty_news_disclosure(result, report_language)
        if news_disclosure:
            lines.append(f"### 📰 {labels['info_heading']}")
            lines.append("")
            lines.append(news_disclosure)
            info_added = True
        if intel:
            if intel.get('earnings_outlook'):
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append(f"📊 **{labels['earnings_outlook_label']}**: {str(intel['earnings_outlook'])[:100]}")

            if intel.get('sentiment_summary'):
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append(f"💭 **{labels['sentiment_summary_label']}**: {str(intel['sentiment_summary'])[:80]}")

            # 风险警报
            risks = intel.get('risk_alerts', [])
            if risks:
                if not info_added:
                    lines.append(f"### 📰 {labels['info_heading']}")
                    lines.append("")
                    info_added = True
                lines.append("")
                lines.append(f"🚨 **{labels['risk_alerts_label']}**:")
                for risk in risks[:3]:
                    lines.append(f"- {str(risk)[:60]}")

            # 利好催化
            catalysts = intel.get('positive_catalysts', [])
            if catalysts:
                lines.append("")
                lines.append(f"✨ **{labels['positive_catalysts_label']}**:")
                for cat in catalysts[:3]:
                    lines.append(f"- {str(cat)[:60]}")

        if info_added:
            lines.append("")

        # 狙击点位
        sniper = battle.get('sniper_points', {}) if battle else {}
        if sniper:
            lines.extend([
                f"### 🎯 {labels['action_points_heading']}",
                "",
                f"| {labels['ideal_buy_label']} | {labels['stop_loss_label']} | {labels['take_profit_label']} |",
                "|------|------|------|",
            ])
            ideal_buy = sniper.get('ideal_buy', '-')
            stop_loss = sniper.get('stop_loss', '-')
            take_profit = sniper.get('take_profit', '-')
            lines.append(f"| {ideal_buy} | {stop_loss} | {take_profit} |")
            lines.append("")

        # ========== 信号归因分析 ==========
        signal_attr = dashboard.get('signal_attribution', {}) if dashboard else {}
        if signal_attribution_has_content(signal_attr):
            lines.extend([
                f"### 🎯 {labels.get('signal_attribution_heading', '信号归因分析')}",
                "",
            ])
            # 归因权重
            weight_items = signal_attribution_weight_items(signal_attr)
            if weight_items:
                lines.append(f"**{labels.get('attribution_weights_label', '归因权重')}**:")
                weight_labels = {
                    "technical_indicators": ("📈", labels.get('technical_indicators_label', '技术指标')),
                    "news_sentiment": ("📰", labels.get('news_sentiment_label', '新闻舆情')),
                    "fundamentals": ("📊", labels.get('fundamentals_label', '基本面')),
                    "market_conditions": ("🌐", labels.get('market_conditions_label', '市场环境')),
                }
                for key, value in weight_items:
                    icon, label = weight_labels[key]
                    lines.append(f"- {icon} {label}: {value}%")
                lines.append("")

            # 最强信号
            bullish = signal_attr.get('strongest_bullish_signal')
            bearish = signal_attr.get('strongest_bearish_signal')
            if bullish:
                lines.append(f"**🐂 {labels.get('strongest_bullish_signal_label', '最强看多信号')}**: {bullish}")
            if bearish:
                lines.append(f"**🐻 {labels.get('strongest_bearish_signal_label', '最强看空信号')}**: {bearish}")
            lines.append("")

        # 持仓建议（已配置 MY_HOLDINGS 时仅显示对应状态）
        pos_advice = core.get('position_advice', {}) if core else {}
        if pos_advice:
            uh = dashboard.get('user_holding') if isinstance(dashboard, dict) else None
            uh_configured = isinstance(uh, dict) and bool(uh.get('configured'))
            uh_is_held = bool(uh.get('is_held')) if uh_configured else False
            single_advice_lines: List[str] = []
            if not uh_configured or not uh_is_held:
                single_advice_lines.append(
                    f"- 🆕 **{labels['no_position_label']}**: {pos_advice.get('no_position', self._get_display_operation_advice(result, report_language))}"
                )
            if not uh_configured or uh_is_held:
                single_advice_lines.append(
                    f"- 💼 **{labels['has_position_label']}**: {pos_advice.get('has_position', labels['continue_holding'])}"
                )
            if single_advice_lines:
                lines.extend([
                    f"### 💼 {labels['position_advice_heading']}",
                    "",
                    *single_advice_lines,
                    "",
                ])

        # 财务摘要 / 股东回报 / 关联板块（数据缺失时自动隐藏对应小节）
        self._append_fundamental_blocks(lines, result)

        # 历史信号对比（当 REPORT_HISTORY_COMPARE_N > 0 且存在历史记录时自动显示）
        single_history = self._get_history_compare_context([result]).get("history_by_code", {}).get(result.code, [])
        self._append_history_comparison(lines, result, single_history, labels, report_language)

        lines.append("---")
        if self._should_show_llm_model():
            model_used = normalize_model_used(getattr(result, "model_used", None))
            if model_used:
                lines.append(f"*{labels['analysis_model_label']}: {model_used}*")
        lines.append(f"*{labels['not_investment_advice']}*")

        return "\n".join(lines)

    # Display name mapping for realtime data sources
    _SOURCE_DISPLAY_NAMES = {
        "tencent": {"zh": "腾讯财经", "en": "Tencent Finance"},
        "akshare_em": {"zh": "东方财富", "en": "Eastmoney"},
        "akshare_sina": {"zh": "新浪财经", "en": "Sina Finance"},
        "akshare_qq": {"zh": "腾讯财经", "en": "Tencent Finance"},
        "efinance": {"zh": "东方财富(efinance)", "en": "Eastmoney (efinance)"},
        "tushare": {"zh": "Tushare Pro", "en": "Tushare Pro"},
        "sina": {"zh": "新浪财经", "en": "Sina Finance"},
        "stooq": {"zh": "Stooq", "en": "Stooq"},
        "longbridge": {"zh": "长桥", "en": "Longbridge"},
        "fallback": {"zh": "降级兜底", "en": "Fallback"},
    }

    def _get_source_display_name(self, source: Any, language: Optional[str]) -> str:
        raw_source = str(source or "N/A")
        mapping = self._SOURCE_DISPLAY_NAMES.get(raw_source)
        if not mapping:
            return raw_source
        return mapping.get(normalize_report_language(language), mapping.get("en", raw_source))

    def _append_market_snapshot(self, lines: List[str], result: AnalysisResult) -> None:
        snapshot = getattr(result, 'market_snapshot', None)
        if not snapshot:
            return

        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)

        lines.extend([
            f"### 📈 {labels['market_snapshot_heading']}",
            "",
            f"| {labels['close_label']} | {labels['prev_close_label']} | {labels['open_label']} | {labels['high_label']} | {labels['low_label']} | {labels['change_pct_label']} | {labels['change_amount_label']} | {labels['amplitude_label']} | {labels['volume_label']} | {labels['amount_label']} |",
            "|------|------|------|------|------|-------|-------|------|--------|--------|",
            f"| {snapshot.get('close', 'N/A')} | {snapshot.get('prev_close', 'N/A')} | "
            f"{snapshot.get('open', 'N/A')} | {snapshot.get('high', 'N/A')} | "
            f"{snapshot.get('low', 'N/A')} | {snapshot.get('pct_chg', 'N/A')} | "
            f"{snapshot.get('change_amount', 'N/A')} | {snapshot.get('amplitude', 'N/A')} | "
            f"{snapshot.get('volume', 'N/A')} | {snapshot.get('amount', 'N/A')} |",
        ])

        if "price" in snapshot:
            display_source = self._get_source_display_name(snapshot.get('source', 'N/A'), report_language)
            lines.extend([
                "",
                f"| {labels['current_price_label']} | {labels['volume_ratio_label']} | {labels['turnover_rate_label']} | {labels['source_label']} |",
                "|-------|------|--------|----------|",
                f"| {snapshot.get('price', 'N/A')} | {snapshot.get('volume_ratio', 'N/A')} | "
                f"{snapshot.get('turnover_rate', 'N/A')} | {display_source} |",
            ])

        lines.append("")

    _CURRENCY_SUFFIX = {
        "USD": "美元",
        "HKD": "港元",
        "CNY": "元",
        "RMB": "元",
        "CNH": "元",
        "TWD": "新台币",  # 台股 (TWSE/TPEx) 以新台币计价，避免与 A 股「元」(人民币) 混淆
    }

    @classmethod
    def _format_amount_cn(cls, value: Any, currency: Optional[str] = None) -> str:
        """Format absolute amounts in 亿/万 + currency suffix; returns N/A on non-numeric.

        ``currency`` accepts ``USD``/``HKD``/``CNY``; unknown values fall back to 元.
        """
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        sign = "-" if amount < 0 else ""
        abs_amount = abs(amount)
        suffix = cls._CURRENCY_SUFFIX.get((currency or "").upper(), "元")
        # Compare the rounded figure too, so 99_999_999 reads 1.00 亿 rather than 10000.00 万.
        if abs_amount >= 1e8 or round(abs_amount / 1e4, 2) >= 1e4:
            return f"{sign}{abs_amount / 1e8:.2f} 亿{suffix}"
        if abs_amount >= 1e4 or round(abs_amount) >= 1e4:
            return f"{sign}{abs_amount / 1e4:.2f} 万{suffix}"
        return f"{sign}{abs_amount:.0f} {suffix}"

    @staticmethod
    def _format_percent(value: Any) -> str:
        try:
            return f"{float(value):.2f}%"
        except (TypeError, ValueError):
            return "N/A"

    @classmethod
    def _format_per_share(cls, value: Any, currency: Optional[str] = None) -> str:
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        suffix = cls._CURRENCY_SUFFIX.get((currency or "").upper(), "元")
        return f"{amount:.4f} {suffix}"

    @staticmethod
    def _format_text(value: Any) -> str:
        if value is None:
            return "N/A"
        text = str(value).strip()
        return text if text else "N/A"

    def _get_fundamental_blocks(self, result: AnalysisResult) -> Dict[str, Any]:
        """Extract financial_report / dividend / belong_boards / board rankings.

        Falls back to empty containers when fundamental_context is missing or partial,
        so callers can rely on dict shape without re-checking types.
        """
        ctx = getattr(result, "fundamental_context", None)
        if not isinstance(ctx, dict):
            return {
                "financial_report": {},
                "growth": {},
                "dividend": {},
                "belong_boards": [],
                "sector_top": [],
                "sector_bottom": [],
                "concept_top": [],
                "concept_bottom": [],
                "institution": {},
                "institution_status": None,
            }

        earnings_block = ctx.get("earnings") if isinstance(ctx.get("earnings"), dict) else {}
        earnings_data = earnings_block.get("data") if isinstance(earnings_block.get("data"), dict) else {}
        financial_report = earnings_data.get("financial_report") if isinstance(earnings_data.get("financial_report"), dict) else {}
        dividend = earnings_data.get("dividend") if isinstance(earnings_data.get("dividend"), dict) else {}

        growth_block = ctx.get("growth") if isinstance(ctx.get("growth"), dict) else {}
        growth_data = growth_block.get("data") if isinstance(growth_block.get("data"), dict) else {}

        boards_block = ctx.get("boards") if isinstance(ctx.get("boards"), dict) else {}
        boards_data = boards_block.get("data") if isinstance(boards_block.get("data"), dict) else {}
        sector_top = boards_data.get("top") if isinstance(boards_data.get("top"), list) else []
        sector_bottom = boards_data.get("bottom") if isinstance(boards_data.get("bottom"), list) else []
        concept_block = ctx.get("concept_boards") if isinstance(ctx.get("concept_boards"), dict) else {}
        if not concept_block and isinstance(ctx.get("concepts"), dict):
            concept_block = ctx.get("concepts")
        if not concept_block and isinstance(ctx.get("concept_rankings"), dict):
            concept_block = ctx.get("concept_rankings")
        concept_data = concept_block.get("data") if isinstance(concept_block.get("data"), dict) else concept_block
        if not isinstance(concept_data, dict):
            concept_data = {}
        concept_top = concept_data.get("top") if isinstance(concept_data.get("top"), list) else []
        concept_bottom = concept_data.get("bottom") if isinstance(concept_data.get("bottom"), list) else []

        belong_boards = ctx.get("belong_boards") if isinstance(ctx.get("belong_boards"), list) else []

        # 三大法人 (institutional flows) — tw-only; other markets keep status='not_supported'
        # and an empty data dict, so this block only renders for a Taiwan stock with data.
        institution_block = ctx.get("institution") if isinstance(ctx.get("institution"), dict) else {}
        institution_data = institution_block.get("data") if isinstance(institution_block.get("data"), dict) else {}

        return {
            "financial_report": financial_report,
            "growth": growth_data,
            "dividend": dividend,
            "belong_boards": belong_boards,
            "sector_top": sector_top,
            "sector_bottom": sector_bottom,
            "concept_top": concept_top,
            "concept_bottom": concept_bottom,
            "institution": institution_data,
            "institution_status": institution_block.get("status"),
        }

    def _append_history_comparison(
        self,
        lines: List[str],
        result: AnalysisResult,
        history_items: Any,
        labels: Dict[str, str],
        report_language: str,
    ) -> None:
        """Append historical signal comparison rows when REPORT_HISTORY_COMPARE_N > 0."""
        if getattr(self, "_history_compare_for_compact_only", False):
            return
        if not isinstance(history_items, list) or not history_items:
            return
        rows: List[str] = []
        curr_score = getattr(result, "sentiment_score", None)
        for idx, item in enumerate(history_items):
            if not isinstance(item, dict):
                continue
            raw_time = str(item.get("created_at") or "").strip()
            ts = "N/A"
            if raw_time:
                try:
                    from zoneinfo import ZoneInfo
                    parsed_dt = datetime.fromisoformat(raw_time.replace("Z", "+00:00"))
                    if parsed_dt.tzinfo is None:
                        parsed_dt = parsed_dt.replace(tzinfo=timezone.utc)
                    ts = parsed_dt.astimezone(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M")
                except Exception:
                    ts = raw_time.replace("T", " ")[:16]
            prev_score = item.get("sentiment_score")
            if prev_score is not None:
                score_str = str(prev_score)
                if idx == 0 and isinstance(curr_score, (int, float)) and isinstance(prev_score, (int, float)):
                    diff = int(curr_score) - int(prev_score)
                    delta_tag = f"{diff:+d}" if diff != 0 else "0"
                    if report_language == "en":
                        score_str = f"{int(prev_score)} (now {int(curr_score)}, {delta_tag})"
                    else:
                        score_str = f"{int(prev_score)}（本次 {int(curr_score)}，{delta_tag}）"
            else:
                score_str = "N/A"
            advice_val = (
                item.get("action_label")
                or localize_operation_advice(item.get("operation_advice") or "N/A", report_language)
            )
            trend_val = localize_trend_prediction(item.get("trend_prediction") or "N/A", report_language)
            rows.append(f"| {ts} | {score_str} | {advice_val} | {trend_val} |")
        if not rows:
            return
        lines.extend([
            f"### 📜 {labels['history_compare_heading']}",
            "",
            f"| {labels['time_label']} | {labels['score_label']} | {labels['advice_label']} | {labels['trend_label']} |",
            "|------|------|------|------|",
            *rows,
            "",
        ])

    @staticmethod
    def _extract_first_price_number(raw: Any) -> Optional[float]:
        from src.utils.sniper_points import parse_sniper_value

        return parse_sniper_value(raw)

    def _append_actionable_highlights(
        self,
        lines: List[str],
        results: List[AnalysisResult],
        history_by_code: Dict[str, List[Dict[str, Any]]],
        report_language: str,
    ) -> set[str]:
        """Append a compact 15-second highlights block and return highlighted stock codes."""
        if not results:
            return set()
        en = report_language == "en"
        highlights: List[str] = []
        highlighted_codes: set[str] = set()
        for r in results:
            tags: List[str] = []
            display_name = self._get_display_name(r, report_language)
            signal_text, _, _ = self._get_signal_level(r)
            hist_items = history_by_code.get(r.code) or []
            if hist_items and isinstance(hist_items[0], dict):
                prev = hist_items[0]
                prev_score = prev.get("sentiment_score")
                if isinstance(prev_score, (int, float)) and isinstance(r.sentiment_score, (int, float)):
                    diff = int(r.sentiment_score) - int(prev_score)
                    if abs(diff) >= 10:
                        tags.append(
                            f"Score {int(prev_score)}->{int(r.sentiment_score)} ({diff:+d})"
                            if en
                            else f"评分 {int(prev_score)}→{int(r.sentiment_score)}（{diff:+d}）"
                        )
                prev_advice = str(
                    prev.get("action_label")
                    or localize_operation_advice(prev.get("operation_advice") or "", report_language)
                ).strip()
                if prev_advice and signal_text and prev_advice != signal_text:
                    tags.append(
                        f"Signal flip {prev_advice}->{signal_text}"
                        if en
                        else f"信号切换 {prev_advice}→{signal_text}"
                    )

            # Upcoming earnings / ex-dividend <= 5 days
            fc = getattr(r, "fundamental_context", None)
            earnings_d = (
                fc.get("earnings", {}).get("data", {})
                if isinstance(fc, dict) and isinstance(fc.get("earnings"), dict)
                else {}
            )
            upcoming = earnings_d.get("upcoming_events", {}) if isinstance(earnings_d, dict) else {}
            if isinstance(upcoming, dict):
                d_ed = upcoming.get("days_to_earnings")
                if isinstance(d_ed, (int, float)) and 0 <= int(d_ed) <= 5:
                    ed = upcoming.get("next_earnings_date") or ""
                    tags.append(
                        f"Earnings in {int(d_ed)}d ({ed})"
                        if en
                        else f"财报倒数 {int(d_ed)} 天（{ed}）"
                    )
                d_exd = upcoming.get("days_to_ex_dividend")
                if isinstance(d_exd, (int, float)) and 0 <= int(d_exd) <= 5:
                    exd = upcoming.get("next_ex_dividend_date") or ""
                    tags.append(
                        f"Ex-div in {int(d_exd)}d ({exd})"
                        if en
                        else f"除息倒数 {int(d_exd)} 天（{exd}）"
                    )

            # Price proximity to ideal buy / stop-loss & user holding alert
            dash = r.dashboard if isinstance(getattr(r, "dashboard", None), dict) else {}
            sniper = (
                dash.get("battle_plan", {}).get("sniper_points", {})
                if isinstance(dash.get("battle_plan"), dict)
                else {}
            )
            curr_px = self._extract_first_price_number(getattr(r, "current_price", None))
            if curr_px is None and isinstance(dash.get("data_perspective"), dict):
                curr_px = self._extract_first_price_number(
                    (dash["data_perspective"].get("price_position") or {}).get("current_price")
                )
            if curr_px and isinstance(sniper, dict):
                stop_px = self._extract_first_price_number(sniper.get("stop_loss"))
                ideal_px = self._extract_first_price_number(sniper.get("ideal_buy"))
                if stop_px and curr_px <= stop_px * 1.03:
                    tags.append(
                        f"Near stop-loss ({curr_px:.2f} vs {stop_px:.2f})"
                        if en
                        else f"逼近止损线（现价 {curr_px:.2f} / 止损 {stop_px:.2f}）"
                    )
                elif ideal_px and (not stop_px or curr_px > stop_px) and curr_px <= ideal_px * 1.02:
                    tags.append(
                        f"In ideal buy zone ({curr_px:.2f} vs {ideal_px:.2f})"
                        if en
                        else f"进入理想买点区（现价 {curr_px:.2f} / 买点 {ideal_px:.2f}）"
                    )

            uh = dash.get("user_holding") if isinstance(dash.get("user_holding"), dict) else None
            if uh and uh.get("is_held") and uh.get("unrealized_pnl_pct") is not None:
                pnl = float(uh["unrealized_pnl_pct"])
                if pnl <= -8.0 or pnl >= 20.0:
                    tags.append(
                        f"Held P/L {pnl:+.1f}%"
                        if en
                        else f"持仓浮盈亏 {pnl:+.1f}%"
                    )

            ts = dash.get("trailing_stop") if isinstance(dash.get("trailing_stop"), dict) else None
            if uh and uh.get("is_held") and isinstance(ts, dict) and ts.get("is_triggered") and ts.get("stop_price"):
                ts_px = float(ts["stop_price"])
                cur_val = float(ts.get("current_price") or curr_px or 0.0)
                uh_pnl = float(uh["unrealized_pnl_pct"]) if uh.get("unrealized_pnl_pct") is not None else None
                uh_cost = float(uh["avg_cost"]) if uh.get("avg_cost") else None
                is_in_profit = (uh_pnl is not None and uh_pnl > 0) or (
                    uh_pnl is None and uh_cost is not None and cur_val > uh_cost
                )
                has_profit_to_protect = bool(
                    is_in_profit and (uh_cost is None or ts_px > uh_cost)
                )
                if cur_val > 0 and has_profit_to_protect:
                    tags.append(
                        f"Below trailing stop ({cur_val:.2f} vs {ts_px:.2f})"
                        if en
                        else f"跌破移动停利参考（现价 {cur_val:.2f} / 参考 {ts_px:.2f}）"
                    )

            if tags:
                highlighted_codes.add(r.code)
                sep = " | " if en else "；"
                highlights.append(f"- **{display_name}({r.code})**：{sep.join(tags)}")

        if not highlights:
            return highlighted_codes
        heading = "## 🔔 Key Actionable Highlights" if en else "## 🔔 今日重点异动"
        lines.extend([
            "",
            heading,
            "",
            *highlights[:8],
            "",
        ])
        return highlighted_codes

    @staticmethod
    def _append_user_holding_callout(
        lines: List[str],
        dashboard: Dict[str, Any],
        report_language: str,
    ) -> None:
        """Render a concise 1-line personal holding cost & unrealized P/L callout."""
        uh = dashboard.get("user_holding") if isinstance(dashboard, dict) else None
        if not isinstance(uh, dict) or not uh.get("is_held") or not uh.get("avg_cost"):
            return
        avg_cost = float(uh["avg_cost"])
        curr_px = uh.get("current_price")
        pnl_pct = uh.get("unrealized_pnl_pct")
        shares = uh.get("shares")
        pnl_txt = f"{float(pnl_pct):+.2f}%" if pnl_pct is not None else "N/A"
        curr_txt = f"{float(curr_px):.2f}" if curr_px is not None else "N/A"
        if report_language == "en":
            shares_txt = f" | Qty {shares:g}" if shares else ""
            lines.extend([
                f"💼 **My Holding**: Cost {avg_cost:.2f} | Price {curr_txt} | Unrealized P/L **{pnl_txt}**{shares_txt}",
                "",
            ])
        else:
            shares_txt = f"｜持股 {shares:g} 股" if shares else ""
            lines.extend([
                f"💼 **我的持仓**：成本 {avg_cost:.2f}｜现价 {curr_txt}｜未实现损益 **{pnl_txt}**{shares_txt}",
                "",
            ])

    @staticmethod
    def _append_trailing_stop_callout(
        lines: List[str],
        dashboard: Dict[str, Any],
        report_language: str,
    ) -> None:
        """Render a concise 1-line volatility-based trailing profit-stop reference."""
        if not isinstance(dashboard, dict):
            return
        ts = dashboard.get("trailing_stop")
        if not isinstance(ts, dict) or not ts.get("stop_price"):
            return
        uh = dashboard.get("user_holding") if isinstance(dashboard.get("user_holding"), dict) else None
        uh_configured = bool(uh and uh.get("configured"))
        is_held = bool(uh and uh.get("is_held"))
        data_persp = dashboard.get("data_perspective") if isinstance(dashboard.get("data_perspective"), dict) else {}
        trend_data = data_persp.get("trend_status") if isinstance(data_persp.get("trend_status"), dict) else {}
        is_bullish = bool(trend_data.get("is_bullish"))
        is_triggered = bool(ts.get("is_triggered"))

        stop_px = float(ts["stop_price"])
        high_20d = ts.get("high_20d")
        curr_px = ts.get("current_price")
        dist_pct = ts.get("distance_pct")
        dist_txt = f"{float(dist_pct):+.1f}%" if dist_pct is not None else ""
        avg_cost = float(uh["avg_cost"]) if (is_held and uh and uh.get("avg_cost")) else None
        pnl_val = (
            float(uh["unrealized_pnl_pct"])
            if (is_held and uh and uh.get("unrealized_pnl_pct") is not None)
            else None
        )
        is_in_profit = (pnl_val is not None and pnl_val > 0) or (
            pnl_val is None and avg_cost is not None and curr_px is not None and float(curr_px) > avg_cost
        )
        has_profit_to_protect = bool(
            is_in_profit and (avg_cost is None or stop_px > avg_cost)
        )

        # When MY_HOLDINGS is configured, show only for held positions that have profit to protect.
        # When MY_HOLDINGS is not configured, show for unheld bullish stocks still above the stop.
        if uh_configured:
            if not is_held or not has_profit_to_protect:
                return
        elif not is_held and (not is_bullish or is_triggered):
            return

        breach_pct = (
            abs((float(curr_px) - stop_px) / stop_px * 100.0)
            if (curr_px is not None and stop_px > 0)
            else abs(float(dist_pct or 0.0))
        )

        if report_language == "en":
            if is_triggered:
                curr_txt = f"{float(curr_px):.2f}" if curr_px is not None else "N/A"
                lines.extend([
                    f"🛡️ **Trailing Profit Stop Ref**: **{stop_px:.2f}** (20d High {float(high_20d):.2f} volatility stop) | ⚠️ Price {curr_txt} is {breach_pct:.1f}% below stop",
                    "",
                ])
            elif avg_cost is not None and stop_px > avg_cost:
                lines.extend([
                    f"🛡️ **Trailing Profit Stop Ref**: **{stop_px:.2f}** ({dist_txt} vs price, above cost {avg_cost:.2f} — locks in gains)",
                    "",
                ])
            else:
                lines.extend([
                    f"🛡️ **Trailing Profit Stop Ref**: **{stop_px:.2f}** (20d High {float(high_20d):.2f} volatility cushion, {dist_txt} vs price)",
                    "",
                ])
        else:
            if is_triggered:
                curr_txt = f"{float(curr_px):.2f}" if curr_px is not None else "N/A"
                lines.extend([
                    f"🛡️ **移动停利参考**：**{stop_px:.2f}**（20日高点 {float(high_20d):.2f} 波动保护）｜⚠️ 现价 {curr_txt} 已低于参考线 {breach_pct:.1f}%",
                    "",
                ])
            elif avg_cost is not None and stop_px > avg_cost:
                lines.extend([
                    f"🛡️ **移动停利参考**：**{stop_px:.2f}**（距现价 {dist_txt}，高于成本 {avg_cost:.2f}，可锁定浮盈）",
                    "",
                ])
            else:
                lines.extend([
                    f"🛡️ **移动停利参考**：**{stop_px:.2f}**（20日高点 {float(high_20d):.2f} 下方波动保护，距现价 {dist_txt}）",
                    "",
                ])

    def _should_collapse_unchanged_stock(
        self,
        result: AnalysisResult,
        *,
        history_by_code: Dict[str, List[Dict[str, Any]]],
        highlight_codes: set[str],
        report_language: str,
    ) -> bool:
        """Return True when a non-held watchlist stock has no material change vs prior run."""
        # Never collapse buy/sell decisions
        decision_bucket = display_decision_type_for_result(
            result, report_language=report_language
        )
        if decision_bucket in ("buy", "sell"):
            return False

        # Never collapse currently held MY_HOLDINGS stocks
        dash = result.dashboard if isinstance(getattr(result, "dashboard", None), dict) else {}
        uh = dash.get("user_holding") if isinstance(dash.get("user_holding"), dict) else None
        if uh and uh.get("is_held"):
            return False

        # Never collapse stocks flagged in today's actionable highlights
        if result.code in highlight_codes:
            return False

        # Only collapse once at least one prior run exists confirming stability
        hist_items = history_by_code.get(result.code) or []
        return bool(hist_items and isinstance(hist_items[0], dict))

    def _append_compact_unchanged_section(
        self,
        lines: List[str],
        compact_results: List[AnalysisResult],
        *,
        history_by_code: Dict[str, List[Dict[str, Any]]],
        labels: Dict[str, str],
        report_language: str,
    ) -> None:
        """Render quiet non-held watchlist stocks as 1-line summary cards."""
        if not compact_results:
            return
        en = report_language == "en"
        if en:
            lines.extend([
                "## 📋 Unchanged Watchlist (Compact Summary)",
                "",
                "> Non-held watchlist stocks with no material score/signal change vs the prior run (held positions, buy/sell signals, and highlighted movers retain full analysis):",
                "",
            ])
        else:
            lines.extend([
                "## 📋 无明显异动标的（精简摘要）",
                "",
                "> 以下非持仓观望标的较前次评分与信号无明显变化，已折叠为单行摘要（持仓股、买卖信号与异动标的均保留完整分析）：",
                "",
            ])

        for r in compact_results:
            signal_text, signal_emoji, _ = self._get_signal_level(r)
            display_name = self._get_display_name(r, report_language)
            dash = r.dashboard if isinstance(getattr(r, "dashboard", None), dict) else {}
            core = dash.get("core_conclusion") if isinstance(dash.get("core_conclusion"), dict) else {}
            sniper = (
                dash.get("battle_plan", {}).get("sniper_points", {})
                if isinstance(dash.get("battle_plan"), dict)
                else {}
            )

            score_txt = f"{r.sentiment_score}"
            hist_items = history_by_code.get(r.code) or []
            if hist_items and isinstance(hist_items[0], dict):
                prev_score = hist_items[0].get("sentiment_score")
                if isinstance(prev_score, (int, float)) and isinstance(r.sentiment_score, (int, float)):
                    diff = int(r.sentiment_score) - int(prev_score)
                    delta_str = f"{diff:+d}" if diff != 0 else "0"
                    score_txt = f"{int(r.sentiment_score)}, {delta_str}" if en else f"{int(r.sentiment_score)}分，{delta_str}"
                elif not en:
                    score_txt = f"{r.sentiment_score}分"
            elif not en:
                score_txt = f"{r.sentiment_score}分"

            curr_px = self._extract_first_price_number(getattr(r, "current_price", None))
            if curr_px is None and isinstance(dash.get("data_perspective"), dict):
                curr_px = self._extract_first_price_number(
                    (dash["data_perspective"].get("price_position") or {}).get("current_price")
                )

            meta_parts: List[str] = [f"{signal_text} ({score_txt})" if en else f"{signal_text}（{score_txt}）"]
            if curr_px is not None:
                meta_parts.append(f"Price {curr_px:.2f}" if en else f"现价 {curr_px:.2f}")

            if isinstance(sniper, dict):
                ideal_px = self._extract_first_price_number(sniper.get("ideal_buy"))
                stop_px = self._extract_first_price_number(sniper.get("stop_loss"))
                pt_parts: List[str] = []
                if ideal_px is not None:
                    pt_parts.append(f"Buy {ideal_px:.2f}" if en else f"买点 {ideal_px:.2f}")
                if stop_px is not None:
                    pt_parts.append(f"Stop {stop_px:.2f}" if en else f"止损 {stop_px:.2f}")
                if pt_parts:
                    meta_parts.append(" / ".join(pt_parts))

            raw_one = (
                str(core.get("one_sentence") or "")
                .replace("*", "")
                .replace("`", "")
                .replace("\n", " ")
                .strip()
            )
            bare_labels = {
                signal_text.lower(),
                "观望", "觀望", "持有", "买入", "買入", "卖出", "賣出", "减仓", "減倉",
                "wait", "hold", "buy", "sell", "watch", "reduce",
            }
            if not raw_one or raw_one.lower() in bare_labels:
                phase_dec = dash.get("phase_decision") if isinstance(dash, dict) else None
                lims = phase_dec.get("data_limitations") if isinstance(phase_dec, dict) else None
                was_market_softened = isinstance(lims, list) and any(
                    any(
                        k in str(item).lower()
                        for k in (
                            "大盘环境偏谨慎",
                            "market context is conservative",
                            "시장 환경이 보수적",
                            "시장 환경이 신중",
                        )
                    )
                    for item in lims
                )
                if was_market_softened:
                    pos_adv = core.get("position_advice") if isinstance(core, dict) else None
                    caution_prefix = "[Cautious market] " if en else "【大盘偏谨慎】"
                    softened_txt = (
                        str(pos_adv.get("no_position") or "").strip()
                        if isinstance(pos_adv, dict)
                        else ""
                    )
                    if not softened_txt:
                        softened_txt = (
                            "Buy signal softened to Watch; hold off on new entries."
                            if en
                            else "原买入信号已软化为观望，暂不开新仓，等待风险缓解或确认信号。"
                        )
                    one_sent = (
                        softened_txt
                        if softened_txt.startswith(caution_prefix)
                        else f"{caution_prefix}{softened_txt}"
                    )
                else:
                    fallback_sum = (
                        str(r.analysis_summary or "")
                        .replace("*", "")
                        .replace("`", "")
                        .replace("\n", " ")
                        .strip()
                    )
                    one_sent = fallback_sum or raw_one
            else:
                one_sent = raw_one
            if len(one_sent) > 90:
                one_sent = one_sent[:87].rstrip() + "..."
            sep = " | " if en else "｜"
            tail = f" — {one_sent}" if one_sent else ""
            lines.append(f"- {signal_emoji} **{display_name} ({r.code})**{sep}{sep.join(meta_parts)}{tail}")

        lines.extend(["", "---", ""])

    @staticmethod
    def _compute_long_horizon_skill_buckets(
        db_manager: Any = None,
        horizons: Tuple[Tuple[str, int], ...] = (("20d", 20), ("60d", 60)),
    ) -> List[Dict[str, Any]]:
        """Evaluate 20d (~1M) and 60d (~1Q) directional outcomes directly from local SQLite samples & daily bars."""
        from collections import defaultdict
        from src.agent.protocols import normalize_strategy_signal
        from src.storage import DatabaseManager, SkillOpinionSampleRecord, StockDaily

        db = db_manager or DatabaseManager.get_instance()
        with db.session_scope() as session:
            samples = session.query(SkillOpinionSampleRecord).all()
            if not samples:
                return []
            codes = sorted({str(s.stock_code or "").strip() for s in samples if getattr(s, "stock_code", None)})
            if not codes:
                return []
            bar_rows = (
                session.query(StockDaily.code, StockDaily.date, StockDaily.close)
                .filter(StockDaily.code.in_(codes))
                .order_by(StockDaily.code.asc(), StockDaily.date.asc())
                .all()
            )
            bars_by_code: Dict[str, List[Tuple[Any, float]]] = defaultdict(list)
            for code_v, dt_v, close_v in bar_rows:
                if dt_v is None or close_v is None:
                    continue
                try:
                    c_val = float(close_v)
                except (TypeError, ValueError):
                    continue
                if c_val > 0:
                    bars_by_code[str(code_v)].append((dt_v, c_val))

            # Deduplicate same-day reruns per (stock_code, skill_id, sample_date), keeping the latest record
            from datetime import timezone as _dt_tz
            from zoneinfo import ZoneInfo

            _tz_ny = ZoneInfo("America/New_York")
            _tz_tpe = ZoneInfo("Asia/Taipei")

            deduped_samples: Dict[Tuple[str, str, Any], Any] = {}
            for s in samples:
                code_s = str(getattr(s, "stock_code", "") or "").strip()
                skill_id = str(getattr(s, "skill_id", "") or "").strip()
                ref_dt = getattr(s, "opinion_created_at", None) or getattr(s, "created_at", None)
                if not code_s or not skill_id or ref_dt is None:
                    continue
                if isinstance(ref_dt, datetime):
                    dt_utc = ref_dt.replace(tzinfo=_dt_tz.utc) if ref_dt.tzinfo is None else ref_dt.astimezone(_dt_tz.utc)
                    upper_code = code_s.upper()
                    if upper_code.endswith((".TW", ".TWO", ".HK", ".SH", ".SZ", ".SS", ".BJ")) or (
                        upper_code.isdigit() and len(upper_code) in (5, 6)
                    ):
                        sample_date = dt_utc.astimezone(_tz_tpe).date()
                    else:
                        sample_date = dt_utc.astimezone(_tz_ny).date()
                else:
                    sample_date = ref_dt
                deduped_samples[(code_s, skill_id, sample_date)] = s

            agg: Dict[Tuple[str, str], Dict[str, Any]] = {}
            for (code_s, skill_id, sample_date), s in deduped_samples.items():
                sig, invalid, _ = normalize_strategy_signal(getattr(s, "signal", None))
                if invalid or sig == "hold":
                    continue
                multiplier = 1.0 if sig in {"buy", "strong_buy"} else -1.0
                bars = bars_by_code.get(code_s)
                if not bars:
                    continue

                # Guard against pruned history (>180d retention): if earliest retained bar is >7 calendar days
                # after sample_date, skip instead of anchoring to an unrelated later bar.
                earliest_bar_date = bars[0][0]
                if (earliest_bar_date - sample_date).days > 7:
                    continue

                # Anchor on latest trading bar <= sample_date (or first bar >= sample_date if recorded on weekend)
                start_idx: Optional[int] = None
                for idx, (b_date, _) in enumerate(bars):
                    if b_date <= sample_date:
                        start_idx = idx
                    else:
                        if start_idx is None:
                            start_idx = idx
                        break
                if start_idx is None:
                    continue
                start_close = bars[start_idx][1]
                forward_bars = bars[start_idx + 1 :]

                for h_label, h_days in horizons:
                    if len(forward_bars) < h_days:
                        continue
                    end_close = forward_bars[h_days - 1][1]
                    dir_ret_pct = ((end_close - start_close) / start_close * 100.0) * multiplier
                    key = (skill_id, h_label)
                    bucket = agg.setdefault(
                        key,
                        {
                            "skill_id": skill_id,
                            "horizon": h_label,
                            "evaluated": 0,
                            "hit": 0,
                            "miss": 0,
                            "sum_ret_pct": 0.0,
                        },
                    )
                    bucket["evaluated"] += 1
                    bucket["sum_ret_pct"] += dir_ret_pct
                    if dir_ret_pct > 0.0:
                        bucket["hit"] += 1
                    else:
                        bucket["miss"] += 1

        results_list: List[Dict[str, Any]] = []
        for b in agg.values():
            ev = b["evaluated"]
            results_list.append(
                {
                    "skill_id": b["skill_id"],
                    "horizon": b["horizon"],
                    "evaluated": ev,
                    "hit": b["hit"],
                    "miss": b["miss"],
                    "avg_return_pct": round(b["sum_ret_pct"] / ev, 2) if ev > 0 else None,
                    "sample_sufficient": ev >= 30,
                }
            )
        return results_list

    def _append_weekly_strategy_scorecard(
        self,
        lines: List[str],
        report_date: str,
        report_language: str,
        *,
        force: bool = False,
        db_manager: Any = None,
        results: Optional[List[AnalysisResult]] = None,
    ) -> None:
        """Append a compact Friday strategy win-rate scorecard across short (5d/10d) and medium/long (20d/60d) horizons."""
        is_friday = False
        parsed_report_date = None
        try:
            parsed_report_date = datetime.strptime(str(report_date)[:10], "%Y-%m-%d").date()
            is_friday = parsed_report_date.weekday() == 4
        except ValueError:
            try:
                from zoneinfo import ZoneInfo

                is_friday = datetime.now(ZoneInfo("Asia/Taipei")).weekday() == 4
            except Exception:
                is_friday = False

        # Saturday-morning Taipei run covers Friday's US market close: also emit the weekly scorecard
        # when report_date falls on Saturday and the batch includes US equities.
        if not is_friday and parsed_report_date is not None and parsed_report_date.weekday() == 5 and results:
            from src.core.trading_calendar import get_market_for_stock

            has_us_equity = any(
                get_market_for_stock(str(getattr(r, "code", "") or "").strip()) == "us"
                for r in results
            )
            if has_us_equity:
                is_friday = True

        if not (force or is_friday):
            return
        try:
            from src.services.skill_opinion_performance_service import SkillOpinionPerformanceService
            from src.report_language import localize_strategy_skill

            short_buckets: List[Dict[str, Any]] = []
            try:
                stats = SkillOpinionPerformanceService(db_manager=db_manager).get_stats(horizons=("5d", "10d"))
                raw_short = stats.get("buckets") if isinstance(stats, dict) else []
                short_buckets = [b for b in raw_short if isinstance(b, dict) and int(b.get("evaluated") or 0) > 0]
            except Exception:
                short_buckets = []

            long_buckets: List[Dict[str, Any]] = []
            try:
                long_buckets = self._compute_long_horizon_skill_buckets(db_manager=db_manager)
            except Exception:
                long_buckets = []

            evaluated_buckets = short_buckets + long_buckets
            if not evaluated_buckets:
                return

            horizon_order = {"5d": 0, "10d": 1, "20d": 2, "60d": 3}
            evaluated_buckets.sort(
                key=lambda b: (
                    str(b.get("skill_id") or ""),
                    horizon_order.get(str(b.get("horizon") or ""), 99),
                )
            )

            en = report_language == "en"
            rows: List[str] = []
            for b in evaluated_buckets[:16]:
                skill_label = localize_strategy_skill(b.get("skill_id"), report_language)
                horizon = str(b.get("horizon") or "")
                ev = int(b.get("evaluated") or 0)
                hit = int(b.get("hit") or 0)
                miss = int(b.get("miss") or 0)
                denom = hit + miss
                hit_rate = f"{(hit / denom * 100.0):.1f}%" if denom > 0 else "N/A"
                avg_ret = b.get("avg_directional_return_pct")
                if avg_ret is None:
                    avg_ret = b.get("raw_avg_directional_return_pct")
                if avg_ret is None:
                    avg_ret = b.get("avg_return_pct")
                avg_ret_txt = f"{float(avg_ret):+.2f}%" if isinstance(avg_ret, (int, float)) else "-"
                status_tag = (
                    ("Sufficient" if b.get("sample_sufficient") else "Observational")
                    if en
                    else ("充分样本" if b.get("sample_sufficient") else "观察样本")
                )
                rows.append(
                    f"| {skill_label} | {horizon} | {ev} | {hit}/{denom} ({hit_rate}) | {avg_ret_txt} | {status_tag} |"
                )

            if not rows:
                return
            if en:
                lines.extend([
                    "## 🏆 Weekly Strategy Win-Rate Scorecard (Friday Review)",
                    "",
                    "| Strategy | Horizon | Evaluated | Hit Rate | Avg Return | Sample Status |",
                    "|------|------|------|------|------|------|",
                    *rows,
                    "",
                ])
            else:
                lines.extend([
                    "## 🏆 策略胜率追踪（周五复盘 · 含中长线 20d/60d）",
                    "",
                    "| 策略 | 周期 | 已结算样本 | 方向命中率 | 平均报酬 | 样本状态 |",
                    "|------|------|------|------|------|------|",
                    *rows,
                    "",
                ])
        except Exception as exc:
            logger.debug("Weekly strategy scorecard skipped: %s", exc)

    def _append_fundamental_blocks(self, lines: List[str], result: AnalysisResult) -> None:
        """Append 财务摘要 / 股东回报 / 关联板块 markdown blocks.

        Each block is only rendered when at least one cell has data; this keeps
        the email compact when the fundamental pipeline returned partial/failed
        results (e.g. HK/US markets, ETF, or AkShare outages).
        """
        blocks = self._get_fundamental_blocks(result)
        report_language = self._get_report_language(result)
        labels = get_report_labels(report_language)

        self._append_financial_summary(lines, blocks, labels)
        self._append_shareholder_return(lines, blocks, labels)
        # Skip duplicate TW institutional shares table when chip_structure or chip_unavailable_reason
        # already renders the richer lots/trend summary (normalize_chip_structure_availability moves
        # offshore institutional summaries into chip_unavailable_reason and clears chip_structure).
        dash = getattr(result, "dashboard", None)
        data_persp = (
            dash.get("data_perspective", {})
            if isinstance(dash, dict) and isinstance(dash.get("data_perspective"), dict)
            else {}
        )
        chip_struct = data_persp.get("chip_structure", {})
        chip_vals = list(chip_struct.values()) if isinstance(chip_struct, dict) else []
        chip_text = " ".join(
            str(v)
            for v in [*chip_vals, data_persp.get("chip_unavailable_reason", "")]
            if v
        )
        if not any(tok in chip_text for tok in ("三大法人", "3-Institutions")):
            self._append_institutional_flow(lines, blocks, labels)
        self._append_related_boards(lines, blocks, labels)

    def _append_financial_summary(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        report = blocks.get("financial_report") or {}
        growth = blocks.get("growth") or {}
        currency = report.get("currency") if isinstance(report.get("currency"), str) else None
        cells = {
            "report_date": self._format_text(report.get("report_date")),
            "revenue": self._format_amount_cn(report.get("revenue"), currency),
            "net_profit": self._format_amount_cn(report.get("net_profit_parent"), currency),
            "operating_cash_flow": self._format_amount_cn(report.get("operating_cash_flow"), currency),
            "roe": self._format_percent(report.get("roe") if report.get("roe") is not None else growth.get("roe")),
            "revenue_yoy": self._format_percent(growth.get("revenue_yoy")),
            "net_profit_yoy": self._format_percent(growth.get("net_profit_yoy")),
            "gross_margin": self._format_percent(growth.get("gross_margin")),
        }
        if all(v == "N/A" for v in cells.values()):
            return

        lines.extend([
            f"### 💼 {labels['financial_summary_heading']}",
            "",
            (
                f"| {labels['report_date_label']} | {labels['revenue_label']} | "
                f"{labels['net_profit_label']} | {labels['operating_cash_flow_label']} | "
                f"{labels['roe_label']} | {labels['revenue_yoy_label']} | "
                f"{labels['net_profit_yoy_label']} | {labels['gross_margin_label']} |"
            ),
            # 报告期居中，金额/比例右对齐 — 与现有市场快照风格保持一致
            "|:------:|-------:|-------:|-------:|------:|------:|------:|------:|",
            (
                f"| {cells['report_date']} | {cells['revenue']} | {cells['net_profit']} | "
                f"{cells['operating_cash_flow']} | {cells['roe']} | {cells['revenue_yoy']} | "
                f"{cells['net_profit_yoy']} | {cells['gross_margin']} |"
            ),
            "",
        ])

    def _append_shareholder_return(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        dividend = blocks.get("dividend") or {}
        report = blocks.get("financial_report") or {}
        # Dividends are paid in the trading currency (yfinance `info.currency`)
        # which can differ from the financial-statement currency (e.g. HK ADRs
        # often report `financialCurrency=CNY` but pay dividends in HKD).
        dividend_currency = dividend.get("currency") if isinstance(dividend.get("currency"), str) else None
        if not dividend_currency:
            dividend_currency = report.get("currency") if isinstance(report.get("currency"), str) else None
        events = dividend.get("events") if isinstance(dividend.get("events"), list) else []
        latest_event = events[0] if events else {}
        if not isinstance(latest_event, dict):
            latest_event = {}

        ttm_event_count = dividend.get("ttm_event_count")
        raw_cash = dividend.get("ttm_cash_dividend_per_share")
        raw_yield = dividend.get("ttm_dividend_yield_pct")
        cells = {
            "ttm_cash": self._format_per_share(raw_cash, dividend_currency),
            "ttm_count": str(ttm_event_count) if isinstance(ttm_event_count, int) else "N/A",
            "ttm_yield": self._format_percent(raw_yield),
            "latest_ex": self._format_text(latest_event.get("ex_dividend_date") or latest_event.get("event_date")),
        }
        if all(v == "N/A" for v in cells.values()):
            return
        # Hide noise-only all-zero shareholder-return tables for non-dividend growth stocks
        has_positive_cash = isinstance(raw_cash, (int, float)) and not isinstance(raw_cash, bool) and raw_cash > 0
        has_positive_yield = isinstance(raw_yield, (int, float)) and not isinstance(raw_yield, bool) and raw_yield > 0
        has_positive_count = isinstance(ttm_event_count, int) and not isinstance(ttm_event_count, bool) and ttm_event_count > 0
        has_latest_ex = cells["latest_ex"] != "N/A"
        if not (has_positive_cash or has_positive_yield or has_positive_count or has_latest_ex):
            return

        lines.extend([
            f"### 💵 {labels['shareholder_return_heading']}",
            "",
            (
                f"| {labels['ttm_cash_dividend_label']} | {labels['ttm_event_count_label']} | "
                f"{labels['ttm_dividend_yield_label']} | {labels['latest_ex_dividend_label']} |"
            ),
            "|---------------------:|----------:|--------:|:--------:|",
            (
                f"| {cells['ttm_cash']} | {cells['ttm_count']} | "
                f"{cells['ttm_yield']} | {cells['latest_ex']} |"
            ),
            "",
        ])

    @classmethod
    def _format_net_shares(cls, value: Any) -> str:
        """Format an institutional net buy/sell in 万股/亿股, signed (+ = net buy).

        Thresholds: abs >= 1e8 -> 亿股, >= 1e4 -> 万股, else 股. A value whose rounded
        figure reaches the next unit also moves up (99_999_999 -> 1.00 亿股, 9_999.6 ->
        1.00 万股). None/NaN/non-numeric -> N/A.
        """
        try:
            amount = float(value)
        except (TypeError, ValueError):
            return "N/A"
        if amount != amount:  # NaN
            return "N/A"
        sign = "+" if amount > 0 else ("-" if amount < 0 else "")
        a = abs(amount)
        # Compare the rounded figure too, so 99_999_999 reads 1.00 亿股 rather than 10000.00 万股.
        if a >= 1e8 or round(a / 1e4, 2) >= 1e4:
            return f"{sign}{a / 1e8:.2f} 亿股"
        if a >= 1e4 or round(a) >= 1e4:
            return f"{sign}{a / 1e4:.2f} 万股"
        return f"{sign}{a:.0f} 股"

    def _append_institutional_flow(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        """Append the 三大法人 (institutional flows) table — tw-only.

        Renders only when the institution block reached status='ok' (a Taiwan stock
        whose TWSE T86 / TPEx fetch succeeded); every other market keeps
        status='not_supported' and is skipped, so this is strictly additive.
        """
        if blocks.get("institution_status") != "ok":
            return
        inst = blocks.get("institution") or {}
        cells = {
            "foreign": self._format_net_shares(inst.get("foreign_net")),
            "trust": self._format_net_shares(inst.get("trust_net")),
            "dealer": self._format_net_shares(inst.get("dealer_net")),
            "total": self._format_net_shares(inst.get("total_net")),
        }
        if all(v == "N/A" for v in cells.values()):
            return
        date = self._format_text(inst.get("date"))
        source = self._format_text(inst.get("source"))
        lines.extend([
            f"### 📊 {labels['institutional_flow_heading']}（{date} · {source}）",
            "",
            f"> {labels['institutional_flow_note']}",
            "",
            (
                f"| {labels['inst_foreign_label']} | {labels['inst_trust_label']} | "
                f"{labels['inst_dealer_label']} | {labels['inst_total_label']} |"
            ),
            "|-----:|-----:|------:|------------:|",
            f"| {cells['foreign']} | {cells['trust']} | {cells['dealer']} | {cells['total']} |",
            "",
        ])

    def _append_related_boards(
        self,
        lines: List[str],
        blocks: Dict[str, Any],
        labels: Dict[str, str],
    ) -> None:
        belong_boards = blocks.get("belong_boards") or []
        if not belong_boards:
            return

        sector_signals: Dict[str, Tuple[str, float]] = {}
        concept_signals: Dict[str, Tuple[str, float]] = {}

        def add_signals(target: Dict[str, Tuple[str, float]], rows: Any, label: str) -> None:
            for item in rows or []:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name") or "").strip()
                if not name or name in target:
                    continue
                change_pct = _safe_float(item.get("change_pct"))
                if change_pct is not None:
                    target[name] = (label, change_pct)

        add_signals(sector_signals, blocks.get("sector_top"), labels["leading_board_label"])
        add_signals(sector_signals, blocks.get("sector_bottom"), labels["lagging_board_label"])
        add_signals(concept_signals, blocks.get("concept_top"), labels["leading_board_label"])
        add_signals(concept_signals, blocks.get("concept_bottom"), labels["lagging_board_label"])

        def resolve_board_type(name: str, board_type: str) -> str:
            normalized_type = board_type.strip().lower()
            sector_signal = sector_signals.get(name)
            concept_signal = concept_signals.get(name)
            if concept_signal and not sector_signal:
                return "concept"
            if sector_signal and not concept_signal:
                return "sector"

            normalized_name = name.strip().lower()
            if any(marker in normalized_name for marker in ("概念", "题材", "concept", "theme")):
                return "concept"
            if any(marker in normalized_name for marker in ("行业", "industry", "sector")):
                return "sector"

            if normalized_type in {"概念", "概念板块", "题材", "concept", "theme"}:
                return "concept"
            if normalized_type in {"行业", "行业板块", "industry", "sector"}:
                return "sector"
            # A-share belong_boards may omit type for concept/theme labels.
            # Keep a deterministic display type instead of leaking N/A.
            return "concept"

        def resolve_signal(name: str, board_group: str) -> Tuple[Optional[str], Optional[float]]:
            if board_group == "sector":
                return sector_signals.get(name, (None, None))
            if board_group == "concept":
                return concept_signals.get(name, (None, None))
            sector_signal = sector_signals.get(name)
            concept_signal = concept_signals.get(name)
            if sector_signal and not concept_signal:
                return sector_signal
            if concept_signal and not sector_signal:
                return concept_signal
            return None, None

        def board_type_label(board_group: str) -> str:
            if board_group == "sector":
                return labels["industry_boards_heading"]
            return labels["concept_boards_heading"]

        # Pre-resolve rows so signal-bearing boards can show their own
        # percentage, while boards without a matching change stay plain.
        prepared: List[Tuple[str, str, Optional[str], Optional[float]]] = []
        for raw in belong_boards[:5]:
            if not isinstance(raw, dict):
                continue
            name = str(raw.get("name") or "").strip()
            if not name:
                continue
            board_type = self._format_text(raw.get("type"))
            board_group = resolve_board_type(name, board_type)
            status_text, change_pct = resolve_signal(name, board_group)
            prepared.append((name, board_type_label(board_group), status_text, change_pct))

        if not prepared:
            return

        lines.append(f"### 🧩 {labels['related_boards_heading']}")
        lines.append("")
        has_signal = any(status is not None and change_pct is not None for _, _, status, change_pct in prepared)
        if has_signal:
            for name, board_type, status_text, change_pct in prepared:
                details = []
                if status_text is not None and change_pct is not None:
                    details.append(f"{board_type} {status_text} {change_pct:+.2f}%")
                suffix = f" ({', '.join(details)})" if details else ""
                lines.append(f"- {name}{suffix}")
        else:
            lines.append(" / ".join(name for name, _, _, _ in prepared))
        lines.append("")

    def _should_use_image_for_channel(
        self, channel: NotificationChannel, image_bytes: Optional[bytes]
    ) -> bool:
        """
        Decide whether to send as image for the given channel (Issue #289).

        Fallback rules (send as Markdown text instead of image):
        - image_bytes is None: conversion failed / imgkit not installed / content over max_chars
        - WeChat: image exceeds ~2MB limit
        """
        if channel.value not in self._markdown_to_image_channels or image_bytes is None:
            return False
        if channel == NotificationChannel.WECHAT and len(image_bytes) > WECHAT_IMAGE_MAX_BYTES:
            logger.warning(
                "WeCom image size exceeds limit (%d bytes), falling back to Markdown text",
                len(image_bytes),
            )
            return False
        return True

    @staticmethod
    def _sanitize_notification_diagnostics(text: Any) -> str:
        return sanitize_diagnostic_text(text)

    def _send_to_static_channel(
        self,
        channel: NotificationChannel,
        content: str,
        *,
        image_bytes: Optional[bytes],
        email_stock_codes: Optional[List[str]],
        email_send_to_all: bool,
        route_type: Optional[str] = None,
    ) -> bool:
        use_image = self._should_use_image_for_channel(channel, image_bytes)
        sanitized_content = strip_hidden_markdown_metadata(content).strip()
        if channel == NotificationChannel.WECHAT:
            if use_image:
                return self._send_wechat_image(image_bytes)
            return self.send_to_wechat(content)
        if channel == NotificationChannel.FEISHU:
            if getattr(self, "_feishu_send_as_file", False) and route_type == "report":
                date_str = datetime.now().strftime('%Y%m%d')
                filepath = self.save_report_to_file(
                    sanitized_content, filename=f"report_{date_str}.md"
                )
                return self.send_feishu_file(filepath)
            return self.send_to_feishu(sanitized_content)
        if channel == NotificationChannel.DINGTALK:
            return self.send_to_dingtalk(sanitized_content)
        if channel == NotificationChannel.TELEGRAM:
            if use_image:
                return self._send_telegram_photo(image_bytes)
            return self.send_to_telegram(content)
        if channel == NotificationChannel.EMAIL:
            receivers = None
            if email_send_to_all and self._stock_email_groups:
                receivers = self.get_all_email_receivers()
            elif email_stock_codes and self._stock_email_groups:
                receivers = self.get_receivers_for_stocks(email_stock_codes)
            if use_image:
                return self._send_email_with_inline_image(image_bytes, receivers=receivers)
            return self.send_to_email(
                sanitized_content,
                receivers=receivers,
            )
        if channel == NotificationChannel.PUSHOVER:
            return self.send_to_pushover(content)
        if channel == NotificationChannel.NTFY:
            return self.send_to_ntfy(sanitized_content)
        if channel == NotificationChannel.GOTIFY:
            return self.send_to_gotify(sanitized_content)
        if channel == NotificationChannel.PUSHPLUS:
            return self.send_to_pushplus(sanitized_content)
        if channel == NotificationChannel.SERVERCHAN3:
            return self.send_to_serverchan3(sanitized_content)
        if channel == NotificationChannel.CUSTOM:
            if use_image:
                return self._send_custom_webhook_image(image_bytes, fallback_content=content)
            return self.send_to_custom(sanitized_content)
        if channel == NotificationChannel.DISCORD:
            return self.send_to_discord(content)
        if channel == NotificationChannel.SLACK:
            if use_image:
                return self._send_slack_image(image_bytes, fallback_content=content)
            return self.send_to_slack(content)
        if channel == NotificationChannel.ASTRBOT:
            return self.send_to_astrbot(sanitized_content)
        logger.warning(f"Unsupported notification channel: {channel}")
        return False

    def send_with_results(
        self,
        content: str,
        email_stock_codes: Optional[List[str]] = None,
        email_send_to_all: bool = False,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
        structured_payload: Optional[Dict[str, Any]] = None,
    ) -> NotificationDispatchResult:
        """
        Send a notification and return per-channel diagnostics.

        ``send()`` keeps the historical bool API and delegates here.

        Fallback rules (Markdown-to-image, Issue #289):
        - When image_bytes is None (conversion failed / imgkit not installed /
          content over max_chars): all channels configured for image will send
          as Markdown text instead.
        - When WeChat image exceeds ~2MB: that channel falls back to Markdown text.

        Args:
            content: 消息内容（Markdown 格式）
            email_stock_codes: 股票代码列表（可选，用于邮件渠道路由到对应分组邮箱，Issue #268）
            email_send_to_all: 邮件是否发往所有配置邮箱（用于大盘复盘等无股票归属的内容）
            route_type: 通知路由类型；None 保持旧行为，report/alert/system_error 按配置过滤静态渠道
            severity: 通知严重级别；未设置时按路由类型推断
            dedup_key: 可选稳定去重 key；未设置时使用内容 hash
            cooldown_key: 可选冷却 key；未设置时使用路由/级别默认 key
            structured_payload: 可选的个股或市场结构化结果，仅用于图片模板精确填充

        Returns:
            Structured dispatch diagnostics.
        """
        context_success = self.send_to_context(content)
        if not self.should_broadcast_static_channels():
            if context_success:
                logger.info("Sent via context session, skipping static notification channels")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning("Interactive context delivery failed; static notification channels skipped")
            return NotificationDispatchResult(
                dispatched=True,
                success=False,
                status="all_failed",
                channel_results=[
                    ChannelAttemptResult(
                        channel="__context__",
                        success=False,
                        error_code="send_failed",
                        retryable=True,
                    )
                ],
                message="interactive context delivery failed; static channels skipped",
            )

        if not self._available_channels:
            if context_success:
                logger.info("Sent via message context channel (no other notification channels configured)")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning("Notification service unavailable, skipping")
            return NotificationDispatchResult(
                dispatched=False,
                success=False,
                status="no_channel",
                message="notification service unavailable",
            )

        target_channels = self.get_channels_for_route(route_type)
        if not target_channels:
            if context_success:
                logger.info("Sent via message context channel (no other channels after routing)")
                return NotificationDispatchResult(
                    dispatched=True,
                    success=True,
                    status="sent",
                    channel_results=[ChannelAttemptResult(channel="__context__", success=True)],
                )
            logger.warning(
                "Notification route %s matched no configured channels, skipping static notification channels",
                route_type,
            )
            return NotificationDispatchResult(
                dispatched=False,
                success=False,
                status="no_channel",
                message=f"notification route {route_type} has no configured channel",
            )

        noise_decision = self.evaluate_noise_control(
            content,
            route_type=route_type,
            severity=severity,
            dedup_key=dedup_key,
            cooldown_key=cooldown_key,
        )
        if not noise_decision.should_send:
            logger.info(noise_decision.message)
            status = "sent" if context_success else "noise_suppressed"
            results = [ChannelAttemptResult(channel="__context__", success=True)] if context_success else []
            return NotificationDispatchResult(
                dispatched=bool(context_success),
                success=bool(context_success),
                status=status,
                channel_results=results,
                message=noise_decision.message,
            )

        # Markdown to image (Issue #289): convert once if any channel needs it.
        # Per-channel decision via _should_use_image_for_channel (see send() docstring for fallback rules).
        image_bytes = None
        channels_needing_image = {
            ch for ch in target_channels
            if ch.value in self._markdown_to_image_channels
            and ch not in {NotificationChannel.NTFY, NotificationChannel.GOTIFY}
        }
        if channels_needing_image:
            from src.md2img import markdown_to_image
            image_bytes = markdown_to_image(
                content,
                max_chars=self._markdown_to_image_max_chars,
                structured_payload=structured_payload,
            )
            if image_bytes:
                logger.info("Markdown converted to image, sending image to %s",
                            [ch.value for ch in channels_needing_image])
            elif channels_needing_image:
                try:
                    from src.config import get_config
                    engine = getattr(get_config(), "md2img_engine", "wkhtmltoimage")
                except Exception:
                    engine = "wkhtmltoimage"
                hint = (
                    "npm i -g markdown-to-file" if engine == "markdown-to-file"
                    else "wkhtmltopdf (apt install wkhtmltopdf / brew install wkhtmltopdf)"
                )
                logger.warning(
                    "Markdown-to-image conversion failed, falling back to text. "
                    "Check MARKDOWN_TO_IMAGE_CHANNELS and install %s",
                    hint,
                )

        channel_names = ', '.join(ChannelDetector.get_channel_name(ch) for ch in target_channels)
        logger.info(f"Sending notification to {len(target_channels)} channel(s): {channel_names}")

        success_count = 0
        fail_count = 0
        channel_results: List[ChannelAttemptResult] = []

        for channel in target_channels:
            channel_name = ChannelDetector.get_channel_name(channel)
            started_at = time.monotonic()
            try:
                result = self._send_to_static_channel(
                    channel,
                    content,
                    image_bytes=image_bytes,
                    email_stock_codes=email_stock_codes,
                    email_send_to_all=email_send_to_all,
                    route_type=route_type,
                )
                latency_ms = int((time.monotonic() - started_at) * 1000)

                if result:
                    success_count += 1
                else:
                    fail_count += 1
                channel_results.append(
                    ChannelAttemptResult(
                        channel=channel.value,
                        success=bool(result),
                        error_code=None if result else "send_failed",
                        retryable=not bool(result),
                        latency_ms=latency_ms,
                    )
                )

            except Exception as e:
                logger.error(f"{channel_name} send failed: {e}")
                fail_count += 1
                channel_results.append(
                    ChannelAttemptResult(
                        channel=channel.value,
                        success=False,
                        error_code="exception",
                        retryable=True,
                        latency_ms=int((time.monotonic() - started_at) * 1000),
                        diagnostics=self._sanitize_notification_diagnostics(str(e)),
                    )
                )

        logger.info(f"Notification dispatch completed: {success_count} succeeded, {fail_count} failed")
        if success_count > 0:
            self.record_noise_control(noise_decision)
        else:
            self.release_noise_control(noise_decision)
        success = success_count > 0 or context_success
        if success_count > 0 and fail_count > 0:
            status = "partial_failed"
        elif success_count > 0 or context_success:
            status = "sent"
        else:
            status = "all_failed"
        if context_success:
            channel_results.insert(0, ChannelAttemptResult(channel="__context__", success=True))
        return NotificationDispatchResult(
            dispatched=True,
            success=success,
            status=status,
            channel_results=channel_results,
        )

    def send(
        self,
        content: str,
        email_stock_codes: Optional[List[str]] = None,
        email_send_to_all: bool = False,
        route_type: Optional[str] = None,
        severity: Optional[str] = None,
        dedup_key: Optional[str] = None,
        cooldown_key: Optional[str] = None,
        structured_payload: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        统一发送接口 - 向所有已配置的渠道发送。

        Returns:
            是否至少有一个渠道发送成功
        """
        result = self.send_with_results(
            content,
            email_stock_codes=email_stock_codes,
            email_send_to_all=email_send_to_all,
            route_type=route_type,
            severity=severity,
            dedup_key=dedup_key,
            cooldown_key=cooldown_key,
            structured_payload=structured_payload,
        )
        return bool(result.success)

    def save_report_to_file(
        self,
        content: str,
        filename: Optional[str] = None
    ) -> str:
        """
        保存日报到本地文件

        Args:
            content: 日报内容
            filename: 文件名（可选，默认按日期生成）

        Returns:
            保存的文件路径
        """
        from pathlib import Path

        if filename is None:
            date_str = datetime.now().strftime('%Y%m%d')
            filename = f"report_{date_str}.md"

        # 确保 reports 目录存在（使用项目根目录下的 reports）
        reports_dir = Path(__file__).parent.parent / 'reports'
        reports_dir.mkdir(parents=True, exist_ok=True)

        filepath = reports_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)

        logger.info(f"Daily report saved to: {filepath}")
        return str(filepath)

    def save_and_send_feishu_file(
        self,
        content: str,
        filename: Optional[str] = None,
    ) -> bool:
        """
        Save report content to a local markdown file and upload it to Feishu.

        This is a convenience wrapper around :meth:`save_report_to_file` +
        :meth:`send_feishu_file`.

        Args:
            content: Report content (Markdown).
            filename: Optional file name; auto-generated from date when omitted.

        Returns:
            Whether the Feishu file upload succeeded.
        """
        filepath = self.save_report_to_file(
            strip_hidden_markdown_metadata(content).strip(),
            filename=filename,
        )
        logger.info("Uploading file to Feishu: %s", filepath)
        return self.send_feishu_file(filepath)


class NotificationBuilder:
    """
    通知消息构建器

    提供便捷的消息构建方法
    """

    @staticmethod
    def build_simple_alert(
        title: str,
        content: str,
        alert_type: str = "info"
    ) -> str:
        """
        构建简单的提醒消息

        Args:
            title: 标题
            content: 内容
            alert_type: 类型（info, warning, error, success）
        """
        emoji_map = {
            "info": "ℹ️",
            "warning": "⚠️",
            "error": "❌",
            "success": "✅",
        }
        emoji = emoji_map.get(alert_type, "📢")

        return f"{emoji} **{title}**\n\n{content}"

    @staticmethod
    def build_stock_summary(results: List[AnalysisResult]) -> str:
        """
        构建股票摘要（简短版）

        适用于快速通知
        """
        report_language = normalize_report_language(
            next((getattr(result, "report_language", None) for result in results if getattr(result, "report_language", None)), None)
        )
        labels = get_report_labels(report_language)
        lines = [f"📊 **{labels['summary_heading']}**", ""]

        for r in sorted(results, key=lambda x: x.sentiment_score, reverse=True):
            display_action = display_action_fields_for_result(
                r,
                report_language=report_language,
            )["action"]
            signal_action = {
                "buy": "buy",
                "add": "buy",
                "hold": "hold",
                "reduce": "reduce",
                "sell": "sell",
                "watch": "watch",
                "avoid": "hold",
                "alert": "sell",
            }.get(display_action)
            display_advice = display_operation_advice_for_result(
                r,
                report_language=report_language,
            )
            signal_text, emoji, _ = get_signal_level(
                signal_action or display_advice,
                r.sentiment_score,
                report_language,
            )
            name = get_localized_stock_name(r.name, r.code, report_language)
            lines.append(
                f"{emoji} {name}({r.code}): {display_advice} | "
                f"{labels['score_label']} {r.sentiment_score}"
            )

        return "\n".join(lines)


# 便捷函数
def get_notification_service() -> NotificationService:
    """获取通知服务实例"""
    return NotificationService()


def send_daily_report(results: List[AnalysisResult]) -> bool:
    """
    发送每日报告的快捷方式

    自动识别渠道并推送
    """
    service = get_notification_service()

    # 生成报告
    report = service.generate_daily_report(results)

    # 保存到本地
    service.save_report_to_file(report)

    # 推送到配置的渠道（自动识别）
    return service.send(report)


if __name__ == "__main__":
    # 测试代码
    logging.basicConfig(level=logging.DEBUG)
    from src.analyzer import AnalysisResult

    # 模拟分析结果
    test_results = [
        AnalysisResult(
            code='600519',
            name='贵州茅台',
            sentiment_score=75,
            trend_prediction='看多',
            analysis_summary='技术面强势，消息面利好',
            operation_advice='买入',
            technical_analysis='放量突破 MA20，MACD 金叉',
            news_summary='公司发布分红公告，业绩超预期',
        ),
        AnalysisResult(
            code='000001',
            name='平安银行',
            sentiment_score=45,
            trend_prediction='震荡',
            analysis_summary='横盘整理，等待方向',
            operation_advice='持有',
            technical_analysis='均线粘合，成交量萎缩',
            news_summary='近期无重大消息',
        ),
        AnalysisResult(
            code='300750',
            name='宁德时代',
            sentiment_score=35,
            trend_prediction='看空',
            analysis_summary='技术面走弱，注意风险',
            operation_advice='卖出',
            technical_analysis='跌破 MA10 支撑，量能不足',
            news_summary='行业竞争加剧，毛利率承压',
        ),
    ]

    service = NotificationService()

    # 显示检测到的渠道
    print("=== 通知渠道检测 ===")
    print(f"当前渠道: {service.get_channel_names()}")
    print(f"渠道列表: {service.get_available_channels()}")
    print(f"服务可用: {service.is_available()}")

    # 生成日报
    print("\n=== 生成日报测试 ===")
    report = service.generate_daily_report(test_results)
    print(report)

    # 保存到文件
    print("\n=== 保存日报 ===")
    filepath = service.save_report_to_file(report)
    print(f"保存成功: {filepath}")

    # 推送测试
    if service.is_available():
        print(f"\n=== 推送测试（{service.get_channel_names()}）===")
        success = service.send(report)
        print(f"推送结果: {'成功' if success else '失败'}")
    else:
        print("\n通知渠道未配置，跳过推送测试")
