# -*- coding: utf-8 -*-
"""
Telegram 发送提醒服务

职责：
1. 通过 Telegram Bot API 发送 文本消息
2. 通过 Telegram Bot API 发送 图片消息
"""
import logging
import re
import threading
import time
from typing import Any, Optional
import requests

from src.config import Config
from src.formatters import (
    _custom_unit_to_index,
    escape_telegram_non_link_markdown_chars,
    strip_hidden_markdown_metadata,
    utf16_len,
)


logger = logging.getLogger(__name__)

_OPENCC_LOCK = threading.Lock()
_OPENCC_CONVERTER: Optional[Any] = None
_OPENCC_INIT_ATTEMPTED = False
_TELEGRAM_URL_RE = re.compile(
    r"(\[[^\]]+\]\()([^)]+)(\))|(https?://[^\s)\]>]+)"
)
_TELEGRAM_BOT_TOKEN_RE = re.compile(r"bot[^/\s\"']+")


def _redact_telegram_token(text: Any) -> str:
    """Mask Telegram Bot API token segments (bot<token>) before writing to logs."""
    return _TELEGRAM_BOT_TOKEN_RE.sub("bot***", str(text))


def _get_s2twp_converter() -> Optional[Any]:
    """Return a thread-safe cached OpenCC s2twp converter, or None if unavailable."""
    global _OPENCC_CONVERTER, _OPENCC_INIT_ATTEMPTED
    if _OPENCC_INIT_ATTEMPTED:
        return _OPENCC_CONVERTER
    with _OPENCC_LOCK:
        if _OPENCC_INIT_ATTEMPTED:
            return _OPENCC_CONVERTER
        try:
            try:
                from opencc import OpenCC
            except ImportError as exc:
                logger.warning("OpenCC not installed; skipping Taiwan Traditional Chinese conversion: %s", exc)
                return None

            converter = None
            last_exc: Optional[Exception] = None
            for config_name in ("s2twp", "s2twp.json"):
                try:
                    candidate = OpenCC(config_name)
                    # Eagerly warm up internal dictionaries inside the lock so concurrent convert() calls stay read-only.
                    candidate.convert("")
                    converter = candidate
                    break
                except Exception as exc:  # noqa: BLE001 - fail-open to avoid blocking notifications
                    last_exc = exc
            if converter is None:
                logger.warning(
                    "Failed to initialize OpenCC s2twp converter; sending original Telegram content: %s",
                    last_exc,
                )
                return None

            _OPENCC_CONVERTER = converter
            return _OPENCC_CONVERTER
        finally:
            _OPENCC_INIT_ATTEMPTED = True


class TelegramSender:

    def __init__(self, config: Config):
        """
        初始化 Telegram 配置

        Args:
            config: 配置对象
        """
        self._telegram_config = {
            'bot_token': getattr(config, 'telegram_bot_token', None),
            'chat_id': getattr(config, 'telegram_chat_id', None),
            'message_thread_id': getattr(config, 'telegram_message_thread_id', None),
        }

    def _is_telegram_configured(self) -> bool:
        """检查 Telegram 配置是否完整"""
        return bool(self._telegram_config['bot_token'] and self._telegram_config['chat_id'])

    @staticmethod
    def _convert_to_traditional_chinese(text: str) -> str:
        """Convert Simplified Chinese text to Taiwan Traditional Chinese (OpenCC s2twp) while preserving URLs."""
        if not text:
            return text
        converter = _get_s2twp_converter()
        if converter is None:
            return text
        try:
            parts: list[str] = []
            last_end = 0
            for match in _TELEGRAM_URL_RE.finditer(text):
                start, end = match.span()
                if start > last_end:
                    parts.append(converter.convert(text[last_end:start]))
                if match.group(1) is not None:
                    # Markdown link: convert [label], preserve (url)
                    parts.append(converter.convert(match.group(1)))
                    parts.append(match.group(2))
                    parts.append(match.group(3))
                else:
                    # Bare URL: keep verbatim
                    parts.append(match.group(4))
                last_end = end
            if last_end < len(text):
                parts.append(converter.convert(text[last_end:]))
            return "".join(parts)
        except Exception as exc:  # noqa: BLE001 - fail-open to avoid dropping Telegram messages
            logger.warning("OpenCC s2twp conversion failed; sending original Telegram content: %s", exc)
            return text

    def send_to_telegram(
        self,
        content: str,
        *,
        chat_id: Optional[str] = None,
        message_thread_id: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """
        推送消息到 Telegram 机器人

        Telegram Bot API 格式：
        POST https://api.telegram.org/bot<token>/sendMessage
        {
            "chat_id": "xxx",
            "text": "消息内容",
            "parse_mode": "Markdown"
        }

        Args:
            content: 消息内容（Markdown 格式）

        Returns:
            是否发送成功
        """
        target_chat_id = chat_id if chat_id is not None else self._telegram_config.get("chat_id")
        target_message_thread_id = (
            message_thread_id
            if message_thread_id is not None
            else self._telegram_config.get("message_thread_id")
        )

        if not (self._telegram_config["bot_token"] and target_chat_id):
            logger.warning("Telegram configuration incomplete, skipping")
            return False

        bot_token = self._telegram_config['bot_token']
        chat_id = target_chat_id
        message_thread_id = target_message_thread_id

        try:
            # Telegram API 端点
            api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

            # Telegram 消息最大长度 4096（按 UTF-16 code unit 计）
            max_length = 4096

            sanitized_content = strip_hidden_markdown_metadata(content).strip()
            if not sanitized_content:
                logger.warning("Telegram message content is empty, skipping")
                return False

            converted_content = self._convert_to_traditional_chinese(sanitized_content)
            telegram_content = self._convert_to_telegram_markdown(converted_content)

            if utf16_len(telegram_content) <= max_length:
                # 单条消息发送（复用已转换的 telegram_content，避免重复转义）
                return self._send_telegram_message(
                    api_url,
                    chat_id,
                    telegram_content,
                    message_thread_id,
                    timeout_seconds=timeout_seconds,
                    markdown_converted=True,
                    plain_fallback_text=converted_content,
                )
            else:
                # 按 Markdown 转义后的最终 payload 分段，避免转义字符使请求超限
                return self._send_telegram_chunked(
                    api_url,
                    chat_id,
                    telegram_content,
                    max_length,
                    message_thread_id,
                    timeout_seconds=timeout_seconds,
                )

        except Exception as e:
            logger.error("Failed to send Telegram message: %s", _redact_telegram_token(e))
            import traceback
            logger.debug("%s", _redact_telegram_token(traceback.format_exc()))
            return False

    def _send_telegram_message(
        self,
        api_url: str,
        chat_id: str,
        text: str,
        message_thread_id: Optional[str] = None,
        *,
        timeout_seconds: Optional[float] = None,
        markdown_converted: bool = False,
        plain_fallback_text: Optional[str] = None,
    ) -> bool:
        """Send a single Telegram message with exponential backoff retry (Fixes #287)"""
        # Convert Markdown to Telegram-compatible format
        telegram_text = text if markdown_converted else self._convert_to_telegram_markdown(text)
        fallback_text = plain_fallback_text if plain_fallback_text is not None else text

        payload = {
            "chat_id": chat_id,
            "text": telegram_text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True
        }

        if message_thread_id:
            payload['message_thread_id'] = message_thread_id

        max_retries = 3
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.post(api_url, json=payload, timeout=timeout_seconds or 10)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                safe_err = _redact_telegram_token(e)
                if attempt < max_retries:
                    delay = 2 ** attempt  # 2s, 4s
                    logger.warning(
                        "Telegram request failed (attempt %d/%d): %s, retrying in %ds...",
                        attempt,
                        max_retries,
                        safe_err,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                else:
                    logger.error(
                        "Telegram request failed after %d attempts: %s",
                        max_retries,
                        safe_err,
                    )
                    return False

            if response.status_code == 200:
                result = response.json()
                if result.get('ok'):
                    logger.info("Telegram message sent successfully")
                    return True
                else:
                    error_desc = result.get('description', 'unknown error')
                    logger.error(f"Telegram returned error: {error_desc}")

                    # If Markdown parsing failed, fall back to plain text
                    if self._should_fallback_to_plain_text(error_desc=error_desc):
                        if self._send_plain_text_fallback(api_url, payload, fallback_text, timeout_seconds=timeout_seconds):
                            return True

                    return False
            elif response.status_code == 429:
                if attempt < max_retries:
                    retry_after = self._get_telegram_retry_after_seconds(response, attempt)
                    logger.warning(f"Telegram rate limited, retrying in {retry_after}s "
                                   f"(attempt {attempt}/{max_retries})...")
                    time.sleep(retry_after)
                    continue
                else:
                    logger.error(f"Telegram rate limited after {max_retries} attempts")
                    return False
            else:
                if attempt < max_retries and response.status_code >= 500:
                    delay = 2 ** attempt
                    logger.warning(f"Telegram server error HTTP {response.status_code} "
                                   f"(attempt {attempt}/{max_retries}), retrying in {delay}s...")
                    time.sleep(delay)
                    continue
                if self._should_fallback_to_plain_text(response_text=response.text):
                    if self._send_plain_text_fallback(api_url, payload, fallback_text, timeout_seconds=timeout_seconds):
                        return True
                logger.error(f"Telegram request failed: HTTP {response.status_code}")
                logger.error(f"Response body: {response.text}")
                return False

        return False

    @staticmethod
    def _get_telegram_retry_after_seconds(response: requests.Response, attempt: int) -> int:
        try:
            retry_after = response.json().get("parameters", {}).get("retry_after")
        except (AttributeError, ValueError):
            retry_after = None

        for value in (retry_after, response.headers.get("Retry-After")):
            try:
                delay = int(value)
            except (TypeError, ValueError, OverflowError):
                continue
            if delay >= 0:
                return delay

        return 2 ** attempt

    @staticmethod
    def _should_fallback_to_plain_text(error_desc: str = "", response_text: str = "") -> bool:
        """Detect Telegram Markdown parsing failures that should retry as plain text."""
        haystack = f"{error_desc}\n{response_text}".lower()
        markers = (
            "can't parse entities",
            "can't parse entity",
            "can't find end of the entity",
            "parse entities",
            "parse_mode",
            "markdown",
        )
        return any(marker in haystack for marker in markers)

    def _send_plain_text_fallback(
        self,
        api_url: str,
        payload: dict,
        text: str,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """Retry Telegram send without parse_mode when Markdown parsing fails."""
        logger.info("Telegram Markdown parsing failed, retrying in plain text...")
        plain_payload = dict(payload)
        plain_payload.pop('parse_mode', None)
        plain_payload['text'] = text

        try:
            response = requests.post(api_url, json=plain_payload, timeout=timeout_seconds or 10)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            logger.error("Telegram plain-text fallback failed: %s", _redact_telegram_token(e))
            return False

        if response.status_code == 200:
            try:
                result = response.json()
            except ValueError:
                logger.error("Telegram plain-text fallback failed: response is not valid JSON")
                logger.error(f"Response body: {response.text}")
                return False

            if result.get('ok'):
                logger.info("Telegram message sent successfully (plain text)")
                return True

            logger.error("Telegram plain-text fallback failed: Telegram API returned ok=false")
            logger.error(f"Response body: {response.text}")
            return False

        logger.error(f"Telegram plain-text fallback failed: HTTP {response.status_code}")
        logger.error(f"Response body: {response.text}")
        return False

    def _send_telegram_chunked(
        self,
        api_url: str,
        chat_id: str,
        content: str,
        max_length: int,
        message_thread_id: Optional[str] = None,
        *,
        timeout_seconds: Optional[float] = None,
    ) -> bool:
        """按已转换的 Telegram Markdown payload 分段发送长消息。"""
        # 按段落分割
        sections = content.split("\n---\n")
        delimiter = "\n---\n"
        delimiter_length = len(delimiter)

        current_chunk = []
        current_length = 0
        all_success = True
        chunk_index = 1

        def _flush_chunk() -> bool:
            nonlocal current_chunk, current_length, chunk_index, all_success
            if not current_chunk:
                return all_success

            chunk_content = "\n---\n".join(current_chunk)
            logger.info(f"Sending Telegram message chunk {chunk_index}...")
            chunk_index += 1
            current_chunk = []
            current_length = 0
            if not self._send_telegram_message(
                api_url,
                chat_id,
                chunk_content,
                message_thread_id,
                timeout_seconds=timeout_seconds,
                markdown_converted=True,
            ):
                all_success = False
            return all_success

        def _split_long_section(section: str, limit: int) -> list[str]:
            chunks: list[str] = []
            while utf16_len(section) > limit:
                cut = max(1, _custom_unit_to_index(section, limit, utf16_len))
                chunks.append(section[:cut])
                section = section[cut:]
            chunks.append(section)
            return chunks

        for section in sections:
            if utf16_len(section) > max_length:
                # 单段超限时强制切片，避免依赖“\\n---\\n”边界导致的整段超长发送
                if not _flush_chunk():
                    return False
                for long_chunk in _split_long_section(section, max_length):
                    logger.info(f"Sending Telegram message chunk {chunk_index}...")
                    chunk_index += 1
                    if not self._send_telegram_message(
                        api_url,
                        chat_id,
                        long_chunk,
                        message_thread_id,
                        timeout_seconds=timeout_seconds,
                        markdown_converted=True,
                    ):
                        all_success = False
                continue

            additional_length = utf16_len(section)
            if current_chunk:
                additional_length += delimiter_length

            if current_length + additional_length > max_length:
                _flush_chunk()
                current_chunk = [section]
                current_length = utf16_len(section)
                continue

            current_chunk.append(section)
            current_length += additional_length

        # 发送最后一块
        if not _flush_chunk():
            return False

        return all_success

    def _send_telegram_photo(self, image_bytes: bytes) -> bool:
        """Send image via Telegram sendPhoto API (Issue #289)."""
        if not self._is_telegram_configured():
            return False
        bot_token = self._telegram_config['bot_token']
        chat_id = self._telegram_config['chat_id']
        message_thread_id = self._telegram_config.get('message_thread_id')
        api_url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
        try:
            data = {"chat_id": chat_id}
            if message_thread_id:
                data['message_thread_id'] = message_thread_id
            files = {"photo": ("report.png", image_bytes, "image/png")}
            response = requests.post(api_url, data=data, files=files, timeout=30)
            if response.status_code == 200 and response.json().get('ok'):
                logger.info("Telegram image sent successfully")
                return True
            logger.error("Telegram image send failed: %s", response.text[:200])
            return False
        except Exception as e:
            logger.error("Telegram image send exception: %s", _redact_telegram_token(e))
            return False

    @staticmethod
    def _is_markdown_table_separator(line: str) -> bool:
        stripped = line.strip()
        if "|" not in stripped:
            return False
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 2:
            return False
        return all(bool(re.fullmatch(r":?-{3,}:?", c)) for c in cells)

    @staticmethod
    def _split_markdown_table_row(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    @classmethod
    def _format_markdown_table_for_mobile(cls, headers: list[str], rows: list[list[str]]) -> list[str]:
        """Render a Markdown table into mobile-readable bullet lines for Telegram."""
        if not headers or not rows:
            return []
        col_count = len(headers)
        out: list[str] = []

        # 2-column key-value tables (e.g. 價格指標 / 操作點位 / 持倉建議)
        if col_count == 2:
            for row in rows:
                key = row[0] if len(row) > 0 else ""
                val = row[1] if len(row) > 1 else ""
                if key and val:
                    out.append(f"• {key}：{val}")
                elif key or val:
                    out.append(f"• {key or val}")
            return out

        # Single-row wide tables (e.g. 當日行情 10 欄 / 財務摘要 / 股東回報 / 盤中決策護欄)
        if len(rows) == 1:
            row = rows[0]
            pairs: list[str] = []
            for idx, header in enumerate(headers):
                val = row[idx] if idx < len(row) else ""
                if not header and not val:
                    continue
                pairs.append(f"{header}：{val}" if header else val)
            buf: list[str] = []
            for pair in pairs:
                if len(pair) > 22:
                    if buf:
                        out.append("• " + "｜".join(buf))
                        buf = []
                    out.append(f"• {pair}")
                else:
                    buf.append(pair)
                    if len(buf) == 2:
                        out.append("• " + "｜".join(buf))
                        buf = []
            if buf:
                out.append("• " + "｜".join(buf))
            return out

        # 3-column summary tables (e.g. 集中市場指標（TWSE）/ 三大法人（TWSE）):
        # render column-0 header once as a sub-heading instead of repeating it on every bullet row.
        if col_count == 3:
            if headers[0]:
                out.append(f"📌 **{headers[0]}**")
            for row in rows:
                c0 = row[0] if len(row) > 0 else ""
                c1 = row[1] if len(row) > 1 else ""
                c2 = row[2] if len(row) > 2 else ""
                if c0 and c1:
                    note = f"（{c2}）" if c2 and c2 not in ("-", "—", "N/A") else ""
                    out.append(f"• {c0}：{c1}{note}")
                else:
                    parts = [v for v in (c0, c1, c2) if v and v not in ("-", "—", "N/A")]
                    if parts:
                        out.append("• " + "｜".join(parts))
            return out

        # Multi-row 4+ column tables (e.g. 歷史訊號對比 / 主要指數 / 策略勝率追蹤):
        # lead with row[0] directly (self-identifying) and skip N/A trailing cells.
        for row in rows:
            lead = row[0] if len(row) > 0 else ""
            parts: list[str] = []
            for idx in range(1, col_count):
                header = headers[idx]
                val = row[idx] if idx < len(row) else ""
                if not val or val == "N/A":
                    continue
                if header:
                    parts.append(f"{header} {val}")
                else:
                    parts.append(val)
            if lead and parts:
                out.append(f"• {lead}：" + "｜".join(parts))
            elif lead:
                out.append(f"• {lead}")
            elif parts:
                out.append("• " + "｜".join(parts))
        return out

    @classmethod
    def _convert_markdown_tables_to_mobile_lines(cls, text: str) -> str:
        """Replace Markdown pipe tables with mobile-friendly bullet blocks."""
        lines = text.splitlines()
        output: list[str] = []
        i = 0
        n = len(lines)
        while i < n:
            if (
                i + 1 < n
                and "|" in lines[i]
                and cls._is_markdown_table_separator(lines[i + 1])
            ):
                headers = cls._split_markdown_table_row(lines[i])
                j = i + 2
                rows: list[list[str]] = []
                while j < n and lines[j].strip().startswith("|") and "|" in lines[j].strip()[1:]:
                    rows.append(cls._split_markdown_table_row(lines[j]))
                    j += 1
                if rows:
                    output.extend(cls._format_markdown_table_for_mobile(headers, rows))
                    i = j
                    continue
            output.append(lines[i])
            i += 1
        return "\n".join(output)

    def _convert_to_telegram_markdown(self, text: str) -> str:
        """
        将标准 Markdown 转换为 Telegram 支持的格式

        Telegram Markdown 限制：
        - 不支持 # 标题
        - 不支持 Markdown 表格（转为手机易读的「栏位：数值」条列）
        - 使用 *bold* 而非 **bold**（先将行首 * 列表符转为 •，避免奇数个 * 导致解析退回纯文本）
        - 使用 _italic_
        """
        result = strip_hidden_markdown_metadata(text)

        # 移除 # 标题标记（Telegram 不支持）
        result = re.sub(r'^#{1,6}\s+', '', result, flags=re.MULTILINE)

        # 将 Markdown 表格转为手机端易读的「栏位：数值」条列
        result = self._convert_markdown_tables_to_mobile_lines(result)

        # 行首 `* ` 列表项先转为 `• `，避免与下方 **bold** -> *bold* 冲突导致 Telegram Markdown 解析失败
        result = re.sub(r'^[ \t]*\*\s+', '• ', result, flags=re.MULTILINE)

        # 转换 **bold** 为 *bold*
        result = re.sub(r'\*\*(.+?)\*\*', r'*\1*', result)

        return escape_telegram_non_link_markdown_chars(result)
