"""
Alert and notification system.

Supports Telegram and Email alerts for trading events.
"""

import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Optional

try:
    from telegram import Bot
    from telegram.error import TelegramError
except ImportError:
    # Fallback for older versions or if not installed
    Bot = None  # type: ignore
    TelegramError = Exception  # type: ignore

from src.utils.env import get_email_credentials, get_telegram_credentials
from src.utils.logger import get_logger
from src.utils.retry import retry_on_exception

logger = get_logger(__name__)


class TelegramNotifier:
    """Sends notifications via Telegram."""
    
    def __init__(self, bot_token: str, chat_id: str):
        """
        Initialize Telegram notifier.
        
        Args:
            bot_token: Telegram bot token
            chat_id: Chat ID to send messages to
        """
        if Bot is None:
            raise ImportError("python-telegram-bot is not installed. Install with: pip install python-telegram-bot")
        self.bot = Bot(token=bot_token)
        self.chat_id = chat_id
        logger.info(f"Telegram notifier initialized for chat {chat_id}")
    
    @retry_on_exception(max_attempts=3, exceptions=(TelegramError,))
    def send_message(self, message: str) -> bool:
        """
        Send a message via Telegram.
        
        Args:
            message: Message text
            
        Returns:
            True if sent successfully
        """
        try:
            self.bot.send_message(
                chat_id=self.chat_id,
                text=message,
                parse_mode="HTML",
            )
            logger.debug(f"Sent Telegram message: {message[:50]}...")
            return True
        except TelegramError as e:
            logger.error(f"Failed to send Telegram message: {e}")
            return False
    
    def send_trade_opened(self, trade_data: dict[str, Any]) -> bool:
        """Send alert for trade opened."""
        message = (
            f"🟢 <b>Trade Opened</b>\n\n"
            f"Symbol: <b>{trade_data.get('symbol')}</b>\n"
            f"Direction: <b>{trade_data.get('direction', '').upper()}</b>\n"
            f"Entry: {trade_data.get('entry_price')}\n"
            f"SL: {trade_data.get('sl')}\n"
            f"TP: {trade_data.get('tp')}\n"
            f"Volume: {trade_data.get('volume')}\n"
            f"Regime: {trade_data.get('regime', 'N/A')}\n"
            f"ML Prob: {trade_data.get('ml_prob', 'N/A')}"
        )
        return self.send_message(message)
    
    def send_trade_closed(self, trade_data: dict[str, Any]) -> bool:
        """Send alert for trade closed."""
        pnl = trade_data.get("pnl", 0)
        emoji = "🟢" if pnl > 0 else "🔴"
        
        message = (
            f"{emoji} <b>Trade Closed</b>\n\n"
            f"Symbol: <b>{trade_data.get('symbol')}</b>\n"
            f"Direction: <b>{trade_data.get('direction', '').upper()}</b>\n"
            f"Entry: {trade_data.get('entry_price')}\n"
            f"Exit: {trade_data.get('exit_price')}\n"
            f"P&L: <b>{pnl:.2f}</b>\n"
            f"Duration: {trade_data.get('duration_minutes', 0):.0f} min"
        )
        return self.send_message(message)
    
    def send_daily_loss_limit(self, daily_loss: float, limit: float) -> bool:
        """Send alert for daily loss limit hit."""
        message = (
            f"🛑 <b>Daily Loss Limit Reached</b>\n\n"
            f"Daily Loss: <b>{daily_loss:.2f}</b>\n"
            f"Limit: {limit:.2f}\n"
            f"Trading halted for today."
        )
        return self.send_message(message)
    
    def send_news_block(self, news_title: str, minutes: int) -> bool:
        """Send alert for news block activated."""
        message = (
            f"📰 <b>News Block Activated</b>\n\n"
            f"Event: {news_title}\n"
            f"Duration: {minutes} minutes"
        )
        return self.send_message(message)
    
    def send_error(self, error_message: str) -> bool:
        """Send alert for error."""
        message = f"⚠️ <b>Error</b>\n\n{error_message}"
        return self.send_message(message)


class EmailNotifier:
    """Sends notifications via email."""
    
    def __init__(
        self,
        smtp_server: str,
        smtp_port: int,
        from_email: str,
        password: str,
        to_email: str,
    ):
        """
        Initialize email notifier.
        
        Args:
            smtp_server: SMTP server address
            smtp_port: SMTP port
            from_email: Sender email address
            password: Email password
            to_email: Recipient email address
        """
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.from_email = from_email
        self.password = password
        self.to_email = to_email
        logger.info(f"Email notifier initialized: {from_email} -> {to_email}")
    
    @retry_on_exception(max_attempts=3, exceptions=(smtplib.SMTPException,))
    def send_email(self, subject: str, body: str, html: bool = False) -> bool:
        """
        Send an email.
        
        Args:
            subject: Email subject
            body: Email body
            html: Whether body is HTML
            
        Returns:
            True if sent successfully
        """
        try:
            msg = MIMEMultipart("alternative")
            msg["From"] = self.from_email
            msg["To"] = self.to_email
            msg["Subject"] = subject
            
            if html:
                msg.attach(MIMEText(body, "html"))
            else:
                msg.attach(MIMEText(body, "plain"))
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.from_email, self.password)
                server.send_message(msg)
            
            logger.debug(f"Sent email: {subject}")
            return True
        except Exception as e:
            logger.error(f"Failed to send email: {e}")
            return False
    
    def send_trade_opened(self, trade_data: dict[str, Any]) -> bool:
        """Send alert for trade opened."""
        subject = f"Trade Opened: {trade_data.get('symbol')} {trade_data.get('direction', '').upper()}"
        body = (
            f"Trade Opened\n\n"
            f"Symbol: {trade_data.get('symbol')}\n"
            f"Direction: {trade_data.get('direction', '').upper()}\n"
            f"Entry: {trade_data.get('entry_price')}\n"
            f"SL: {trade_data.get('sl')}\n"
            f"TP: {trade_data.get('tp')}\n"
            f"Volume: {trade_data.get('volume')}\n"
            f"Regime: {trade_data.get('regime', 'N/A')}\n"
            f"ML Prob: {trade_data.get('ml_prob', 'N/A')}"
        )
        return self.send_email(subject, body)
    
    def send_trade_closed(self, trade_data: dict[str, Any]) -> bool:
        """Send alert for trade closed."""
        pnl = trade_data.get("pnl", 0)
        result = "PROFIT" if pnl > 0 else "LOSS"
        
        subject = f"Trade Closed: {trade_data.get('symbol')} {result} {pnl:.2f}"
        body = (
            f"Trade Closed\n\n"
            f"Symbol: {trade_data.get('symbol')}\n"
            f"Direction: {trade_data.get('direction', '').upper()}\n"
            f"Entry: {trade_data.get('entry_price')}\n"
            f"Exit: {trade_data.get('exit_price')}\n"
            f"P&L: {pnl:.2f}\n"
            f"Duration: {trade_data.get('duration_minutes', 0):.0f} min"
        )
        return self.send_email(subject, body)
    
    def send_daily_loss_limit(self, daily_loss: float, limit: float) -> bool:
        """Send alert for daily loss limit hit."""
        subject = "Daily Loss Limit Reached"
        body = (
            f"Daily Loss Limit Reached\n\n"
            f"Daily Loss: {daily_loss:.2f}\n"
            f"Limit: {limit:.2f}\n"
            f"Trading halted for today."
        )
        return self.send_email(subject, body)
    
    def send_error(self, error_message: str) -> bool:
        """Send alert for error."""
        subject = "Malvorn Error"
        body = f"Error occurred:\n\n{error_message}"
        return self.send_email(subject, body)


class Notifier:
    """Unified notification interface."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize notifier with configuration.
        
        Args:
            config: Alerts configuration
        """
        self.enabled = config.get("enabled", False)
        self.telegram_config = config.get("telegram", {})
        self.email_config = config.get("email", {})
        
        self.telegram: Optional[TelegramNotifier] = None
        self.email: Optional[EmailNotifier] = None
        
        if not self.enabled:
            logger.info("Notifications disabled")
            return
        
        # Initialize Telegram
        if self.telegram_config.get("enabled", False):
            creds = get_telegram_credentials()
            if creds:
                self.telegram = TelegramNotifier(
                    bot_token=creds["bot_token"],
                    chat_id=creds["chat_id"],
                )
            else:
                logger.warning("Telegram enabled but credentials not found")
        
        # Initialize Email
        if self.email_config.get("enabled", False):
            creds = get_email_credentials()
            if creds:
                self.email = EmailNotifier(
                    smtp_server=creds["smtp_server"],
                    smtp_port=creds["smtp_port"],
                    from_email=creds["from_email"],
                    password=creds["password"],
                    to_email=creds["to_email"],
                )
            else:
                logger.warning("Email enabled but credentials not found")
    
    def send_trade_opened(self, trade_data: dict[str, Any]) -> None:
        """Send trade opened alert."""
        if not self.enabled:
            return
        
        if self.telegram and self.telegram_config.get("on_trade_open", True):
            self.telegram.send_trade_opened(trade_data)
        
        if self.email and self.email_config.get("on_trade_open", True):
            self.email.send_trade_opened(trade_data)
    
    def send_trade_closed(self, trade_data: dict[str, Any]) -> None:
        """Send trade closed alert."""
        if not self.enabled:
            return
        
        if self.telegram and self.telegram_config.get("on_trade_close", True):
            self.telegram.send_trade_closed(trade_data)
        
        if self.email and self.email_config.get("on_trade_close", True):
            self.email.send_trade_closed(trade_data)
    
    def send_daily_loss_limit(self, daily_loss: float, limit: float) -> None:
        """Send daily loss limit alert."""
        if not self.enabled:
            return
        
        if self.telegram and self.telegram_config.get("on_daily_loss_limit", True):
            self.telegram.send_daily_loss_limit(daily_loss, limit)
        
        if self.email and self.email_config.get("on_daily_loss_limit", True):
            self.email.send_daily_loss_limit(daily_loss, limit)
    
    def send_news_block(self, news_title: str, minutes: int) -> None:
        """Send news block alert."""
        if not self.enabled:
            return
        
        if self.telegram and self.telegram_config.get("on_news_block", False):
            self.telegram.send_news_block(news_title, minutes)
    
    def send_error(self, error_message: str) -> None:
        """Send error alert."""
        if not self.enabled:
            return
        
        if self.telegram and self.telegram_config.get("on_error", True):
            self.telegram.send_error(error_message)
        
        if self.email and self.email_config.get("on_error", True):
            self.email.send_error(error_message)

