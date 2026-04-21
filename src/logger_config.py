import logging
import sys
from typing import Optional, Dict, Any
from datetime import datetime


class LogLevel:
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL


class Logger:
    _instance: Optional['Logger'] = None
    _initialized: bool = False
    
    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        name: str = "ChurnPrediction",
        level: int = LogLevel.INFO,
        enable_console: bool = True,
        log_file: Optional[str] = None,
        enable_sensitive_info: bool = False,
        enable_detailed_logs: bool = False
    ):
        if self._initialized:
            return
        
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.handlers.clear()
        
        self._enable_sensitive_info = enable_sensitive_info
        self._enable_detailed_logs = enable_detailed_logs
        self._level = level
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        if enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(level)
            console_handler.setFormatter(formatter)
            self._logger.addHandler(console_handler)
        
        if log_file:
            file_handler = logging.FileHandler(log_file, encoding='utf-8')
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)
        
        self._initialized = True
    
    @classmethod
    def configure(
        cls,
        name: str = "ChurnPrediction",
        level: int = LogLevel.INFO,
        enable_console: bool = True,
        log_file: Optional[str] = None,
        enable_sensitive_info: bool = False,
        enable_detailed_logs: bool = False
    ) -> 'Logger':
        cls._instance = None
        cls._initialized = False
        return cls(
            name=name,
            level=level,
            enable_console=enable_console,
            log_file=log_file,
            enable_sensitive_info=enable_sensitive_info,
            enable_detailed_logs=enable_detailed_logs
        )
    
    @classmethod
    def get_instance(cls) -> 'Logger':
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def _mask_sensitive_data(self, msg: Any) -> str:
        if self._enable_sensitive_info:
            return str(msg)
        
        msg_str = str(msg)
        
        sensitive_column_patterns = [
            'CustomerId', 'customer_id', 'customerid',
            'RowNumber', 'row_number', 'rownumber',
            'Surname', 'surname',
            'CreditCard', 'credit_card', 'creditcard',
            'AccountId', 'account_id', 'accountid',
            'AccountNumber', 'account_number', 'accountnumber',
            'UserId', 'user_id', 'userid',
            'PhoneNumber', 'phone_number', 'phonenumber',
            'Email', 'email',
            'Address', 'address',
            'Name', 'name',
            '身份证', '手机号', '电话', '邮箱', '地址', '姓名'
        ]
        
        for pattern in sensitive_column_patterns:
            if pattern in msg_str:
                return "[敏感信息已过滤]"
        
        if '分布' in msg_str and ':' in msg_str:
            import re
            dict_pattern = r'\{[^{}]*\d+\s*:\s*\d+[^{}]*\}'
            if re.search(dict_pattern, msg_str):
                parts = msg_str.split(':')
                if len(parts) > 1:
                    try:
                        dict_part = parts[-1].strip()
                        if dict_part.startswith('{') and dict_part.endswith('}'):
                            eval(dict_part)
                            return parts[0] + ": [详细分布已过滤]"
                    except:
                        pass
        
        if '边界' in msg_str:
            import re
            list_pattern = r'\[[^\]]*\d+\.?\d*\s*,\s*\d+\.?\d*[^\]]*\]'
            if re.search(list_pattern, msg_str):
                return msg_str.split('[')[0] + "[详细边界已过滤]"
        
        if '{' in msg_str and '}' in msg_str:
            import re
            dict_pattern = r'\{[^{}]*\d+\s*:\s*\d+[^{}]*\}'
            if re.search(dict_pattern, msg_str):
                try:
                    eval(re.search(dict_pattern, msg_str).group())
                    return "[数据分布已过滤]"
                except:
                    pass
        
        if '[' in msg_str and ']' in msg_str:
            import re
            number_list_pattern = r'\[[^\]]*(-?\d+\.?\d*\s*,\s*)+-?\d+\.?\d*[^\]]*\]'
            if re.search(number_list_pattern, msg_str):
                match = re.search(number_list_pattern, msg_str)
                list_str = match.group()
                if '列' in msg_str or '边界' in msg_str or '分箱' in msg_str:
                    return msg_str.replace(list_str, '[...已过滤...]')
        
        return msg_str
    
    def debug(self, msg: Any, *args, **kwargs):
        if self._level <= LogLevel.DEBUG:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.debug(masked_msg, *args, **kwargs)
    
    def info(self, msg: Any, *args, **kwargs):
        if self._level <= LogLevel.INFO:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.info(masked_msg, *args, **kwargs)
    
    def warning(self, msg: Any, *args, **kwargs):
        if self._level <= LogLevel.WARNING:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.warning(masked_msg, *args, **kwargs)
    
    def error(self, msg: Any, *args, **kwargs):
        if self._level <= LogLevel.ERROR:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.error(masked_msg, *args, **kwargs)
    
    def critical(self, msg: Any, *args, **kwargs):
        if self._level <= LogLevel.CRITICAL:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.critical(masked_msg, *args, **kwargs)
    
    def detail(self, msg: Any, *args, **kwargs):
        if self._enable_detailed_logs:
            masked_msg = self._mask_sensitive_data(msg)
            self._logger.debug(f"[详细] {masked_msg}", *args, **kwargs)
    
    def sensitive(self, msg: Any, *args, **kwargs):
        if self._enable_sensitive_info:
            self._logger.info(f"[敏感] {msg}", *args, **kwargs)
        else:
            self._logger.debug("[敏感信息已过滤，可通过 enable_sensitive_info=True 启用]")
    
    def section(self, title: str, level: int = LogLevel.INFO):
        line = "=" * 60
        if level <= self._level:
            print(f"\n{line}")
            print(title)
            print(line)
    
    def subsection(self, title: str, level: int = LogLevel.DEBUG):
        line = "-" * 50
        if level <= self._level:
            print(f"\n{line}")
            print(title)
            print(line)
    
    def step(self, step_num: int, total_steps: int, description: str):
        if self._level <= LogLevel.INFO:
            print(f"\n[{step_num}/{total_steps}] {description}")
    
    def success(self, msg: str):
        if self._level <= LogLevel.INFO:
            print(f"    ✓ {msg}")
    
    def warning_msg(self, msg: str):
        if self._level <= LogLevel.WARNING:
            print(f"    ⚠️  {msg}")
    
    def error_msg(self, msg: str):
        if self._level <= LogLevel.ERROR:
            print(f"    ✗ {msg}")
    
    def info_msg(self, msg: str, indent: int = 4):
        if self._level <= LogLevel.INFO:
            indent_str = " " * indent
            print(f"{indent_str}{msg}")
    
    @property
    def enable_sensitive_info(self) -> bool:
        return self._enable_sensitive_info
    
    @property
    def enable_detailed_logs(self) -> bool:
        return self._enable_detailed_logs
    
    @property
    def logger(self) -> logging.Logger:
        return self._logger


def get_logger() -> Logger:
    return Logger.get_instance()


def configure_logger(
    level: str = "INFO",
    enable_console: bool = True,
    log_file: Optional[str] = None,
    enable_sensitive_info: bool = False,
    enable_detailed_logs: bool = False
) -> Logger:
    level_map = {
        'DEBUG': LogLevel.DEBUG,
        'INFO': LogLevel.INFO,
        'WARNING': LogLevel.WARNING,
        'ERROR': LogLevel.ERROR,
        'CRITICAL': LogLevel.CRITICAL
    }
    
    log_level = level_map.get(level.upper(), LogLevel.INFO)
    
    return Logger.configure(
        level=log_level,
        enable_console=enable_console,
        log_file=log_file,
        enable_sensitive_info=enable_sensitive_info,
        enable_detailed_logs=enable_detailed_logs
    )


LOG_LEVELS = {
    'DEBUG': LogLevel.DEBUG,
    'INFO': LogLevel.INFO,
    'WARNING': LogLevel.WARNING,
    'ERROR': LogLevel.ERROR,
    'CRITICAL': LogLevel.CRITICAL
}
