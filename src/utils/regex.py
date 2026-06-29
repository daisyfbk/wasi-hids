import re


WASI_P2_LOG_PATTERN = r'^(?P<timestamp>\d{4}-\d{2}-\d{2}T[\d:.]+Z).*?import\{module="(?P<module>[^"]+)"\s+function="(?P<function>[^"]+)"\}.*:\s+(?:call(?:\s+(?P<call_args>.+))?|return\s+(?P<call_result>.+))$'
