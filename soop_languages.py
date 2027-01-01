"""Offline language selection for the pinned FireRedTTS3-Base tokenizer."""
from argparse import ArgumentTypeError

# Keep the upstream order. No token IDs, model downloads, language guessing or translation.
LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese",
    "ja": "Japanese", "ko": "Korean", "es": "Spanish",
    "fr": "French", "ru": "Russian", "ar": "Arabic",
    "tr": "Turkish", "id": "Indonesian", "pt": "Portuguese",
    "it": "Italian", "nl": "Dutch", "vi": "Vietnamese",
    "de": "German", "uk": "Ukrainian", "th": "Thai",
    "pl": "Polish", "ro": "Romanian", "el": "Greek",
    "cs": "Czech", "fi": "Finnish", "hi": "Hindi",
}
DIALECTS = (
    "ZH_Anhui", "ZH_Fujian", "ZH_Gansu", "ZH_Guizhou", "ZH_Hebei", "ZH_Henan",
    "ZH_Hubei", "ZH_Hunan", "ZH_Jiangxi", "ZH_Liaoning", "ZH_Minnan", "ZH_Ningxia",
    "ZH_Shaanxi", "ZH_Shandong", "ZH_Shanghai", "ZH_Shanxi", "ZH_Sichuan",
    "ZH_Tianjin", "ZH_Wenzhou", "ZH_Wu", "ZH_Yunnan",
)
DEFAULT_LANGUAGE = LANGUAGES["uk"]
SUPPORTED_LANGUAGES = (*LANGUAGES.values(), *DIALECTS)
_NAMES = {**LANGUAGES, **{value.lower(): value for value in SUPPORTED_LANGUAGES}}


def resolve_language(language):
    if isinstance(language, str) and language.isascii():
        key = language.strip().lower().replace("-", "_")
        if key in _NAMES:
            return _NAMES[key]
    raise ValueError(f"Unsupported language {language!r}. Use --list-languages.")


def speech_input(language, prompt, text):
    """Keep the exact Base delimiters and the profile's original transcript."""
    if "<|" in text or "<|" in prompt:
        raise ValueError("Plain text only. Pass the target language separately.")
    return f"<|{resolve_language(language)}|><|sot|>{prompt.rstrip()} {text}<|eot|>"


def _parse(value):
    try:
        return resolve_language(value)
    except ValueError as error:
        raise ArgumentTypeError(str(error)) from error


def add_arguments(parser):
    names = ", ".join(f"{name} ({code})" for code, name in LANGUAGES.items())
    parser.add_argument("--language", "--lang", type=_parse, default=DEFAULT_LANGUAGE,
                        help="Target language code or name, e.g. en or English (default uk).")
    parser.add_argument("--list-languages", action="version",
                        version=f"Languages: {names}. Chinese dialects: {', '.join(DIALECTS)}.")
