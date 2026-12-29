"""Validate the prepared local voice profiles and time table."""
from common import *

def metadata(path):
    try:
        data=read(path.with_suffix('.json'))
        if data['signature']==SIGNATURE and data['size']==path.stat().st_size and data['sha256']==sha(path):
            return data
    except (FileNotFoundError,KeyError,json.JSONDecodeError):
        pass
    return {}

def ensure(voices=(), steps=None, **kwargs):
    """Require local assets produced by setup. Never fetch or enroll a voice at inference."""
    if isinstance(voices, str):
        voices = (voices,)
    for who in voices:
        if metadata(profile_path(who)).get("voice") != who:
            raise ValueError(f"Missing or incompatible profile for {who}. Run setup first.")
    if steps is not None and metadata(table_path(steps)).get("steps") != steps:
        raise ValueError("Missing or incompatible timestep table. Run setup first.")
