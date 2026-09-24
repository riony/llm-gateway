"""v0.3.39: the standard-library multipart field scanner behind /v1/audio/transcriptions."""
from llm_gateway.main import _multipart_fields

B = "----WebKitFormBoundary7MA4YWxk"
CT = f"multipart/form-data; boundary={B}"


def _part(name, value, filename=None, ctype=None):
    disp = f'Content-Disposition: form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
    head = disp + (f"\r\nContent-Type: {ctype}" if ctype else "")
    return f"--{B}\r\n{head}\r\n\r\n".encode() + (value if isinstance(value, bytes) else value.encode()) + b"\r\n"


def _body(*parts):
    return b"".join(parts) + f"--{B}--\r\n".encode()


WAV = b"RIFF" + bytes(range(256)) * 40 + b"--" + B.encode()[:5]   # binary with a boundary-like prefix inside


def test_model_after_file_and_response_format():
    body = _body(_part("file", WAV, "a.wav", "audio/wav"), _part("model", "meralion-3-3b-asr"), _part("response_format", "text"))
    assert _multipart_fields(body, CT, ("model", "response_format")) == {"model": "meralion-3-3b-asr", "response_format": "text"}


def test_model_before_file():
    body = _body(_part("model", "gateway-asr"), _part("file", WAV, "a.wav"))
    assert _multipart_fields(body, CT, ("model",)) == {"model": "gateway-asr"}


def test_missing_model_and_file_only():
    assert _multipart_fields(_body(_part("file", WAV, "a.wav")), CT, ("model",)) == {}


def test_file_part_named_model_is_not_a_model_field():
    body = _body(_part("model", WAV, "model.bin"))
    assert _multipart_fields(body, CT, ("model",)) == {}


def test_quoted_boundary_and_unicode_value():
    body = _body(_part("model", "asr"), _part("prompt", "こんにちは"))
    assert _multipart_fields(body, f'multipart/form-data; boundary="{B}"', ("model", "prompt")) == {"model": "asr", "prompt": "こんにちは"}


def test_no_boundary_or_garbage():
    assert _multipart_fields(b"whatever", "application/json", ("model",)) == {}
    assert _multipart_fields(b"", CT, ("model",)) == {}
    assert _multipart_fields(f"--{B}\r\nbroken".encode(), CT, ("model",)) == {}
