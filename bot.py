#!/usr/bin/env python3
"""
Telegram bot (stdlib-only) that accepts audio files, runs:
  STT -> summarization -> TTS
via OpenAI-compatible endpoints, and replies with an MP3 summary.

This file is intended to be used with the provided Dockerfile in this folder.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def log(msg: str) -> None:
    print(msg, flush=True)


def load_dotenv(dotenv_path: Path) -> None:
    """Minimal .env loader (does not override already-set env vars)."""
    if not dotenv_path.exists():
        return
    try:
        for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip("'").strip('"')
            if k:
                os.environ.setdefault(k, v)
    except Exception:
        return


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def now_id() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def http_json(
    *,
    method: str,
    url: str,
    headers: Dict[str, str],
    body_obj: Optional[Dict[str, Any]] = None,
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    data = None
    if body_obj is not None:
        data = json.dumps(body_obj, ensure_ascii=False).encode("utf-8")
    req = Request(url=url, data=data, method=method.upper())
    for k, v in headers.items():
        req.add_header(k, v)
    if body_obj is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urlopen(req, timeout=int(timeout_sec)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw or "{}")
    except HTTPError as e:
        safe_url = re.sub(
            r"(https?://api\.telegram\.org/bot)([^/]+)(/)",
            r"\1<REDACTED>\3",
            url,
        )
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        raise RuntimeError(
            f"HTTP {method} {safe_url} failed: {e.code}\n{raw[:4000]}"
        ) from e
    except URLError as e:
        safe_url = re.sub(
            r"(https?://api\.telegram\.org/bot)([^/]+)(/)",
            r"\1<REDACTED>\3",
            url,
        )
        raise RuntimeError(f"HTTP {method} {safe_url} failed (network): {e}") from e


def download_bytes(url: str, *, timeout_sec: int = 300) -> bytes:
    req = Request(url=url, method="GET")
    try:
        with urlopen(req, timeout=int(timeout_sec)) as resp:
            return resp.read()
    except HTTPError as e:
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            raw = ""
        raise RuntimeError(f"Download failed: HTTP {e.code} {url}\n{raw[:2000]}") from e
    except URLError as e:
        raise RuntimeError(f"Download failed (network): {e}") from e


def _find_first_str(d: Any, keys: Iterable[str]) -> str:
    if isinstance(d, dict):
        for k in keys:
            v = d.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        for v in d.values():
            s = _find_first_str(v, keys)
            if s:
                return s
    if isinstance(d, list):
        for it in d:
            s = _find_first_str(it, keys)
            if s:
                return s
    return ""


def extract_openai_text(resp: Dict[str, Any]) -> str:
    ch = resp.get("choices")
    if isinstance(ch, list) and ch:
        c0 = ch[0] or {}
        msg = c0.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), str):
            return str(msg["content"]).strip()
        if isinstance(c0.get("text"), str):
            return str(c0["text"]).strip()
    return _find_first_str(resp, ["content", "text", "result"])


def is_transient_backend_error(err: Exception) -> bool:
    msg = str(err).lower()
    needles = [
        "timed out fetching a new connection from the connection pool",
        "connection pool timeout",
        "prisma.",
        "internal server error",
        'statuscode":500',
        " 503",
        " 502",
        " 429",
        "eof occurred in violation of protocol",
        "connection reset",
        "remote end closed connection",
        "broken pipe",
    ]
    return any(n in msg for n in needles)


def retry_call(fn, *, retries: int, base_sleep_sec: float, what: str) -> Any:  # noqa: ANN001
    last_err: Optional[Exception] = None
    attempts = max(1, int(retries) + 1)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as e:
            last_err = e
            if attempt >= attempts or not is_transient_backend_error(e):
                break
            wait = max(0.0, float(base_sleep_sec)) * attempt
            log(
                f"==> {what} failed (attempt {attempt}/{attempts}). Retrying in {wait:.1f}s ..."
            )
            if wait > 0:
                time.sleep(wait)
    raise RuntimeError(
        f"{what} failed after {attempts} attempts: {last_err}"
    ) from last_err


def ensure_ffmpeg() -> None:
    for bin_name in ("ffmpeg", "ffprobe"):
        if shutil.which(bin_name) is None:
            raise SystemExit(f"ERROR: {bin_name} not found on PATH.")


def ffprobe_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=nw=1:nk=1",
        str(path),
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {p.stdout[:2000]}")
    s = (p.stdout or "").strip().splitlines()[-1].strip()
    return float(s)


def extract_wav_bytes_segment(
    *, audio_path: Path, start_sec: float, end_sec: float, sr: int = 16000
) -> bytes:
    start_sec = max(0.0, float(start_sec))
    end_sec = max(start_sec, float(end_sec))
    dur = end_sec - start_sec
    if dur <= 0:
        return b""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-nostats",
        "-ss",
        f"{start_sec:.6f}",
        "-t",
        f"{dur:.6f}",
        "-i",
        str(audio_path),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sr)),
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        "pipe:1",
    ]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0:
        err = (p.stderr or b"")[:2000].decode("utf-8", errors="replace")
        raise RuntimeError(f"ffmpeg extract failed: {err}")
    return p.stdout or b""


@dataclass(frozen=True)
class Chunk:
    i: int
    start_sec: float
    end_sec: float


def make_chunks(
    *, duration_sec: float, chunk_sec: float, overlap_sec: float
) -> List[Chunk]:
    d = float(duration_sec)
    cs = max(1.0, float(chunk_sec))
    ov = max(0.0, float(overlap_sec))
    if ov >= cs:
        raise ValueError("overlap_sec must be < chunk_sec")
    step = cs - ov
    chunks: List[Chunk] = []
    t = 0.0
    i = 0
    while t < d - 1e-6:
        start = t
        end = min(d, start + cs)
        if end - start < 0.5:
            break
        chunks.append(Chunk(i=i, start_sec=start, end_sec=end))
        i += 1
        t += step
        if i > 100000:
            raise RuntimeError("Too many chunks (check parameters).")
    return chunks


def concat_with_simple_dedupe(prev: str, nxt: str) -> str:
    a = (prev or "").rstrip()
    b = (nxt or "").lstrip()
    if not a:
        return b
    if not b:
        return a
    a_tail = a[-800:]
    b_head = b[:800]
    max_l = min(len(a_tail), len(b_head))
    for overlap_len in range(max_l, 40, -1):
        if a_tail[-overlap_len:] == b_head[:overlap_len]:
            return a + b[overlap_len:]
    return a + "\n" + b


def stt_transcribe_wav_bytes(
    wav_bytes: bytes,
    *,
    base_url: str,
    api_key: str,
    model: str,
    language: Optional[str],
    temperature: float,
    timeout_sec: int,
) -> Dict[str, Any]:
    url = f"{base_url}/audio/transcriptions"
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    payload: Dict[str, Any] = {
        "model": model,
        "file": f"data:audio/wav;base64,{b64}",
        "temperature": float(temperature),
    }
    if language:
        payload["language"] = language
    return http_json(
        method="POST",
        url=url,
        headers={"Authorization": f"Bearer {api_key}"},
        body_obj=payload,
        timeout_sec=int(timeout_sec),
    )


def chat_summarize(
    *,
    base_url: str,
    api_key: str,
    model: str,
    transcript_text: str,
    timeout_sec: int,
) -> Tuple[str, Dict[str, Any]]:
    url = f"{base_url}/chat/completions"
    system = (
        "Ты — помощник, который делает краткий пересказ аудиокниги на русском языке. "
        "Твоя суммаризация произведения будет озвучена через TTS, поэтому напиши краткий пересказ так, "
        "чтобы он звучал естественно при чтении вслух. "
        "Найди самые яркие цитаты и моменты произведения и укажи их в суммаризации. "
        "Если автор проводит сравнение, проводит параллели, аналогии, то обязательно добавь их в суммаризацию. "
        "Все даты пиши словами, а не цифрами."
    )
    user = (
        "Сделай связную суммаризацию текста ниже: примерно на 1 минуту речи, "
        "но строго не больше 2 минут. Без списков и без маркдауна, просто обычный текст. "
        "Сохрани ключевые события/мысли и имена собственные, если они есть.\n\n"
        "ТЕКСТ ДЛЯ СУММАРИЗАЦИИ:\n"
        f"{transcript_text.strip()}\n"
    )
    payload: Dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    resp = http_json(
        method="POST",
        url=url,
        headers={"Authorization": f"Bearer {api_key}"},
        body_obj=payload,
        timeout_sec=int(timeout_sec),
    )
    return extract_openai_text(resp), resp


def tts_speak(
    *,
    base_url: str,
    api_key: str,
    model: str,
    voice: str,
    text: str,
    similarity_boost: float,
    stability: float,
    style: float,
    speed: float,
    timeout_sec: int,
) -> Dict[str, Any]:
    url = f"{base_url}/audio/speech"
    payload: Dict[str, Any] = {
        "model": model,
        "input": text,
        "voice": voice,
        "similarity_boost": float(similarity_boost),
        "stability": float(stability),
        "style": float(style),
        "speed": float(speed),
        "timestamps": False,
    }
    return http_json(
        method="POST",
        url=url,
        headers={"Authorization": f"Bearer {api_key}"},
        body_obj=payload,
        timeout_sec=int(timeout_sec),
    )


def run_pipeline(
    *,
    audio_path: Path,
    out_dir: Path,
    api_key: str,
    base_url: str,
    on_stage: Optional[Callable[[str], None]] = None,
) -> Tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    stt_model = os.getenv("STT_MODEL", "whisper-1").strip()
    stt_lang = os.getenv("STT_LANGUAGE", "ru").strip() or None
    sum_model = os.getenv("SUM_MODEL", "gpt-4o-mini").strip()

    tts_model = os.getenv(
        "TTS_MODEL", "elevenlabs/text-to-speech-multilingual-v2"
    ).strip()
    tts_voice = os.getenv("TTS_VOICE", "Rachel").strip()
    tts_similarity = float(os.getenv("TTS_SIMILARITY_BOOST", "0.75"))
    tts_stability = float(os.getenv("TTS_STABILITY", "0.6"))
    tts_style = float(os.getenv("TTS_STYLE", "0.2"))
    tts_speed = clamp(float(os.getenv("TTS_SPEED", "1.0")), 0.5, 1.0)

    chunk_sec = float(os.getenv("CHUNK_SEC", "120"))
    overlap_sec = float(os.getenv("OVERLAP_SEC", "5"))

    stt_timeout = int(os.getenv("STT_TIMEOUT_SEC", "300"))
    sum_timeout = int(os.getenv("SUM_TIMEOUT_SEC", "300"))
    tts_timeout = int(os.getenv("TTS_TIMEOUT_SEC", "300"))
    stt_retries = int(os.getenv("STT_RETRIES", "6"))
    tts_retries = int(os.getenv("TTS_RETRIES", "6"))
    retry_sleep = float(os.getenv("RETRY_SLEEP_SEC", "2.0"))

    if on_stage:
        on_stage("расшифровываю аудио")

    dur = ffprobe_duration(audio_path)
    chunks = make_chunks(duration_sec=dur, chunk_sec=chunk_sec, overlap_sec=overlap_sec)

    transcript = ""
    chunk_meta: List[Dict[str, Any]] = []

    for idx, ch in enumerate(chunks, start=1):
        log(f"==> STT chunk {idx}/{len(chunks)}: {ch.start_sec:.2f}-{ch.end_sec:.2f}s")
        wav_bytes = extract_wav_bytes_segment(
            audio_path=audio_path, start_sec=ch.start_sec, end_sec=ch.end_sec
        )
        if not wav_bytes or len(wav_bytes) < 1024:
            raise RuntimeError("Failed to extract WAV chunk (too small).")

        def _do_stt() -> Dict[str, Any]:
            return stt_transcribe_wav_bytes(
                wav_bytes,
                base_url=base_url,
                api_key=api_key,
                model=stt_model,
                language=stt_lang,
                temperature=0.0,
                timeout_sec=stt_timeout,
            )

        stt_resp = retry_call(
            _do_stt, retries=stt_retries, base_sleep_sec=retry_sleep, what="STT"
        )
        text = _find_first_str(stt_resp, ["text", "result", "content"]).strip()
        transcript = concat_with_simple_dedupe(transcript, text)

        chunk_meta.append(
            {
                "i": ch.i,
                "start_sec": ch.start_sec,
                "end_sec": ch.end_sec,
                "text": text,
                "stt_response": stt_resp,
                "wav_bytes_len": len(wav_bytes),
            }
        )

        (out_dir / "transcript.txt").write_text(
            transcript.strip() + "\n", encoding="utf-8"
        )
        (out_dir / "transcript_chunks.json").write_text(
            json.dumps(chunk_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if on_stage:
        on_stage("выполняю суммаризацию")
    log("==> Summarizing transcript...")

    def _do_sum() -> Tuple[str, Dict[str, Any]]:
        return chat_summarize(
            base_url=base_url,
            api_key=api_key,
            model=sum_model,
            transcript_text=transcript,
            timeout_sec=sum_timeout,
        )

    summary_text, sum_resp = retry_call(
        _do_sum, retries=4, base_sleep_sec=retry_sleep, what="Summarization"
    )
    summary_text = (summary_text or "").strip()
    if not summary_text:
        raise RuntimeError("Summarization returned empty text.")

    (out_dir / "summary.txt").write_text(summary_text + "\n", encoding="utf-8")
    (out_dir / "summary_response.json").write_text(
        json.dumps(sum_resp, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if on_stage:
        on_stage("синтезирую речь")
    log("==> TTS summary...")

    def _do_tts() -> Dict[str, Any]:
        return tts_speak(
            base_url=base_url,
            api_key=api_key,
            model=tts_model,
            voice=tts_voice,
            text=summary_text,
            similarity_boost=tts_similarity,
            stability=tts_stability,
            style=tts_style,
            speed=tts_speed,
            timeout_sec=tts_timeout,
        )

    tts_resp = retry_call(
        _do_tts, retries=tts_retries, base_sleep_sec=retry_sleep, what="TTS"
    )
    (out_dir / "tts_response.json").write_text(
        json.dumps(tts_resp, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audio_url = _find_first_str(
        tts_resp, ["audio", "audioUrl", "url", "outputUrl"]
    ).strip()
    if not audio_url:
        raise RuntimeError("TTS response missing audio url.")

    mp3_bytes = download_bytes(audio_url, timeout_sec=300)
    out_mp3 = out_dir / "summary.mp3"
    out_mp3.write_bytes(mp3_bytes)
    return out_mp3, summary_text


def tg_api_url(token: str, method: str) -> str:
    return f"https://api.telegram.org/bot{token}/{method}"


def tg_call_json(
    token: str, method: str, payload: Dict[str, Any], *, timeout_sec: int = 60
) -> Dict[str, Any]:
    url = tg_api_url(token, method)
    return http_json(
        method="POST", url=url, headers={}, body_obj=payload, timeout_sec=timeout_sec
    )


def tg_send_message(token: str, chat_id: int, text: str) -> None:
    tg_call_json(token, "sendMessage", {"chat_id": chat_id, "text": text})


def _multipart_encode(
    fields: Dict[str, str], files: Dict[str, Tuple[str, bytes, str]]
) -> Tuple[bytes, str]:
    boundary = "----tgform" + now_id() + str(os.getpid())
    out = bytearray()

    def _w(s: str) -> None:
        out.extend(s.encode("utf-8"))

    for k, v in fields.items():
        _w(f"--{boundary}\r\n")
        _w(f'Content-Disposition: form-data; name="{k}"\r\n\r\n')
        _w(v)
        _w("\r\n")

    for field, (filename, content, ctype) in files.items():
        _w(f"--{boundary}\r\n")
        _w(f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n')
        _w(f"Content-Type: {ctype}\r\n\r\n")
        out.extend(content)
        _w("\r\n")

    _w(f"--{boundary}--\r\n")
    content_type = f"multipart/form-data; boundary={boundary}"
    return bytes(out), content_type


def tg_send_audio(
    token: str, chat_id: int, audio_path: Path, caption: str = ""
) -> None:
    url = tg_api_url(token, "sendAudio")
    audio_bytes = audio_path.read_bytes()
    fields = {"chat_id": str(chat_id)}
    if caption:
        fields["caption"] = caption
    ctype = mimetypes.guess_type(str(audio_path.name))[0] or "audio/mpeg"
    body, content_type = _multipart_encode(
        fields=fields, files={"audio": (audio_path.name, audio_bytes, ctype)}
    )
    req = Request(url=url, data=body, method="POST")
    req.add_header("Content-Type", content_type)
    req.add_header("Content-Length", str(len(body)))
    with urlopen(req, timeout=180) as resp:
        _ = resp.read()


def tg_get_file_path(token: str, file_id: str) -> str:
    resp = tg_call_json(token, "getFile", {"file_id": file_id})
    if not resp.get("ok"):
        raise RuntimeError(f"getFile failed: {resp}")
    fp = (
        (resp.get("result") or {}) if isinstance(resp.get("result"), dict) else {}
    ).get("file_path")
    if not isinstance(fp, str) or not fp.strip():
        raise RuntimeError(f"getFile missing file_path: {resp}")
    return fp.strip()


def tg_download_file(token: str, file_path: str, *, timeout_sec: int = 600) -> bytes:
    url = f"https://api.telegram.org/file/bot{token}/{file_path.lstrip('/')}"
    return download_bytes(url, timeout_sec=timeout_sec)


def _extract_audio_file_id(msg: Dict[str, Any]) -> Tuple[str, str]:
    if isinstance(msg.get("audio"), dict) and isinstance(
        msg["audio"].get("file_id"), str
    ):
        a = msg["audio"]
        fn = str(a.get("file_name") or "audio.mp3")
        return str(a["file_id"]), fn
    if isinstance(msg.get("voice"), dict) and isinstance(
        msg["voice"].get("file_id"), str
    ):
        return str(msg["voice"]["file_id"]), "voice.ogg"
    if isinstance(msg.get("document"), dict) and isinstance(
        msg["document"].get("file_id"), str
    ):
        d = msg["document"]
        fn = str(d.get("file_name") or "document.bin")
        mime = str(d.get("mime_type") or "")
        if mime.startswith("audio/") or fn.lower().endswith(
            (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".mp4")
        ):
            return str(d["file_id"]), fn
    raise ValueError("No supported audio attachment found.")


def _file_size_mb(msg: Dict[str, Any]) -> float:
    for k in ("audio", "voice", "document"):
        if isinstance(msg.get(k), dict) and isinstance(msg[k].get("file_size"), int):
            return float(msg[k]["file_size"]) / (1024.0 * 1024.0)
    return 0.0


class Bot:
    def __init__(self, *, token: str, api_key: str, base_url: str, data_dir: Path):
        self.token = token
        self.api_key = api_key
        self.base_url = base_url
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._offset = 0

    def poll_forever(self) -> None:
        log("==> Telegram bot started (long polling).")
        while True:
            try:
                updates = self._get_updates(timeout_sec=30)
                for upd in updates:
                    self._handle_update(upd)
            except KeyboardInterrupt:
                log("==> Stopping (KeyboardInterrupt)")
                return
            except Exception as e:
                log(f"ERROR in poll loop: {e}")
                time.sleep(2.0)

    def _get_updates(self, *, timeout_sec: int) -> List[Dict[str, Any]]:
        url = tg_api_url(self.token, "getUpdates")
        params = {"timeout": str(int(timeout_sec)), "offset": str(int(self._offset))}
        full_url = url + "?" + urlencode(params)
        req = Request(url=full_url, method="GET")
        with urlopen(req, timeout=int(timeout_sec) + 10) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw or "{}")
        if not data.get("ok"):
            raise RuntimeError(f"getUpdates returned not ok: {data}")
        result = data.get("result")
        if not isinstance(result, list):
            return []
        for u in result:
            if isinstance(u, dict) and isinstance(u.get("update_id"), int):
                self._offset = max(self._offset, int(u["update_id"]) + 1)
        return [u for u in result if isinstance(u, dict)]

    def _handle_update(self, upd: Dict[str, Any]) -> None:
        msg = upd.get("message") or upd.get("edited_message")
        if not isinstance(msg, dict):
            return
        chat = msg.get("chat") or {}
        if not isinstance(chat, dict) or "id" not in chat:
            return
        chat_id = int(chat["id"])

        text = msg.get("text")
        if isinstance(text, str) and text.strip().startswith("/"):
            cmd = text.strip().split()[0]
            if cmd in ("/start", "/help"):
                tg_send_message(
                    self.token,
                    chat_id,
                    "Пришлите аудиофайл (audio/voice/document). Я сделаю краткую суммаризацию и пришлю её голосом.",
                )
                return

        try:
            file_id, filename = _extract_audio_file_id(msg)
        except Exception:
            return

        max_mb = float(os.getenv("MAX_AUDIO_MB", "50"))
        sz = _file_size_mb(msg)
        if sz and sz > max_mb:
            tg_send_message(
                self.token,
                chat_id,
                f"Файл слишком большой ({sz:.1f} MB). Лимит: {max_mb:.0f} MB.",
            )
            return

        tg_send_message(
            self.token,
            chat_id,
            "Принял аудио. Начинаю обработку, это может занять несколько минут…",
        )

        t = threading.Thread(
            target=self._process_job_safe,
            args=(chat_id, file_id, filename),
            name=f"job-chat-{chat_id}",
            daemon=True,
        )
        t.start()

    def _process_job_safe(self, chat_id: int, file_id: str, filename: str) -> None:
        try:
            self._process_job(chat_id, file_id, filename)
        except Exception as e:
            if "file is too big" in str(e).lower():
                tg_send_message(
                    self.token,
                    chat_id,
                    "Не могу скачать этот файл через Telegram Bot API: Telegram отвечает `file is too big` на getFile.\n\n"
                    "Что можно сделать:\n"
                    "- отправить более короткое аудио или сжать (mp3/ogg)\n"
                    "- отправить голосовое сообщение (обычно оно меньше)\n"
                    "- разбить аудио на части и отправить несколькими сообщениями\n"
                    "- прислать ссылку на файл (Google Drive/Dropbox/и т.п.) — тогда можно будет скачать не через Telegram",
                )
                log(f"Job failed chat={chat_id} (telegram file too big): {e}")
                return
            tg_send_message(self.token, chat_id, f"Ошибка обработки: {e}")
            log(f"Job failed chat={chat_id}: {e}\n{traceback.format_exc()}")

    def _process_job(self, chat_id: int, file_id: str, filename: str) -> None:
        file_path = tg_get_file_path(self.token, file_id)
        raw = tg_download_file(self.token, file_path, timeout_sec=900)

        job_dir = self.data_dir / f"chat_{chat_id}" / now_id()
        job_dir.mkdir(parents=True, exist_ok=True)

        safe_name = (
            re.sub(r"[^0-9A-Za-zА-Яа-яЁё_.-]+", "_", Path(filename).name) or "input.bin"
        )
        in_path = job_dir / safe_name
        in_path.write_bytes(raw)

        def _status(text: str) -> None:
            tg_send_message(self.token, chat_id, text)

        mp3_path, summary_text = run_pipeline(
            audio_path=in_path,
            out_dir=job_dir,
            api_key=self.api_key,
            base_url=self.base_url,
            on_stage=_status,
        )

        tg_send_message(self.token, chat_id, "загружаю аудио в телеграм")
        tg_send_audio(
            self.token, chat_id, mp3_path, caption="Готово: краткая суммаризация"
        )
        tg_send_message(self.token, chat_id, summary_text[:3800])


def main() -> int:
    load_dotenv(Path(".env"))
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    base_url = (os.getenv("OPENAI_BASE_URL") or "").strip()

    if not token:
        print("ERROR: TELEGRAM_BOT_TOKEN is not set", file=sys.stderr)
        return 2
    if not api_key or not base_url:
        print("ERROR: OPENAI_API_KEY / OPENAI_BASE_URL are not set", file=sys.stderr)
        return 2

    ensure_ffmpeg()

    data_dir = Path(os.getenv("BOT_DATA_DIR", "/app/bot_data")).resolve()
    bot = Bot(token=token, api_key=api_key, base_url=base_url, data_dir=data_dir)
    bot.poll_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
