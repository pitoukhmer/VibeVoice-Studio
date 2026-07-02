import base64
import contextlib
import datetime
import asyncio
import hashlib
import json
import os
import re
import secrets
import sqlite3
import struct
import subprocess
import threading
import traceback
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, Iterator, List, Optional, Tuple, cast

import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from fastapi import FastAPI, WebSocket, HTTPException, Depends, UploadFile, File, Form, Request as FARequest
from fastapi.responses import FileResponse, Response
from starlette.websockets import WebSocketDisconnect, WebSocketState

from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)
from vibevoice.modular.streamer import AudioStreamer

import copy

BASE = Path(__file__).parent
SAMPLE_RATE = 24_000


def get_timestamp():
    timestamp = datetime.datetime.utcnow().replace(
        tzinfo=datetime.timezone.utc
    ).astimezone(
        datetime.timezone(datetime.timedelta(hours=8))
    ).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    return timestamp


# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------

class Database:
    DB_PATH = BASE / "vibevoice.db"

    def init(self) -> None:
        with contextlib.closing(sqlite3.connect(self.DB_PATH)) as conn:
            conn.row_factory = sqlite3.Row
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT DEFAULT 'user',
                    active INTEGER DEFAULT 1,
                    quota_khmer INTEGER DEFAULT 100000,
                    quota_azure INTEGER DEFAULT 50000,
                    quota_google INTEGER DEFAULT 200000,
                    quota_elevenlabs INTEGER DEFAULT 10000,
                    quota_vibevoice INTEGER DEFAULT -1,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS usage_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    engine TEXT NOT NULL,
                    chars INTEGER NOT NULL DEFAULT 0,
                    model TEXT DEFAULT '',
                    voice TEXT DEFAULT '',
                    filename TEXT DEFAULT '',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS cloned_voices (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    name TEXT NOT NULL,
                    voice_id TEXT NOT NULL,
                    engine TEXT DEFAULT 'elevenlabs',
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
            """)
            conn.commit()

            # Default admin
            row = conn.execute("SELECT id FROM users WHERE username='admin'").fetchone()
            if not row:
                ph = hashlib.sha256(b"admin123").hexdigest()
                conn.execute(
                    "INSERT INTO users (username, password_hash, role) VALUES (?,?,?)",
                    ("admin", ph, "admin"),
                )
                conn.commit()
                print("[db] Default admin created: admin / admin123")

            # Default settings
            default_folder = str(Path.home() / "VibeVoice-Exports")
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES ('output_folder', ?)",
                (default_folder,),
            )
            conn.commit()

    def _conn(self):
        conn = sqlite3.connect(self.DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn

    def get_user_by_credentials(self, username: str, password: str) -> Optional[dict]:
        ph = hashlib.sha256(password.encode()).hexdigest()
        with contextlib.closing(self._conn()) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username=? AND password_hash=? AND active=1",
                (username, ph),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_id(self, user_id: int) -> Optional[dict]:
        with contextlib.closing(self._conn()) as conn:
            row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            return dict(row) if row else None

    def list_users(self) -> List[dict]:
        with contextlib.closing(self._conn()) as conn:
            rows = conn.execute(
                "SELECT id,username,role,active,quota_khmer,quota_azure,quota_google,"
                "quota_elevenlabs,quota_vibevoice,created_at FROM users ORDER BY id"
            ).fetchall()
            return [dict(r) for r in rows]

    def create_user(self, username: str, password: str, role: str = "user", **quotas) -> int:
        ph = hashlib.sha256(password.encode()).hexdigest()
        with contextlib.closing(self._conn()) as conn:
            cur = conn.execute(
                "INSERT INTO users (username,password_hash,role,"
                "quota_khmer,quota_azure,quota_google,quota_elevenlabs,quota_vibevoice) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (username, ph, role,
                 quotas.get("quota_khmer", 100000),
                 quotas.get("quota_azure", 50000),
                 quotas.get("quota_google", 200000),
                 quotas.get("quota_elevenlabs", 10000),
                 quotas.get("quota_vibevoice", -1)),
            )
            conn.commit()
            return cur.lastrowid

    def update_user(self, user_id: int, **fields) -> None:
        allowed = {"role", "active", "quota_khmer", "quota_azure", "quota_google",
                   "quota_elevenlabs", "quota_vibevoice"}
        updates = {k: v for k, v in fields.items() if k in allowed}
        if "password" in fields:
            updates["password_hash"] = hashlib.sha256(fields["password"].encode()).hexdigest()
        if not updates:
            return
        cols = ", ".join(f"{k}=?" for k in updates)
        vals = list(updates.values()) + [user_id]
        with contextlib.closing(self._conn()) as conn:
            conn.execute(f"UPDATE users SET {cols} WHERE id=?", vals)
            conn.commit()

    def deactivate_user(self, user_id: int) -> None:
        with contextlib.closing(self._conn()) as conn:
            conn.execute("UPDATE users SET active=0 WHERE id=?", (user_id,))
            conn.commit()

    def log_usage(self, user_id: int, engine: str, chars: int,
                  model: str = "", voice: str = "", filename: str = "") -> None:
        with contextlib.closing(self._conn()) as conn:
            conn.execute(
                "INSERT INTO usage_log (user_id,engine,chars,model,voice,filename) VALUES (?,?,?,?,?,?)",
                (user_id, engine, chars, model, voice, filename),
            )
            conn.commit()

    def list_usage(self, engine: str = "", user_id: int = 0, limit: int = 100) -> List[dict]:
        with contextlib.closing(self._conn()) as conn:
            where, params = [], []
            if engine:
                where.append("engine=?"); params.append(engine)
            if user_id:
                where.append("user_id=?"); params.append(user_id)
            clause = ("WHERE " + " AND ".join(where)) if where else ""
            params.append(limit)
            rows = conn.execute(
                f"SELECT * FROM usage_log {clause} ORDER BY id DESC LIMIT ?", params
            ).fetchall()
            return [dict(r) for r in rows]

    def get_setting(self, key: str, default: str = "") -> str:
        with contextlib.closing(self._conn()) as conn:
            row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
            return row["value"] if row else default

    def set_setting(self, key: str, value: str) -> None:
        with contextlib.closing(self._conn()) as conn:
            conn.execute("INSERT OR REPLACE INTO settings (key,value) VALUES (?,?)", (key, value))
            conn.commit()

    def list_settings(self) -> dict:
        with contextlib.closing(self._conn()) as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def add_cloned_voice(self, user_id: int, name: str, voice_id: str, engine: str = "elevenlabs") -> None:
        with contextlib.closing(self._conn()) as conn:
            conn.execute(
                "INSERT INTO cloned_voices (user_id,name,voice_id,engine) VALUES (?,?,?,?)",
                (user_id, name, voice_id, engine),
            )
            conn.commit()

    def list_cloned_voices(self) -> List[dict]:
        with contextlib.closing(self._conn()) as conn:
            rows = conn.execute("SELECT * FROM cloned_voices ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------

_tokens: Dict[str, dict] = {}  # token → {user_id, username, role, expires}


def create_token(user_id: int, username: str, role: str) -> str:
    token = secrets.token_urlsafe(32)
    expires = datetime.datetime.utcnow() + datetime.timedelta(hours=24)
    _tokens[token] = {"user_id": user_id, "username": username, "role": role, "expires": expires}
    return token


def validate_token(token: str) -> Optional[dict]:
    entry = _tokens.get(token)
    if not entry:
        return None
    if datetime.datetime.utcnow() > entry["expires"]:
        _tokens.pop(token, None)
        return None
    return entry


def _extract_token(request: FARequest) -> Optional[str]:
    auth = request.headers.get("Authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:]
    return request.cookies.get("token")


async def get_current_user(request: FARequest) -> dict:
    token = _extract_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required")
    user = validate_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired token")
    return user


async def optional_user(request: FARequest) -> Optional[dict]:
    token = _extract_token(request)
    if not token:
        return None
    return validate_token(token)


async def require_admin(user: dict = Depends(get_current_user)) -> dict:
    if user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


# ---------------------------------------------------------------------------
# StreamingTTSService
# ---------------------------------------------------------------------------

class StreamingTTSService:
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        inference_steps: int = 5,
    ) -> None:
        self.model_path = model_path
        self.inference_steps = inference_steps
        self.sample_rate = SAMPLE_RATE

        self.processor: Optional[VibeVoiceStreamingProcessor] = None
        self.model: Optional[VibeVoiceStreamingForConditionalGenerationInference] = None
        self.voice_presets: Dict[str, Path] = {}
        self.default_voice_key: Optional[str] = None
        self._voice_cache: Dict[str, Tuple[object, Path, str]] = {}

        if device == "mpx":
            print("Note: device 'mpx' detected, treating it as 'mps'.")
            device = "mps"
        if device == "mps" and not torch.backends.mps.is_available():
            print("Warning: MPS not available. Falling back to CPU.")
            device = "cpu"
        self.device = device
        self._torch_device = torch.device(device)

    def load(self) -> None:
        print(f"[startup] Loading processor from {self.model_path}")
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(self.model_path)

        if self.device == "mps":
            load_dtype = torch.float32
            device_map = None
            attn_impl_primary = "sdpa"
        elif self.device == "cuda":
            load_dtype = torch.bfloat16
            device_map = 'cuda'
            attn_impl_primary = "flash_attention_2"
        else:
            load_dtype = torch.float32
            device_map = 'cpu'
            attn_impl_primary = "sdpa"
        print(f"Using device: {device_map}, torch_dtype: {load_dtype}, attn_implementation: {attn_impl_primary}")
        try:
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                self.model_path,
                torch_dtype=load_dtype,
                device_map=device_map,
                attn_implementation=attn_impl_primary,
            )
            if self.device == "mps":
                self.model.to("mps")
        except Exception as e:
            if attn_impl_primary == 'flash_attention_2':
                print("Error loading the model. Trying to use SDPA.")
                self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                    self.model_path,
                    torch_dtype=load_dtype,
                    device_map=self.device,
                    attn_implementation='sdpa',
                )
                print("Load model with SDPA successfully ")
            else:
                raise e

        self.model.eval()
        self.model.model.noise_scheduler = self.model.model.noise_scheduler.from_config(
            self.model.model.noise_scheduler.config,
            algorithm_type="sde-dpmsolver++",
            beta_schedule="squaredcos_cap_v2",
        )
        self.model.set_ddpm_inference_steps(num_steps=self.inference_steps)
        self.voice_presets = self._load_voice_presets()
        preset_name = os.environ.get("VOICE_PRESET")
        self.default_voice_key = self._determine_voice_key(preset_name)
        self._ensure_voice_cached(self.default_voice_key)

    def _load_voice_presets(self) -> Dict[str, Path]:
        voices_dir = BASE.parent / "voices" / "streaming_model"
        if not voices_dir.exists():
            raise RuntimeError(f"Voices directory not found: {voices_dir}")
        presets: Dict[str, Path] = {}
        for pt_path in voices_dir.rglob("*.pt"):
            relative = pt_path.relative_to(voices_dir)
            parts = list(relative.parts)
            if len(parts) == 1:
                key = pt_path.stem
            else:
                key = "/".join(parts[:-1]) + "/" + pt_path.stem
            presets[key] = pt_path
        if not presets:
            raise RuntimeError(f"No voice preset (.pt) files found in {voices_dir}")
        print(f"[startup] Found {len(presets)} voice presets")
        return dict(sorted(presets.items()))

    def _determine_voice_key(self, name: Optional[str]) -> str:
        if name and name in self.voice_presets:
            return name
        default_key = "en-Carter_man"
        if default_key in self.voice_presets:
            return default_key
        first_key = next(iter(self.voice_presets))
        print(f"[startup] Using fallback voice preset: {first_key}")
        return first_key

    def _ensure_voice_cached(self, key: str) -> Tuple[object, Path, str]:
        if key not in self.voice_presets:
            raise RuntimeError(f"Voice preset {key!r} not found")
        if key not in self._voice_cache:
            preset_path = self.voice_presets[key]
            print(f"[startup] Loading voice preset {key} from {preset_path}")
            with torch.serialization.safe_globals([BaseModelOutputWithPast, DynamicCache]):
                prefilled_outputs = torch.load(
                    preset_path,
                    map_location=self._torch_device,
                    weights_only=False,
                )
            self._voice_cache[key] = prefilled_outputs
        return self._voice_cache[key]

    def _get_voice_resources(self, requested_key: Optional[str]) -> Tuple[str, object]:
        key = requested_key if requested_key and requested_key in self.voice_presets else self.default_voice_key
        if key is None:
            key = next(iter(self.voice_presets))
            self.default_voice_key = key
        prefilled_outputs = self._ensure_voice_cached(key)
        return key, prefilled_outputs

    def _prepare_inputs(self, text: str, prefilled_outputs: object):
        if not self.processor or not self.model:
            raise RuntimeError("StreamingTTSService not initialized")
        processor_kwargs = {
            "text": text.strip(),
            "cached_prompt": prefilled_outputs,
            "padding": True,
            "return_tensors": "pt",
            "return_attention_mask": True,
        }
        processed = self.processor.process_input_with_cached_prompt(**processor_kwargs)
        prepared = {
            key: value.to(self._torch_device) if hasattr(value, "to") else value
            for key, value in processed.items()
        }
        return prepared

    def _run_generation(self, inputs, audio_streamer, errors, cfg_scale, do_sample,
                        temperature, top_p, refresh_negative, prefilled_outputs, stop_event):
        try:
            self.model.generate(
                **inputs,
                max_new_tokens=None,
                cfg_scale=cfg_scale,
                tokenizer=self.processor.tokenizer,
                generation_config={
                    "do_sample": do_sample,
                    "temperature": temperature if do_sample else 1.0,
                    "top_p": top_p if do_sample else 1.0,
                },
                audio_streamer=audio_streamer,
                stop_check_fn=stop_event.is_set,
                verbose=False,
                refresh_negative=refresh_negative,
                all_prefilled_outputs=copy.deepcopy(prefilled_outputs),
            )
        except Exception as exc:
            errors.append(exc)
            traceback.print_exc()
            audio_streamer.end()

    def stream(self, text, cfg_scale=1.5, do_sample=False, temperature=0.9, top_p=0.9,
               refresh_negative=True, inference_steps=None, voice_key=None,
               log_callback=None, stop_event=None) -> Iterator[np.ndarray]:
        if not text.strip():
            return
        text = text.replace("’", "'")
        selected_voice, prefilled_outputs = self._get_voice_resources(voice_key)

        def emit(event, **payload):
            if log_callback:
                try:
                    log_callback(event, **payload)
                except Exception as exc:
                    print(f"[log_callback] Error while emitting {event}: {exc}")

        steps_to_use = self.inference_steps
        if inference_steps is not None:
            try:
                parsed_steps = int(inference_steps)
                if parsed_steps > 0:
                    steps_to_use = parsed_steps
            except (TypeError, ValueError):
                pass
        if self.model:
            self.model.set_ddpm_inference_steps(num_steps=steps_to_use)
        self.inference_steps = steps_to_use

        inputs = self._prepare_inputs(text, prefilled_outputs)
        audio_streamer = AudioStreamer(batch_size=1, stop_signal=None, timeout=None)
        errors: list = []
        stop_signal = stop_event or threading.Event()

        thread = threading.Thread(
            target=self._run_generation,
            kwargs={
                "inputs": inputs,
                "audio_streamer": audio_streamer,
                "errors": errors,
                "cfg_scale": cfg_scale,
                "do_sample": do_sample,
                "temperature": temperature,
                "top_p": top_p,
                "refresh_negative": refresh_negative,
                "prefilled_outputs": prefilled_outputs,
                "stop_event": stop_signal,
            },
            daemon=True,
        )
        thread.start()

        generated_samples = 0
        try:
            stream = audio_streamer.get_stream(0)
            for audio_chunk in stream:
                if torch.is_tensor(audio_chunk):
                    audio_chunk = audio_chunk.detach().cpu().to(torch.float32).numpy()
                else:
                    audio_chunk = np.asarray(audio_chunk, dtype=np.float32)
                if audio_chunk.ndim > 1:
                    audio_chunk = audio_chunk.reshape(-1)
                peak = np.max(np.abs(audio_chunk)) if audio_chunk.size else 0.0
                if peak > 1.0:
                    audio_chunk = audio_chunk / peak
                generated_samples += int(audio_chunk.size)
                emit("model_progress",
                     generated_sec=generated_samples / self.sample_rate,
                     chunk_sec=audio_chunk.size / self.sample_rate)
                yield audio_chunk.astype(np.float32, copy=False)
        finally:
            stop_signal.set()
            audio_streamer.end()
            thread.join()
            if errors:
                emit("generation_error", message=str(errors[0]))
                raise errors[0]

    def chunk_to_pcm16(self, chunk: np.ndarray) -> bytes:
        chunk = np.clip(chunk, -1.0, 1.0)
        pcm = (chunk * 32767.0).astype(np.int16)
        return pcm.tobytes()


# ---------------------------------------------------------------------------
# Khmer text normalization
# ---------------------------------------------------------------------------
try:
    import tha.normalize  as _tha_norm
    import tha.cardinals  as _tha_card
    import tha.decimals   as _tha_dec
    import tha.currency   as _tha_cur
    import tha.ordinals   as _tha_ord
    import tha.phone_numbers as _tha_phone
    import tha.urls as _tha_urls
    import tha.datetime as _tha_datetime
    import tha.hashtags as _tha_hash
    import tha.ascii_lines as _tha_ascii
    import tha.license_plate as _tha_license
    import tha.parenthesis as _tha_paren
    _THA_AVAILABLE = True
except ImportError:
    _THA_AVAILABLE = False
    print("[khmer] WARNING: 'tha' package not found. Install with: pip install tha")

_KHMER_HD_AVAILABLE = False
try:
    import librosa as _librosa_check  # noqa: F401
    import scipy.signal as _scipy_signal_check  # noqa: F401
    _KHMER_HD_AVAILABLE = True
    print("[khmer] HD mode available (librosa + scipy soxr_hq resampler)")
except ImportError:
    print("[khmer] HD mode disabled — install librosa and scipy")


# ---------------------------------------------------------------------------
# Khmer TTS Service
# ---------------------------------------------------------------------------

class KhmerTTSService:
    MODEL_REPO          = "KrorngAI/mms-tts-khm-finetuned"
    MODEL_REPO_FALLBACK = "facebook/mms-tts-khm"
    _SENTENCE_RE = re.compile(r'([។!?॥៕៖\n]+)')
    MAX_CHUNK_CHARS = 250

    VOICE_STYLES = [
        {"id": "default",      "label": "Default"},
        {"id": "newscast",     "label": "Newscast"},
        {"id": "calm",         "label": "Calm"},
        {"id": "cheerful",     "label": "Cheerful"},
        {"id": "sad",          "label": "Sad"},
        {"id": "excited",      "label": "Excited"},
        {"id": "whispering",   "label": "Whispering"},
        {"id": "empathetic",   "label": "Empathetic"},
        {"id": "storytelling", "label": "Storytelling"},
        {"id": "assistant",    "label": "Assistant"},
        {"id": "fast",         "label": "Fast"},
        {"id": "slow",         "label": "Slow (Learning)"},
    ]

    _STYLE_PARAMS: Dict[str, Tuple[float, float, float]] = {
        "default":      (  0.0,  1.00,  1.00),
        "newscast":     ( +0.5,  1.06,  1.00),
        "calm":         ( -0.5,  0.88,  0.90),
        "cheerful":     ( +2.0,  1.10,  1.05),
        "sad":          ( -1.5,  0.82,  0.85),
        "excited":      ( +2.5,  1.18,  1.08),
        "whispering":   ( -0.5,  0.88,  0.32),
        "empathetic":   ( -0.5,  0.90,  0.92),
        "storytelling": ( -1.0,  0.87,  0.95),
        "assistant":    (  0.0,  1.02,  1.00),
        "fast":         (  0.0,  1.32,  1.00),
        "slow":         (  0.0,  0.70,  1.00),
    }

    _RB_ARGS: Dict[str, str] = {"--fine": "", "--formant": ""}

    _EN_LETTER_NAMES: Dict[str, str] = {
        'a': 'អេ',    'b': 'ប៊ី',   'c': 'ស៊ី',   'd': 'ឌី',    'e': 'អ៊ី',
        'f': 'អែហ្វ',  'g': 'ជី',    'h': 'អែច',   'i': 'អ៊ាយ',  'j': 'ជ',
        'k': 'ខេ',    'l': 'អែល',  'm': 'អែម',   'n': 'អែន',   'o': 'អូ',
        'p': 'ភី',    'q': 'គ្យូ',  'r': 'អ័រ',   's': 'អែស',   't': 'ទី',
        'u': 'យូ',    'v': 'វ',     'w': 'ដបើយូ', 'x': 'អ',     'y': 'វ៉ាយ',
        'z': 'ហ្ស',
    }

    _LATIN_RE = re.compile(r'[a-zA-Z]+')
    _STRIP_RE = re.compile(r'[^ក-៿\s\-.,!?;:()\[\]]', re.UNICODE)
    _COMMA_NUM_RE = re.compile(r'(?<!\w)\d{1,3}(?:,\d{3})+(?!\w)')

    def _normalize_text(self, text: str) -> str:
        """Full MMS normalization — includes Latin-to-Khmer letter-name transform."""
        text = self._COMMA_NUM_RE.sub(lambda m: m.group(0).replace(',', ''), text)
        if _THA_AVAILABLE:
            text = _tha_ascii.processor(text)
            text = _tha_paren.processor(text)
            text = _tha_hash.processor(text)
            text = _tha_urls.processor(text)
            text = _tha_phone.processor(text, chunk_size=2)
            try:
                text = _tha_datetime.time_processor(text)
                text = _tha_datetime.date_processor(text)
            except Exception:
                pass
            text = _tha_license.processor(text)
            text = _tha_norm.processor(text)
            text = _tha_ord.processor(text)
            text = _tha_cur.processor(text)
            text = _tha_dec.processor(text)
            text = _tha_card.processor(text)
            text = text.replace('▁', ' ')
        text = self._LATIN_RE.sub(
            lambda m: ''.join(self._EN_LETTER_NAMES.get(c, '') for c in m.group(0).lower()),
            text,
        )
        text = self._STRIP_RE.sub('', text)
        return ' '.join(text.split())

    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._model = None
        self._tokenizer = None
        self._sample_rate: int = 16_000
        self._lock = threading.Lock()
        self._loaded = False
        self.loaded_repo: Optional[str] = None

    def load(self) -> None:
        from transformers import AutoTokenizer, VitsModel
        for repo in (self.MODEL_REPO, self.MODEL_REPO_FALLBACK):
            try:
                print(f"[khmer] Loading {repo} …")
                self._tokenizer = AutoTokenizer.from_pretrained(repo)
                self._model = VitsModel.from_pretrained(repo)
                self._model.eval()
                # Lower noise → more stable/consistent output (defaults: 0.667 / 0.8)
                self._model.config.noise_scale          = 0.45
                self._model.config.noise_scale_duration = 0.65
                self._sample_rate = self._model.config.sampling_rate
                self._loaded = True
                self.loaded_repo = repo
                print(f"[khmer] Model ready ({repo}, sample_rate={self._sample_rate})")
                break
            except Exception as exc:
                print(f"[khmer] WARNING: failed to load {repo}: {exc}")
        if not self._loaded:
            print("[khmer] ERROR: all Khmer model repos failed to load")

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def loaded(self) -> bool:
        return self._loaded

    def _split_text(self, text: str) -> List[str]:
        parts = self._SENTENCE_RE.split(text)
        segments: List[str] = []
        i = 0
        while i < len(parts):
            seg = parts[i]
            if i + 1 < len(parts):
                seg += parts[i + 1]
                i += 2
            else:
                i += 1
            if seg.strip():
                segments.append(seg)

        chunks: List[str] = []
        current = ""
        for seg in segments:
            if len(current) + len(seg) <= self.MAX_CHUNK_CHARS:
                current += seg
            else:
                if current.strip():
                    chunks.append(current.strip())
                while len(seg) > self.MAX_CHUNK_CHARS:
                    chunks.append(seg[:self.MAX_CHUNK_CHARS])
                    seg = seg[self.MAX_CHUNK_CHARS:]
                current = seg
        if current.strip():
            chunks.append(current.strip())
        return chunks if chunks else [text.strip()]

    def _apply_voice_style(self, audio: np.ndarray, style: str,
                           pitch_adjust: float = 0.0) -> np.ndarray:
        """Apply pitch shift and amplitude only. Speed is handled at synthesis time via speaking_rate."""
        base = self._STYLE_PARAMS.get(style, self._STYLE_PARAMS["default"])
        pitch_steps = base[0] + pitch_adjust
        amplitude   = base[2]

        if audio.size == 0:
            return audio

        result = audio.astype(np.float32, copy=True)
        if pitch_steps != 0.0:
            try:
                import pyrubberband as pyrb
                result = pyrb.pitch_shift(
                    result, self._sample_rate, n_steps=pitch_steps,
                    rbargs=dict(self._RB_ARGS),
                ).astype(np.float32)
            except (ImportError, Exception) as e:
                print(f"[khmer] pyrubberband pitch_shift failed ({e}), using scipy")
                try:
                    import librosa
                    result = librosa.effects.pitch_shift(result, sr=self._sample_rate, n_steps=pitch_steps)
                except Exception as e2:
                    print(f"[khmer] librosa pitch_shift also failed ({e2}), skipping pitch")

        if amplitude != 1.0:
            result = np.clip(result * amplitude, -1.0, 1.0)
        return result

    def _enhance_audio(self, audio: np.ndarray) -> Tuple[np.ndarray, int]:
        """HD mode: upsample 16kHz→44.1kHz (soxr_hq) + spectral clarity boost."""
        target_sr = 44_100
        try:
            import librosa
            from scipy.signal import butter, sosfilt

            # High-quality resampling (SOX resampler — much better than linear)
            up = librosa.resample(audio, orig_sr=self._sample_rate,
                                  target_sr=target_sr, res_type='soxr_hq')

            # Spectral clarity: boost voiced speech bins above local noise floor
            n_fft, hop = 2048, 512
            D = librosa.stft(up, n_fft=n_fft, hop_length=hop)
            mag, phase = np.abs(D), np.angle(D)
            # Estimate noise floor per frequency bin (median over time)
            noise_est = np.median(mag, axis=1, keepdims=True) * 0.8
            mask = np.clip((mag - noise_est) / (mag + 1e-8), 0.6, 1.0)
            D_clean = (mag * mask) * np.exp(1j * phase)
            up = librosa.istft(D_clean, hop_length=hop, length=len(up))

            # Gentle treble lift at 5kHz+ (~+1.5 dB) — matches Azure's brighter timbre
            sos = butter(1, 5000 / (target_sr / 2), btype='high', output='sos')
            hf_lift = sosfilt(sos, up)
            up = np.clip(up + 0.10 * hf_lift, -1.0, 1.0).astype(np.float32)

            print(f"[khmer] HD enhance: 16kHz→{target_sr}Hz, spectral+treble boost applied")
            return up, target_sr
        except Exception as exc:
            print(f"[khmer] HD enhance failed: {exc} — returning original")
            return audio, self._sample_rate

    def synthesize(self, text: str, voice_style: str = "default",
                   pitch_adjust: float = 0.0, speed_adjust: float = 1.0,
                   hd_mode: bool = False) -> Tuple[np.ndarray, int]:
        if not self._loaded:
            raise RuntimeError("Khmer TTS model is not loaded")
        text = self._normalize_text(text)
        if not text:
            return np.zeros(0, dtype=np.float32), self._sample_rate
        chunks = self._split_text(text)
        base = self._STYLE_PARAMS.get(voice_style, self._STYLE_PARAMS["default"])
        # Speed is handled generatively via speaking_rate (more natural than post time-stretch)
        speaking_rate = base[1] * speed_adjust
        print(f"[khmer] Synthesizing {len(chunks)} chunk(s), style={voice_style!r}, "
              f"speaking_rate={speaking_rate:.2f}, hd={hd_mode}")
        silence = np.zeros(int(self._sample_rate * 0.12), dtype=np.float32)
        audio_parts: List[np.ndarray] = []
        with self._lock:
            # Set speaking_rate via config (transformers < 5.x doesn't accept it as a forward kwarg)
            self._model.config.speaking_rate = speaking_rate
            for idx, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue
                inputs = self._tokenizer(chunk, return_tensors="pt")
                input_ids = inputs["input_ids"].long()
                attention_mask = inputs["attention_mask"].long()
                with torch.no_grad():
                    waveform = self._model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    ).waveform
                audio_parts.append(waveform.squeeze().cpu().numpy().astype(np.float32))
                if idx < len(chunks) - 1:
                    audio_parts.append(silence)
        if not audio_parts:
            return np.zeros(0, dtype=np.float32), self._sample_rate
        full_audio = np.concatenate(audio_parts)
        result = self._apply_voice_style(full_audio, voice_style, pitch_adjust)
        if hd_mode:
            result, out_sr = self._enhance_audio(result)
            return result, out_sr
        return result, self._sample_rate


def normalize_text_neural(text: str) -> str:
    """Light normalization for neural engines (Edge/Azure).

    Runs number/currency/date expansion via ``tha`` but does NOT convert
    Latin characters to Khmer letter-names.  Neural voices handle embedded
    English natively — mangling brand words like "Pitou Foods" into Khmer
    letter soup must be avoided.
    """
    # Strip commas from formatted numbers (1,000 → 1000)
    text = KhmerTTSService._COMMA_NUM_RE.sub(
        lambda m: m.group(0).replace(',', ''), text,
    )
    if _THA_AVAILABLE:
        text = _tha_ascii.processor(text)
        text = _tha_paren.processor(text)
        text = _tha_hash.processor(text)
        text = _tha_urls.processor(text)
        text = _tha_phone.processor(text, chunk_size=2)
        try:
            text = _tha_datetime.time_processor(text)
            text = _tha_datetime.date_processor(text)
        except Exception:
            pass
        text = _tha_license.processor(text)
        text = _tha_norm.processor(text)
        text = _tha_ord.processor(text)
        text = _tha_cur.processor(text)
        text = _tha_dec.processor(text)
        text = _tha_card.processor(text)
        text = text.replace('▁', ' ')
    # DO NOT run _LATIN_RE or _STRIP_RE — keep English words intact
    return ' '.join(text.split())


def _pcm16_to_wav(pcm_bytes: bytes, sample_rate: int) -> bytes:
    byte_rate = sample_rate * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm_bytes), b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, byte_rate, 2, 16,
        b"data", len(pcm_bytes),
    )
    return header + pcm_bytes


def _make_wav(samples: np.ndarray, sample_rate: int) -> bytes:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    data = pcm16.tobytes()
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(data), b"WAVE",
        b"fmt ", 16, 1, num_channels, sample_rate,
        byte_rate, block_align, bits_per_sample,
        b"data", len(data),
    )
    return header + data


# ---------------------------------------------------------------------------
# ElevenLabs TTS service
# ---------------------------------------------------------------------------

class ElevenLabsService:
    API_BASE      = "https://api.elevenlabs.io/v1"
    OUTPUT_FORMAT = "pcm_24000"
    SAMPLE_RATE   = 24_000

    VOICES: List[Dict[str, str]] = [
        {"id": "21m00Tcm4TlvDq8ikWAM", "label": "Rachel (Female, Calm)"},
        {"id": "29vD33N1BoQ8amXqA38X9Di","label": "Drew (Male, Well-rounded)"},
        {"id": "pNInz6obpgDQGcFmaJgB",  "label": "Adam (Male, Deep)"},
        {"id": "EXAVITQu4vr4xnSDxMaL",  "label": "Bella (Female, Soft)"},
        {"id": "XB0fDUnXU5powFXDhCwa",  "label": "Charlotte (Female, Assertive)"},
        {"id": "yoZ06aMxZJJ28mfd3POQ",  "label": "Sam (Male, Neutral)"},
        {"id": "jsCqWAovK2LkecY7zXl4",  "label": "Freya (Female, Expressive)"},
        {"id": "g5CIjZEefAph4nQFvHAz",  "label": "Ethan (Male, Whispery)"},
    ]

    MODELS: List[Dict[str, str]] = [
        {"id": "eleven_multilingual_v2", "label": "Multilingual v2 — best quality (29 langs)"},
        {"id": "eleven_flash_v2_5",      "label": "Flash v2.5 — fastest (32 langs)"},
        {"id": "eleven_turbo_v2_5",      "label": "Turbo v2.5 — balanced speed/quality"},
    ]

    def __init__(self, api_key: str = "") -> None:
        self.api_key = api_key.strip()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def synthesize(self, text, voice_id="21m00Tcm4TlvDq8ikWAM",
                   model_id="eleven_multilingual_v2", stability=0.5,
                   similarity_boost=0.75, style=0.0, speed=1.0) -> bytes:
        if not self.api_key:
            raise RuntimeError("ELEVENLABS_API_KEY not configured")
        import urllib.request as _urlreq
        import urllib.error   as _urlerr

        url = f"{self.API_BASE}/text-to-speech/{voice_id}?output_format={self.OUTPUT_FORMAT}"
        body = json.dumps({
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability":        max(0.0, min(1.0, stability)),
                "similarity_boost": max(0.0, min(1.0, similarity_boost)),
                "style":            max(0.0, min(1.0, style)),
                "use_speaker_boost": True,
                "speed":            max(0.7, min(1.3, speed)),
            },
        }).encode("utf-8")
        req = _urlreq.Request(url, data=body,
            headers={"xi-api-key": self.api_key, "Content-Type": "application/json", "Accept": "audio/pcm"},
            method="POST")
        try:
            with _urlreq.urlopen(req, timeout=30) as resp:
                pcm_bytes = resp.read()
        except _urlerr.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs API error {exc.code}: {err_body}") from exc
        return _pcm16_to_wav(pcm_bytes, self.SAMPLE_RATE)

    def clone_voice(self, name: str, description: str, audio_bytes: bytes, filename: str) -> str:
        if not self.api_key:
            raise RuntimeError("ELEVENLABS_API_KEY not configured")
        import urllib.request as _urlreq
        import urllib.error   as _urlerr

        boundary = secrets.token_hex(16)

        def field(fname: str, value: str) -> bytes:
            return (
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"{fname}\"\r\n\r\n{value}\r\n"
            ).encode("utf-8")

        body = b""
        body += field("name", name)
        body += field("description", description)
        body += (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"files\"; filename=\"{filename}\"\r\n"
            f"Content-Type: audio/mpeg\r\n\r\n"
        ).encode("utf-8")
        body += audio_bytes
        body += f"\r\n--{boundary}--\r\n".encode("utf-8")

        req = _urlreq.Request(
            f"{self.API_BASE}/voices/add",
            data=body,
            headers={
                "xi-api-key": self.api_key,
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with _urlreq.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read())
        except _urlerr.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"ElevenLabs clone error {exc.code}: {err_body}") from exc
        return result["voice_id"]

    def list_voices(self) -> List[dict]:
        if not self.api_key:
            return self.VOICES
        import urllib.request as _urlreq
        try:
            req = _urlreq.Request(
                f"{self.API_BASE}/voices",
                headers={"xi-api-key": self.api_key},
            )
            with _urlreq.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read())
            return [{"id": v["voice_id"], "label": v["name"]} for v in data.get("voices", [])]
        except Exception:
            return self.VOICES


# ---------------------------------------------------------------------------
# Azure Cognitive Services TTS
# ---------------------------------------------------------------------------

class AzureTTSService:
    SAMPLE_RATE = 24_000
    OUTPUT_FMT  = "riff-24khz-16bit-mono-pcm"

    VOICES: List[Dict[str, str]] = [
        {"id": "km-KH-SreymomNeural", "label": "Sreymom (Female)"},
        {"id": "km-KH-PisethNeural",  "label": "Piseth (Male)"},
    ]

    SPEEDS: List[Dict[str, str]] = [
        {"id": "x-slow",  "label": "Very Slow (Learning)"},
        {"id": "slow",    "label": "Slow"},
        {"id": "medium",  "label": "Normal"},
        {"id": "fast",    "label": "Fast"},
        {"id": "x-fast",  "label": "Very Fast"},
    ]

    def __init__(self, api_key: str = "", region: str = "southeastasia") -> None:
        self.api_key = api_key.strip()
        self.region  = region.strip() or "southeastasia"

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    @property
    def endpoint(self) -> str:
        return f"https://{self.region}.tts.speech.microsoft.com/cognitiveservices/v1"

    def synthesize(self, text, voice="km-KH-SreymomNeural", rate="medium",
                   pitch="0Hz", volume="default") -> bytes:
        if not self.api_key:
            raise RuntimeError("AZURE_TTS_KEY not configured")
        import urllib.request as _urlreq
        import urllib.error   as _urlerr
        import xml.sax.saxutils as _sax

        lang = voice[:5]
        safe_text = _sax.escape(text)
        ssml = (
            f"<speak version='1.0' "
            f"xmlns='http://www.w3.org/2001/10/synthesis' "
            f"xmlns:mstts='http://www.w3.org/2001/mstts' "
            f"xml:lang='{lang}'>"
            f"<voice name='{voice}'>"
            f"<prosody rate='{rate}' pitch='{pitch}' volume='{volume}'>"
            f"{safe_text}"
            f"</prosody>"
            f"</voice>"
            f"</speak>"
        ).encode("utf-8")
        req = _urlreq.Request(self.endpoint, data=ssml,
            headers={
                "Ocp-Apim-Subscription-Key": self.api_key,
                "Content-Type":    "application/ssml+xml",
                "X-Microsoft-OutputFormat": self.OUTPUT_FMT,
                "User-Agent":      "vibevoice-demo",
            }, method="POST")
        try:
            with _urlreq.urlopen(req, timeout=30) as resp:
                return resp.read()
        except _urlerr.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Azure TTS error {exc.code}: {err_body}") from exc


# ---------------------------------------------------------------------------
# Google Cloud TTS Service
# ---------------------------------------------------------------------------

class GoogleTTSService:
    API_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
    SAMPLE_RATE = 24_000

    # NOTE: Google Cloud TTS does NOT currently offer km-KH voices.
    # These entries are kept as placeholders; the engine is hidden in the
    # Khmer UI until Google actually ships Khmer support.
    VOICES: List[Dict[str, str]] = [
        {"id": "km-KH-Standard-A", "label": "Phalla (Female A)", "gender": "FEMALE"},
        {"id": "km-KH-Standard-B", "label": "Bopha (Female B)",  "gender": "FEMALE"},
        {"id": "km-KH-Standard-C", "label": "Dara (Male A)",     "gender": "MALE"},
        {"id": "km-KH-Standard-D", "label": "Rith (Male B)",     "gender": "MALE"},
    ]

    def __init__(self, api_key: str = "") -> None:
        self.api_key = api_key.strip()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def synthesize(self, text: str, voice_id: str = "km-KH-Standard-A",
                   speaking_rate: float = 1.0, pitch: float = 0.0) -> bytes:
        if not self.api_key:
            raise RuntimeError("GOOGLE_TTS_KEY not configured")
        import urllib.request as _urlreq
        import urllib.error   as _urlerr

        body = json.dumps({
            "input": {"text": text},
            "voice": {"languageCode": "km-KH", "name": voice_id},
            "audioConfig": {
                "audioEncoding": "LINEAR16",
                "sampleRateHertz": self.SAMPLE_RATE,
                "speakingRate": max(0.25, min(4.0, speaking_rate)),
                "pitch": max(-20.0, min(20.0, pitch)),
            },
        }).encode("utf-8")
        url = f"{self.API_URL}?key={self.api_key}"
        req = _urlreq.Request(url, data=body,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with _urlreq.urlopen(req, timeout=30) as resp:
                result = json.loads(resp.read())
        except _urlerr.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Google TTS error {exc.code}: {err_body}") from exc
        pcm_bytes = base64.b64decode(result["audioContent"])
        return _pcm16_to_wav(pcm_bytes, self.SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Edge TTS Service (Microsoft Edge neural voices — free, no API key)
# ---------------------------------------------------------------------------

class EdgeTTSService:
    """Wraps the `edge-tts` package for free Microsoft neural TTS.

    Uses the same km-KH-PisethNeural / km-KH-SreymomNeural voices as Azure
    but over the free Edge speech service.  Speed and pitch are applied via
    native SSML parameters — NO post-processing through librosa/RubberBand.
    """
    SAMPLE_RATE = 24_000

    VOICES: List[Dict[str, str]] = [
        {"id": "km-KH-PisethNeural",  "label": "Piseth (Male)"},
        {"id": "km-KH-SreymomNeural", "label": "Sreymom (Female)"},
    ]

    SPEEDS: List[Dict[str, str]] = [
        {"id": "-50%",  "label": "Very Slow"},
        {"id": "-25%",  "label": "Slow"},
        {"id": "+0%",   "label": "Normal"},
        {"id": "+25%",  "label": "Fast"},
        {"id": "+50%",  "label": "Very Fast"},
    ]

    @property
    def available(self) -> bool:
        """Always available — edge-tts is free and needs no API key."""
        return True

    def synthesize(self, text: str, voice: str = "km-KH-PisethNeural",
                   rate: str = "+0%", pitch: str = "+0Hz") -> bytes:
        """Synthesize text to WAV bytes (24 kHz PCM16 mono)."""
        import edge_tts
        import io

        valid_voices = {v["id"] for v in self.VOICES}
        if voice not in valid_voices:
            voice = "km-KH-PisethNeural"

        async def _synth() -> bytes:
            communicate = edge_tts.Communicate(
                text, voice, rate=rate, pitch=pitch,
            )
            audio_chunks: list[bytes] = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])
            if not audio_chunks:
                raise RuntimeError("Edge TTS returned no audio data")
            # edge-tts returns MP3 by default; decode to PCM via wave/ffmpeg
            mp3_data = b"".join(audio_chunks)
            return self._mp3_to_wav(mp3_data)

        # Run the async edge-tts call from sync context
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            # We're inside an existing event loop (FastAPI) — use a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(asyncio.run, _synth())
                return future.result(timeout=30)
        else:
            return asyncio.run(_synth())

    @staticmethod
    def _mp3_to_wav(mp3_data: bytes) -> bytes:
        """Convert MP3 bytes to WAV (24kHz PCM16 mono) via ffmpeg."""
        try:
            result = subprocess.run(
                ['ffmpeg', '-y', '-i', 'pipe:0',
                 '-ar', '24000', '-ac', '1', '-f', 'wav', 'pipe:1'],
                input=mp3_data, capture_output=True, timeout=15,
            )
            if result.returncode == 0 and result.stdout:
                return result.stdout
            raise RuntimeError(
                f"ffmpeg conversion failed (code {result.returncode}): "
                f"{result.stderr.decode('utf-8', errors='replace')[:200]}"
            )
        except FileNotFoundError:
            raise RuntimeError(
                "ffmpeg not found — edge-tts returns MP3 which needs ffmpeg "
                "for WAV conversion. Install ffmpeg: brew install ffmpeg"
            )


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI()


@app.on_event("startup")
async def _startup() -> None:
    # Database and auth — must initialize first, independent of model availability
    db = Database()
    db.init()
    app.state.db = db
    app.state.tokens = _tokens

    # Maximize CPU throughput for inference
    _cpu_count = os.cpu_count() or 4
    torch.set_num_threads(_cpu_count)
    torch.set_num_interop_threads(min(4, _cpu_count))
    print(f"[startup] PyTorch CPU threads: {_cpu_count}")

    model_path = os.environ.get("MODEL_PATH", "microsoft/VibeVoice-Realtime-0.5B")

    device = os.environ.get("MODEL_DEVICE", "cuda")

    service = StreamingTTSService(model_path=model_path, device=device)
    service.load()
    app.state.tts_service = service
    app.state.model_path = model_path
    app.state.device = device
    app.state.websocket_lock = asyncio.Lock()
    print("[startup] VibeVoice model ready.")

    khmer_service = KhmerTTSService(device="cpu")
    app.state.khmer_service = khmer_service
    threading.Thread(target=khmer_service.load, daemon=True).start()

    edge_service = EdgeTTSService()
    app.state.edge_service = edge_service
    print("[startup] Edge TTS ready (free, no API key needed).")

    el_key = os.environ.get("ELEVENLABS_API_KEY", "")
    el_service = ElevenLabsService(api_key=el_key)
    app.state.elevenlabs_service = el_service
    if el_service.available:
        print("[startup] ElevenLabs TTS ready.")
    else:
        print("[startup] ElevenLabs TTS: set ELEVENLABS_API_KEY to enable.")

    az_key    = os.environ.get("AZURE_TTS_KEY", "") or db.get_setting("azure_key", "")
    az_region = os.environ.get("AZURE_TTS_REGION", "") or db.get_setting("azure_region", "southeastasia") or "southeastasia"
    az_service = AzureTTSService(api_key=az_key, region=az_region)
    app.state.azure_service = az_service
    if az_service.available:
        print(f"[startup] Azure TTS ready (region={az_region}).")
    else:
        print("[startup] Azure TTS: set AZURE_TTS_KEY via Admin Panel → Settings or env var.")

    goog_key = os.environ.get("GOOGLE_TTS_KEY", "")
    goog_service = GoogleTTSService(api_key=goog_key)
    app.state.google_service = goog_service
    if goog_service.available:
        print("[startup] Google Cloud TTS ready.")
    else:
        print("[startup] Google TTS: set GOOGLE_TTS_KEY to enable.")


def streaming_tts(text: str, **kwargs) -> Iterator[np.ndarray]:
    service: StreamingTTSService = app.state.tts_service
    yield from service.stream(text, **kwargs)


@app.websocket("/stream")
async def websocket_stream(ws: WebSocket) -> None:
    await ws.accept()
    text = ws.query_params.get("text", "")
    print(f"Client connected, text={text!r}")
    cfg_param   = ws.query_params.get("cfg")
    steps_param = ws.query_params.get("steps")
    voice_param = ws.query_params.get("voice")

    try:
        cfg_scale = float(cfg_param) if cfg_param is not None else 1.5
    except ValueError:
        cfg_scale = 1.5
    if cfg_scale <= 0:
        cfg_scale = 1.5
    try:
        inference_steps = int(steps_param) if steps_param is not None else None
        if inference_steps is not None and inference_steps <= 0:
            inference_steps = None
    except ValueError:
        inference_steps = None

    service: StreamingTTSService = app.state.tts_service
    lock: asyncio.Lock = app.state.websocket_lock

    if lock.locked():
        busy_message = {
            "type": "log", "event": "backend_busy",
            "data": {"message": "Please wait for the other requests to complete."},
            "timestamp": get_timestamp(),
        }
        try:
            await ws.send_text(json.dumps(busy_message))
        except Exception:
            pass
        await ws.close(code=1013, reason="Service busy")
        return

    acquired = False
    try:
        await lock.acquire()
        acquired = True
        log_queue: "Queue[Dict[str, Any]]" = Queue()

        def enqueue_log(event: str, **data: Any) -> None:
            log_queue.put({"event": event, "data": data})

        async def flush_logs() -> None:
            while True:
                try:
                    entry = log_queue.get_nowait()
                except Empty:
                    break
                message = {"type": "log", "event": entry.get("event"),
                           "data": entry.get("data", {}), "timestamp": get_timestamp()}
                try:
                    await ws.send_text(json.dumps(message))
                except Exception:
                    break

        enqueue_log("backend_request_received", text_length=len(text or ""),
                    cfg_scale=cfg_scale, inference_steps=inference_steps, voice=voice_param)

        stop_signal = threading.Event()
        iterator = streaming_tts(text, cfg_scale=cfg_scale, inference_steps=inference_steps,
                                  voice_key=voice_param, log_callback=enqueue_log, stop_event=stop_signal)
        sentinel = object()
        first_ws_send_logged = False

        await flush_logs()
        try:
            while ws.client_state == WebSocketState.CONNECTED:
                await flush_logs()
                chunk = await asyncio.to_thread(next, iterator, sentinel)
                if chunk is sentinel:
                    break
                chunk = cast(np.ndarray, chunk)
                payload = service.chunk_to_pcm16(chunk)
                await ws.send_bytes(payload)
                if not first_ws_send_logged:
                    first_ws_send_logged = True
                    enqueue_log("backend_first_chunk_sent")
                await flush_logs()
        except WebSocketDisconnect:
            enqueue_log("client_disconnected")
            stop_signal.set()
        except Exception as e:
            traceback.print_exc()
            enqueue_log("backend_error", message=str(e))
            stop_signal.set()
        finally:
            stop_signal.set()
            enqueue_log("backend_stream_complete")
            await flush_logs()
            try:
                iterator_close = getattr(iterator, "close", None)
                if callable(iterator_close):
                    iterator_close()
            except Exception:
                pass
            while not log_queue.empty():
                try:
                    log_queue.get_nowait()
                except Empty:
                    break
            try:
                if ws.client_state == WebSocketState.CONNECTED:
                    await ws.close()
            except Exception as e:
                print(f"Error closing websocket: {e}")
    finally:
        if acquired:
            lock.release()


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/manifest.json")
def get_manifest():
    return FileResponse(BASE / "manifest.json", media_type="application/manifest+json")


@app.get("/sw.js")
def get_service_worker():
    return FileResponse(BASE / "sw.js", media_type="application/javascript", headers={"Service-Worker-Allowed": "/"})


@app.get("/favicon.ico")
def get_favicon():
    return FileResponse(BASE / "icons" / "favicon.png", media_type="image/png")


@app.get("/icons/{icon_name}")
def get_icon(icon_name: str):
    icon_path = BASE / "icons" / icon_name
    if icon_path.exists():
        return FileResponse(icon_path, media_type="image/png")
    return Response(status_code=404)



@app.get("/config")
def get_config():
    service: StreamingTTSService = app.state.tts_service
    khmer: KhmerTTSService       = app.state.khmer_service
    el: ElevenLabsService        = app.state.elevenlabs_service
    az: AzureTTSService          = app.state.azure_service
    goog: GoogleTTSService       = app.state.google_service
    db: Database                 = app.state.db

    voices = sorted(service.voice_presets.keys())
    clones = db.list_cloned_voices()
    cloned_voices = [{"id": v["voice_id"], "label": v["name"] + " (Clone)"} for v in clones]

    el_voices = el.list_voices() if el.available else ElevenLabsService.VOICES
    all_el_voices = el_voices + cloned_voices

    edge: EdgeTTSService         = app.state.edge_service

    # Determine MMS model label for honest UI display
    mms_repo_short = khmer.loaded_repo or KhmerTTSService.MODEL_REPO
    mms_label = f"🇰🇭 Khmer (MMS) ⚠️ Experimental"

    return {
        "voices":       voices,
        "default_voice": service.default_voice_key,
        "engines": [
            {"id": "vibevoice",  "label": "VibeVoice (Streaming)", "available": True, "device": service.device},
            {"id": "edge",       "label": "🇰🇭 Edge (Khmer Neural)", "available": edge.available},
            {"id": "azure",      "label": "☁️ Azure Neural",         "available": az.available},
            {"id": "khmer",      "label": mms_label,                 "available": khmer.loaded},
            {"id": "elevenlabs", "label": "🎙️ ElevenLabs",          "available": el.available},
            {"id": "google",     "label": "🔍 Google TTS",           "available": goog.available},
        ],
        "khmer_hd_available": _KHMER_HD_AVAILABLE,
        "khmer_is_experimental": True,
        "khmer_mms_repo": mms_repo_short,
        "khmer_voices":      KhmerTTSService.VOICE_STYLES,
        "edge_voices":       EdgeTTSService.VOICES,
        "edge_speeds":       EdgeTTSService.SPEEDS,
        "elevenlabs_voices": all_el_voices,
        "elevenlabs_models": ElevenLabsService.MODELS,
        "azure_voices":      AzureTTSService.VOICES,
        "azure_speeds":      AzureTTSService.SPEEDS,
        "google_voices":     GoogleTTSService.VOICES,
        "cloned_voices":     cloned_voices,
        "output_folder":     db.get_setting("output_folder", str(Path.home() / "VibeVoice-Exports")),
    }


@app.post("/khmer-synth")
async def khmer_synth(payload: dict, request: FARequest) -> Response:
    khmer: KhmerTTSService = app.state.khmer_service
    db: Database = app.state.db
    if not khmer.loaded:
        return Response(content=json.dumps({"error": "Khmer model is still loading, please wait a moment"}),
                        status_code=503, media_type="application/json")
    text = (payload.get("text") or "").strip()
    if not text:
        return Response(content=json.dumps({"error": "text is required"}), status_code=400, media_type="application/json")

    voice_style = (payload.get("voice_style") or "default").strip()
    if voice_style not in {s["id"] for s in KhmerTTSService.VOICE_STYLES}:
        voice_style = "default"
    try:
        pitch_adjust = float(payload.get("pitch_adjust") or 0.0)
        pitch_adjust = max(-6.0, min(6.0, pitch_adjust))
    except (TypeError, ValueError):
        pitch_adjust = 0.0
    try:
        speed_adjust = float(payload.get("speed_adjust") or 1.0)
        speed_adjust = max(0.5, min(2.0, speed_adjust))
    except (TypeError, ValueError):
        speed_adjust = 1.0

    hd_mode = bool(payload.get("hd_mode", False)) and _KHMER_HD_AVAILABLE

    try:
        waveform, out_sr = await asyncio.to_thread(
            khmer.synthesize, text, voice_style, pitch_adjust, speed_adjust, hd_mode
        )
        wav_bytes = _make_wav(waveform, out_sr)
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        model_label = khmer.loaded_repo or ("mms-tts-khm-finetuned" if "finetuned" in KhmerTTSService.MODEL_REPO else "mms-tts-khm")
        if hd_mode:
            model_label += "+enhance"
        db.log_usage(uid, "khmer", len(text), model_label, voice_style)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/elevenlabs-synth")
async def elevenlabs_synth(payload: dict, request: FARequest) -> Response:
    el: ElevenLabsService = app.state.elevenlabs_service
    db: Database = app.state.db
    if not el.available:
        return Response(content=json.dumps({"error": "ElevenLabs API key not configured."}),
                        status_code=503, media_type="application/json")
    text = (payload.get("text") or "").strip()
    if not text:
        return Response(content=json.dumps({"error": "text is required"}), status_code=400, media_type="application/json")

    voice_id = (payload.get("voice_id") or "21m00Tcm4TlvDq8ikWAM").strip()
    model_id = (payload.get("model_id") or "eleven_multilingual_v2").strip()
    if model_id not in {m["id"] for m in ElevenLabsService.MODELS}:
        model_id = "eleven_multilingual_v2"
    try:
        stability        = float(payload.get("stability")        or 0.5)
        similarity_boost = float(payload.get("similarity_boost") or 0.75)
        style            = float(payload.get("style")            or 0.0)
        speed            = float(payload.get("speed")            or 1.0)
    except (TypeError, ValueError):
        stability = 0.5; similarity_boost = 0.75; style = 0.0; speed = 1.0
    try:
        wav_bytes = await asyncio.to_thread(el.synthesize, text, voice_id, model_id, stability, similarity_boost, style, speed)
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        db.log_usage(uid, "elevenlabs", len(text), model_id, voice_id)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/edge-synth")
async def edge_synth(payload: dict, request: FARequest) -> Response:
    edge: EdgeTTSService = app.state.edge_service
    db: Database = app.state.db
    text = (payload.get("text") or "").strip()
    if not text:
        return Response(content=json.dumps({"error": "text is required"}), status_code=400, media_type="application/json")

    # Light normalization for neural engine — no Latin mangling
    text = normalize_text_neural(text)

    voice = (payload.get("voice") or "km-KH-PisethNeural").strip()
    rate  = (payload.get("rate")  or "+0%").strip()
    pitch = (payload.get("pitch") or "+0Hz").strip()

    try:
        wav_bytes = await asyncio.to_thread(edge.synthesize, text, voice, rate, pitch)
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        db.log_usage(uid, "edge", len(text), "Neural", voice)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/azure-synth")
async def azure_synth(payload: dict, request: FARequest) -> Response:
    az: AzureTTSService = app.state.azure_service
    db: Database = app.state.db
    if not az.available:
        return Response(content=json.dumps({"error": "Azure TTS not configured."}),
                        status_code=503, media_type="application/json")
    text = (payload.get("text") or "").strip()
    if not text:
        return Response(content=json.dumps({"error": "text is required"}), status_code=400, media_type="application/json")

    # Light normalization for neural engine — no Latin mangling
    if text and any('\u1780' <= c <= '\u17ff' for c in text):
        text = normalize_text_neural(text)

    valid_voices = {v["id"] for v in AzureTTSService.VOICES}
    voice = (payload.get("voice") or "km-KH-SreymomNeural").strip()
    if voice not in valid_voices:
        voice = "km-KH-SreymomNeural"
    valid_rates = {s["id"] for s in AzureTTSService.SPEEDS}
    rate = (payload.get("rate") or "medium").strip()
    if rate not in valid_rates:
        rate = "medium"
    pitch  = (payload.get("pitch")  or "0Hz").strip()
    volume = (payload.get("volume") or "default").strip()

    try:
        wav_bytes = await asyncio.to_thread(az.synthesize, text, voice, rate, pitch, volume)
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        db.log_usage(uid, "azure", len(text), "Neural", voice)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/google-synth")
async def google_synth(payload: dict, request: FARequest) -> Response:
    goog: GoogleTTSService = app.state.google_service
    db: Database = app.state.db
    if not goog.available:
        return Response(content=json.dumps({"error": "Google TTS not configured. Set GOOGLE_TTS_KEY env var."}),
                        status_code=503, media_type="application/json")
    text = (payload.get("text") or "").strip()
    if not text:
        return Response(content=json.dumps({"error": "text is required"}), status_code=400, media_type="application/json")

    valid_ids = {v["id"] for v in GoogleTTSService.VOICES}
    voice_id = (payload.get("voice_id") or "km-KH-Standard-A").strip()
    if voice_id not in valid_ids:
        voice_id = "km-KH-Standard-A"
    try:
        speaking_rate = float(payload.get("speaking_rate") or 1.0)
        pitch         = float(payload.get("pitch") or 0.0)
    except (TypeError, ValueError):
        speaking_rate = 1.0; pitch = 0.0

    try:
        wav_bytes = await asyncio.to_thread(goog.synthesize, text, voice_id, speaking_rate, pitch)
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        db.log_usage(uid, "google", len(text), "Standard", voice_id)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/elevenlabs-clone")
async def elevenlabs_clone(
    request: FARequest,
    name: str = Form(...),
    description: str = Form(""),
    audio_file: UploadFile = File(...),
) -> Response:
    el: ElevenLabsService = app.state.elevenlabs_service
    db: Database = app.state.db
    if not el.available:
        return Response(content=json.dumps({"error": "ElevenLabs API key not configured."}),
                        status_code=503, media_type="application/json")
    try:
        audio_bytes = await audio_file.read()
        voice_id = await asyncio.to_thread(el.clone_voice, name, description, audio_bytes, audio_file.filename or "audio.mp3")
        user = await optional_user(request)
        uid = user["user_id"] if user else 0
        db.add_cloned_voice(uid, name, voice_id, "elevenlabs")
        return Response(content=json.dumps({"voice_id": voice_id, "name": name}), media_type="application/json")
    except Exception as exc:
        traceback.print_exc()
        return Response(content=json.dumps({"error": str(exc)}), status_code=500, media_type="application/json")


@app.post("/save-audio")
async def save_audio(payload: dict) -> Response:
    db: Database = app.state.db
    wav_b64  = (payload.get("wav_b64") or "").strip()
    filename = (payload.get("filename") or "audio").strip()
    engine   = (payload.get("engine") or "unknown").strip()
    model    = (payload.get("model") or "").strip()

    if not wav_b64:
        return Response(content=json.dumps({"error": "wav_b64 is required"}), status_code=400, media_type="application/json")

    try:
        wav_bytes = base64.b64decode(wav_b64)
    except Exception:
        return Response(content=json.dumps({"error": "Invalid base64 data"}), status_code=400, media_type="application/json")

    output_folder = db.get_setting("output_folder", str(Path.home() / "VibeVoice-Exports"))
    category = f"{engine}_{model}".strip("_") if model else engine
    category = re.sub(r'[^\w\-]', '_', category)

    safe_name = re.sub(r'[/\\:*?"<>|]', '_', filename)[:80]
    if not safe_name:
        safe_name = "audio"

    out_dir = Path(output_folder) / category
    os.makedirs(out_dir, exist_ok=True)

    mp3_path = out_dir / f"{safe_name}.mp3"
    wav_path = out_dir / f"{safe_name}.wav"

    try:
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', 'pipe:0', '-f', 'mp3', '-q:a', '2', 'pipe:1'],
            input=wav_bytes, capture_output=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout:
            mp3_path.write_bytes(result.stdout)
            db.log_usage(0, engine, 0, model, "", str(mp3_path))
            return Response(content=json.dumps({
                "path": str(mp3_path),
                "format": "mp3",
                "size_kb": round(mp3_path.stat().st_size / 1024),
            }), media_type="application/json")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    wav_path.write_bytes(wav_bytes)
    db.log_usage(0, engine, 0, model, "", str(wav_path))
    return Response(content=json.dumps({
        "path": str(wav_path),
        "format": "wav",
        "size_kb": round(wav_path.stat().st_size / 1024),
        "note": "ffmpeg not found; saved as WAV. Install ffmpeg for MP3.",
    }), media_type="application/json")


@app.post("/download-audio")
async def download_audio_file(payload: dict) -> Response:
    """Convert WAV (base64) to MP3 via ffmpeg and return as a browser download."""
    wav_b64  = (payload.get("wav_b64")  or "").strip()
    filename = (payload.get("filename") or "vibevoice_audio").strip()
    filename = re.sub(r'[/\\:*?"<>|]', '_', filename)[:80] or "vibevoice_audio"
    if not wav_b64:
        return Response(content='{"error":"wav_b64 required"}', status_code=400, media_type="application/json")
    try:
        wav_bytes = base64.b64decode(wav_b64)
    except Exception:
        return Response(content='{"error":"Invalid base64"}', status_code=400, media_type="application/json")
    try:
        result = subprocess.run(
            ['ffmpeg', '-y', '-i', 'pipe:0', '-f', 'mp3', '-q:a', '2', 'pipe:1'],
            input=wav_bytes, capture_output=True, timeout=30,
        )
        if result.returncode == 0 and result.stdout:
            return Response(
                content=result.stdout,
                media_type="audio/mpeg",
                headers={"Content-Disposition": f'attachment; filename="{filename}.mp3"'},
            )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{filename}.wav"'},
    )


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------

@app.post("/auth/login")
async def auth_login(payload: dict) -> Response:
    db: Database = app.state.db
    username = (payload.get("username") or "").strip()
    password = (payload.get("password") or "")
    user = db.get_user_by_credentials(username, password)
    if not user:
        return Response(content=json.dumps({"error": "Invalid credentials"}), status_code=401, media_type="application/json")
    token = create_token(user["id"], user["username"], user["role"])
    return Response(content=json.dumps({
        "token": token,
        "username": user["username"],
        "role": user["role"],
    }), media_type="application/json")


@app.post("/auth/logout")
async def auth_logout(request: FARequest) -> Response:
    token = _extract_token(request)
    if token:
        _tokens.pop(token, None)
    return Response(content=json.dumps({"ok": True}), media_type="application/json")


@app.get("/auth/me")
async def auth_me(user: dict = Depends(get_current_user)) -> Response:
    db: Database = app.state.db
    full = db.get_user_by_id(user["user_id"])
    if not full:
        return Response(content=json.dumps({"error": "User not found"}), status_code=404, media_type="application/json")
    full.pop("password_hash", None)
    return Response(content=json.dumps(full), media_type="application/json")


# ---------------------------------------------------------------------------
# Settings endpoints
# ---------------------------------------------------------------------------

@app.get("/settings")
async def get_settings(_user: dict = Depends(get_current_user)) -> Response:
    db: Database = app.state.db
    return Response(content=json.dumps(db.list_settings()), media_type="application/json")


@app.post("/settings")
async def post_settings(payload: dict, _user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db

    if "output_folder" in payload:
        folder = str(payload["output_folder"]).strip()
        if folder:
            db.set_setting("output_folder", folder)

    if "azure_key" in payload:
        az_key = str(payload["azure_key"]).strip()
        if az_key:
            db.set_setting("azure_key", az_key)
            app.state.azure_service.api_key = az_key
            print(f"[settings] Azure TTS key updated via admin panel.")

    if "azure_region" in payload:
        az_region = str(payload["azure_region"]).strip() or "southeastasia"
        db.set_setting("azure_region", az_region)
        app.state.azure_service.region = az_region

    return Response(content=json.dumps({"ok": True, "settings": db.list_settings()}), media_type="application/json")


# ---------------------------------------------------------------------------
# Admin endpoints
# ---------------------------------------------------------------------------

@app.get("/admin/users")
async def admin_list_users(_user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    return Response(content=json.dumps(db.list_users()), media_type="application/json")


@app.post("/admin/users")
async def admin_create_user(payload: dict, _user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    username = (payload.get("username") or "").strip()
    password = (payload.get("password") or "").strip()
    role     = (payload.get("role") or "user").strip()
    if not username or not password:
        return Response(content=json.dumps({"error": "username and password required"}), status_code=400, media_type="application/json")
    try:
        new_id = db.create_user(username, password, role,
                                quota_khmer=int(payload.get("quota_khmer", 100000)),
                                quota_azure=int(payload.get("quota_azure", 50000)),
                                quota_google=int(payload.get("quota_google", 200000)),
                                quota_elevenlabs=int(payload.get("quota_elevenlabs", 10000)),
                                quota_vibevoice=int(payload.get("quota_vibevoice", -1)))
        return Response(content=json.dumps({"id": new_id, "username": username}), media_type="application/json")
    except Exception as exc:
        return Response(content=json.dumps({"error": str(exc)}), status_code=400, media_type="application/json")


@app.put("/admin/users/{user_id}")
async def admin_update_user(user_id: int, payload: dict, _user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    db.update_user(user_id, **payload)
    return Response(content=json.dumps({"ok": True}), media_type="application/json")


@app.delete("/admin/users/{user_id}")
async def admin_deactivate_user(user_id: int, _user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    db.deactivate_user(user_id)
    return Response(content=json.dumps({"ok": True}), media_type="application/json")


@app.get("/admin/usage")
async def admin_usage(request: FARequest, user: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    engine  = request.query_params.get("engine", "")
    uid_str = request.query_params.get("user_id", "0")
    limit   = int(request.query_params.get("limit", "100"))
    try:
        uid = int(uid_str)
    except ValueError:
        uid = 0
    rows = db.list_usage(engine=engine, user_id=uid, limit=min(limit, 1000))
    return Response(content=json.dumps(rows), media_type="application/json")


@app.get("/admin/clones")
async def admin_clones(_adm: dict = Depends(require_admin)) -> Response:
    db: Database = app.state.db
    return Response(content=json.dumps(db.list_cloned_voices()), media_type="application/json")
