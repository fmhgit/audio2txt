import os
import logging
import threading
from pathlib import Path
from typing import Optional

logger = logging.getLogger("faudio2txt.asr")


class ASRResult:
    def __init__(self, text: str, sentences: list[dict] = None):
        self.text = text
        self.sentences = sentences or []

    def to_plain(self) -> str:
        return self.text

    def to_timestamped(self) -> str:
        if not self.sentences:
            return self.text
        lines = []
        for s in self.sentences:
            start = s.get("start", 0)
            end = s.get("end", 0)
            text = s.get("text", "")
            start_fmt = _format_time(start)
            end_fmt = _format_time(end)
            lines.append(f"[{start_fmt} -> {end_fmt}] {text}")
        return "\n".join(lines)

    def to_srt(self) -> str:
        if not self.sentences:
            return f"1\n00:00:00,000 --> 00:00:00,000\n{self.text}\n"
        lines = []
        for i, s in enumerate(self.sentences, 1):
            start = _format_srt_time(s.get("start", 0))
            end = _format_srt_time(s.get("end", 0))
            text = s.get("text", "")
            lines.append(f"{i}\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def to_vtt(self) -> str:
        if not self.sentences:
            return f"WEBVTT\n\n00:00:00.000 --> 00:00:00.000\n{self.text}\n"
        lines = ["WEBVTT\n"]
        for s in self.sentences:
            start = _format_vtt_time(s.get("start", 0))
            end = _format_vtt_time(s.get("end", 0))
            text = s.get("text", "")
            lines.append(f"\n{start} --> {end}\n{text}\n")
        return "\n".join(lines)

    def format(self, fmt: str) -> str:
        fmt_map = {
            "plain": self.to_plain,
            "timestamp": self.to_timestamped,
            "srt": self.to_srt,
            "vtt": self.to_vtt,
        }
        formatter = fmt_map.get(fmt, self.to_plain)
        return formatter()


def _format_time(ms: int) -> str:
    s = ms / 1000
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    return f"{h:02d}:{m:02d}:{sec:06.3f}"


def _format_srt_time(ms: int) -> str:
    s = ms / 1000
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    millis = int(ms % 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{millis:03d}"


def _format_vtt_time(ms: int) -> str:
    s = ms / 1000
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = int(s % 60)
    millis = int(ms % 1000)
    return f"{h:02d}:{m:02d}:{sec:02d}.{millis:03d}"


class ASREngine:
    def __init__(self, config: dict):
        self.config = config
        self.mode = config.get("mode", "remote")
        self.timeout = config.get("timeout", 600)

        if self.mode == "remote":
            self.api_key = config.get("api_key", "")
            self.model = config.get("model", "iic/FunASR1.5")
            self._pipeline = None
        else:
            self.device = config.get("device", "cuda")
            self.model_name = config.get("model", "paraformer-zh")
            self.vad_model = config.get("vad_model", "fsmn-vad")
            self.punc_model = config.get("punc_model", "ct-punc")
            self.ncnn = config.get("ncnn", False)
            self.hotwords = config.get("hotwords", "")
            self._model = None

    def transcribe(self, audio_path: str) -> ASRResult:
        audio_path = str(Path(audio_path).resolve())
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        logger.info(f"开始识别 ({self.mode}模式): {audio_path}")

        if self.mode == "remote":
            return self._transcribe_remote(audio_path)
        else:
            return self._transcribe_local(audio_path)

    def _transcribe_remote(self, audio_path: str) -> ASRResult:
        from modelscope.pipelines import pipeline
        from modelscope.utils.constant import Tasks

        if self._pipeline is None:
            if not self.api_key:
                raise ValueError("远程ASR模式需要设置 api_key (ModelScope Token)")
            logger.info(f"初始化远程ASR流水线: {self.model}")
            self._pipeline = pipeline(
                task=Tasks.auto_speech_recognition,
                model=self.model,
                api_key=self.api_key,
            )
            logger.info("远程ASR流水线就绪")

        result = self._run_with_timeout(self._pipeline, audio_path)

        if isinstance(result, dict):
            text = result.get("text", "")
            sentences = result.get("sentences", result.get("sentence_info", []))
            if isinstance(text, list):
                text = "\n".join(str(t) for t in text)
            return ASRResult(text=text, sentences=sentences)

        if isinstance(result, str):
            return ASRResult(text=result)

        return ASRResult(text=str(result))

    def _transcribe_local(self, audio_path: str) -> ASRResult:
        from funasr import AutoModel

        model = self._load_local_model()
        result = self._run_local_with_timeout(model, audio_path)

        if not result:
            raise RuntimeError("语音识别未返回结果")

        text = result.get("text", "")
        if isinstance(text, list):
            text = "\n".join(text)

        sentences = []
        sentence_info = result.get("sentence_info", [])
        if sentence_info:
            sentences = []
            for s in sentence_info:
                sentences.append({
                    "start": s.get("start", 0),
                    "end": s.get("end", 0),
                    "text": s.get("text", ""),
                })

        logger.info(f"识别完成, 文字长度: {len(text)}")
        return ASRResult(text=text, sentences=sentences)

    def _load_local_model(self):
        if self._model is not None:
            return self._model

        logger.info(f"加载本地ASR模型: {self.model_name} (设备: {self.device})")
        kwargs = {
            "model": self.model_name,
            "device": self.device,
        }
        if self.vad_model:
            kwargs["vad_model"] = self.vad_model
        if self.punc_model:
            kwargs["punc_model"] = self.punc_model
        if self.ncnn:
            kwargs["ncnn"] = True
        if self.hotwords and os.path.isfile(self.hotwords):
            kwargs["hotword"] = self.hotwords

        from funasr import AutoModel
        self._model = AutoModel(**kwargs)
        logger.info("本地ASR模型加载完成")
        return self._model

    def _run_with_timeout(self, pipeline_obj, audio_path: str):
        result_holder = [None]
        error_holder = [None]

        def _worker():
            try:
                res = pipeline_obj(audio_path)
                result_holder[0] = res
            except Exception as e:
                error_holder[0] = e

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(timeout=self.timeout)

        if worker.is_alive():
            logger.error(f"ASR识别超时 ({self.timeout}s)")
            raise TimeoutError(f"语音识别超时 ({self.timeout}秒)")

        if error_holder[0] is not None:
            raise error_holder[0]

        return result_holder[0]

    def _run_local_with_timeout(self, model, audio_path: str) -> dict:
        result_holder = [None]
        error_holder = [None]

        def _worker():
            try:
                res = model.generate(input=audio_path, batch_size_s=300)
                if res and len(res) > 0:
                    result_holder[0] = res[0]
            except Exception as e:
                error_holder[0] = e

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(timeout=self.timeout)

        if worker.is_alive():
            logger.error(f"ASR识别超时 ({self.timeout}s)")
            raise TimeoutError(f"语音识别超时 ({self.timeout}秒)")

        if error_holder[0] is not None:
            raise error_holder[0]

        return result_holder[0] or {}

    def unload(self):
        if self.mode == "local" and self._model is not None:
            del self._model
            self._model = None
            logger.info("本地ASR模型已卸载, 释放显存")
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
