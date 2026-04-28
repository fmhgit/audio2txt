import os
import sys
import time
import logging
import argparse
from pathlib import Path

import yaml

from asr_engine import ASREngine, ASRResult
from llm_corrector import LLMCorrector

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("faudio2txt")

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a",
    ".aac", ".wma", ".opus", ".silk", ".amr",
}

OUTPUT_FORMATS = ("plain", "timestamp", "srt", "vtt")

FORMAT_SUFFIX = {
    "plain": ".txt",
    "timestamp": ".ts.txt",
    "srt": ".srt",
    "vtt": ".vtt",
}


def load_config(config_path: str) -> dict:
    path = Path(config_path)
    if not path.is_file():
        logger.error(f"配置文件不存在: {config_path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_audio_files(input_path: str) -> list[str]:
    path = Path(input_path)
    if path.is_file():
        if path.suffix.lower() in AUDIO_EXTENSIONS:
            return [str(path)]
        else:
            logger.error(f"不支持的音频格式: {path.suffix}")
            sys.exit(1)

    if path.is_dir():
        files = []
        for ext in AUDIO_EXTENSIONS:
            files.extend(str(p) for p in path.rglob(f"*{ext}"))
        files.sort()
        if not files:
            logger.error(f"目录中未找到音频文件: {input_path}")
            sys.exit(1)
        return files

    logger.error(f"路径不存在: {input_path}")
    sys.exit(1)


def process_one(
    audio_path: str,
    asr: ASREngine,
    corrector: LLMCorrector,
    output_config: dict,
    output_format: str,
) -> bool:
    logger.info(f"{'='*60}")
    logger.info(f"处理文件: {audio_path}")

    try:
        t0 = time.time()
        asr_result = asr.transcribe(audio_path)
        asr_time = time.time() - t0
        logger.info(f"语音识别耗时: {asr_time:.1f}秒")
    except TimeoutError as e:
        logger.error(f"语音识别超时: {e}")
        return False
    except Exception as e:
        logger.error(f"语音识别失败: {e}")
        return False

    audio_stem = Path(audio_path).stem
    output_dir = Path(audio_path).parent

    if output_config.get("save_raw", True):
        raw_suffix = output_config.get("raw_suffix", ".raw.txt")
        raw_path = output_dir / f"{audio_stem}{raw_suffix}"
        raw_path.write_text(asr_result.format(output_format), encoding="utf-8")
        logger.info(f"原始文字已保存: {raw_path}")

    corrected_result = asr_result
    llm_time = 0.0
    if corrector is not None:
        try:
            t0 = time.time()
            corrected_result = corrector.correct_result(asr_result)
            llm_time = time.time() - t0
            logger.info(f"文字矫正耗时: {llm_time:.1f}秒")
        except Exception as e:
            logger.error(f"文字矫正失败: {e}, 将使用原始识别结果")

    if output_config.get("save_corrected", True):
        corrected_suffix = output_config.get("corrected_suffix", ".corrected.txt")
        if output_format in ("srt", "vtt"):
            ext = FORMAT_SUFFIX.get(output_format, ".txt")
            corrected_suffix = f".corrected{ext}"
        corrected_path = output_dir / f"{audio_stem}{corrected_suffix}"
        corrected_path.write_text(corrected_result.format(output_format), encoding="utf-8")
        logger.info(f"矫正文字已保存: {corrected_path}")

    logger.info(f"处理完成: {audio_path} (ASR: {asr_time:.1f}s, LLM: {llm_time:.1f}s)")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="faudio2txt - 语音转文字工具 (ASR + LLM矫正)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py meeting.wav
  python main.py ./recordings/ -c my_config.yaml
  python main.py call.mp3 --no-correct
  python main.py audio.flac --format timestamp
  python main.py audio.flac --format srt --asr-mode local
  python main.py audio.flac --asr-model iic/FunASR1.5 --llm-model deepseek-chat
        """,
    )
    parser.add_argument("input", help="音频文件或目录路径")
    parser.add_argument("-c", "--config", default="config.yaml", help="配置文件路径 (默认: config.yaml)")
    parser.add_argument("--no-correct", action="store_true", help="跳过LLM矫正, 仅输出ASR原始结果")
    parser.add_argument(
        "--format", "-f",
        choices=OUTPUT_FORMATS,
        help="输出格式: plain(纯文本), timestamp(带时间戳), srt(字幕), vtt(WebVTT字幕)",
    )
    parser.add_argument("--asr-mode", choices=("remote", "local"), help="ASR模式: remote(魔搭API) 或 local(本地GPU)")
    parser.add_argument("--asr-model", help="覆盖ASR模型名称")
    parser.add_argument("--asr-api-key", help="ModelScope API Token (远程模式)")
    parser.add_argument("--llm-model", help="覆盖LLM模型名称")
    parser.add_argument("--llm-base-url", help="覆盖LLM API地址")
    parser.add_argument("--device", help="覆盖推理设备 (cuda/cpu, 仅本地模式)")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细日志输出")

    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config = load_config(args.config)

    asr_mode = args.asr_mode or config.get("asr", {}).get("mode", "local")
    if asr_mode == "local":
        asr_config = config.get("asr", {})
        asr_config["mode"] = "local"
    else:
        asr_config = config.get("asr_remote", config.get("asr", {}))
        asr_config["mode"] = "remote"

    if args.asr_model:
        asr_config["model"] = args.asr_model
    if args.asr_api_key:
        asr_config["api_key"] = args.asr_api_key
    if args.device and asr_mode == "local":
        asr_config["device"] = args.device

    llm_config = config.get("llm", {})
    if args.llm_model:
        llm_config["model"] = args.llm_model
    if args.llm_base_url:
        llm_config["base_url"] = args.llm_base_url

    output_config = config.get("output", {})
    output_format = args.format or output_config.get("format", "plain")

    audio_files = find_audio_files(args.input)
    logger.info(f"找到 {len(audio_files)} 个音频文件")
    logger.info(f"ASR模式: {asr_mode}, 输出格式: {output_format}")

    correction_config = config.get("correction", {})

    asr = ASREngine(asr_config)
    corrector = LLMCorrector(llm_config, correction_config) if not args.no_correct else None

    success_count = 0
    fail_count = 0

    for audio_path in audio_files:
        try:
            if process_one(audio_path, asr, corrector, output_config, output_format):
                success_count += 1
            else:
                fail_count += 1
        except KeyboardInterrupt:
            logger.info("用户中断, 正在退出...")
            break
        except Exception as e:
            logger.error(f"处理异常: {audio_path} - {e}")
            fail_count += 1

    asr.unload()

    logger.info(f"{'='*60}")
    logger.info(f"全部完成: 成功 {success_count}, 失败 {fail_count}")


if __name__ == "__main__":
    main()
