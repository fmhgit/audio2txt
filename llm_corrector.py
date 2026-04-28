import time
import logging
from typing import Optional

import httpx
from openai import OpenAI

from asr_engine import ASRResult

logger = logging.getLogger("faudio2txt.llm")


class LLMCorrector:
    def __init__(self, llm_config: dict, correction_config: dict):
        self.llm_config = llm_config
        self.correction_config = correction_config
        self.timeout = llm_config.get("timeout", 120)
        self.max_retries = llm_config.get("retry", {}).get("max_retries", 3)
        self.backoff_base = llm_config.get("retry", {}).get("backoff_base", 2)
        self.backoff_max = llm_config.get("retry", {}).get("backoff_max", 30)
        self.chunk_size = correction_config.get("chunk_size", 2000)
        self.chunk_overlap = correction_config.get("chunk_overlap", 200)
        self.prompt_template = correction_config.get("prompt_template", "")
        self._client: Optional[OpenAI] = None

    def _get_client(self) -> OpenAI:
        if self._client is not None:
            return self._client

        base_url = self.llm_config.get("base_url", "http://localhost:11434/v1")
        api_key = self.llm_config.get("api_key", "ollama")

        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=httpx.Timeout(self.timeout, connect=30.0),
        )
        logger.info(f"LLM客户端已初始化: {base_url}")
        return self._client

    def correct_result(self, asr_result: ASRResult) -> ASRResult:
        if not asr_result.text.strip():
            logger.warning("输入文字为空, 跳过矫正")
            return asr_result

        corrected_text = self.correct(asr_result.text)

        if asr_result.sentences:
            corrected_sentences = self._align_sentences(
                asr_result.sentences, corrected_text
            )
        else:
            corrected_sentences = []

        return ASRResult(text=corrected_text, sentences=corrected_sentences)

    def correct(self, text: str) -> str:
        if not text.strip():
            logger.warning("输入文字为空, 跳过矫正")
            return text

        chunks = self._split_chunks(text)
        logger.info(f"文字分片: {len(chunks)} 个片段 (每片约{self.chunk_size}字)")

        corrected_parts = []
        for i, chunk in enumerate(chunks):
            logger.info(f"矫正片段 {i + 1}/{len(chunks)}...")
            corrected = self._correct_chunk_with_retry(chunk)
            corrected_parts.append(corrected)

        result = "".join(corrected_parts)
        logger.info(f"矫正完成, 文字长度: {len(result)}")
        return result

    def _align_sentences(
        self, original_sentences: list[dict], corrected_text: str
    ) -> list[dict]:
        if not original_sentences:
            return []
        
        aligned = []
        n = len(original_sentences)
        
        # 将 corrected_text 分割成 n 个句子，保持标点完整性
        # 分割优先级：句末标点 > 逗号 > 空格 > 均分
        sentences = self._smart_split_text(corrected_text, n)
        
        for i, sent in enumerate(original_sentences):
            if i < len(sentences):
                chunk_text = sentences[i]
            else:
                # 若分割结果少于预期，剩余文本给最后一句
                chunk_text = ""
            
            if chunk_text:
                aligned.append({
                    "start": sent.get("start", 0),
                    "end": sent.get("end", 0),
                    "text": chunk_text,
                })
        
        return aligned
    
    def _smart_split_text(self, text: str, n: int) -> list[str]:
        if n <= 0:
            return [text]
        if n == 1:
            return [text.strip()]
        
        sentences = []
        remaining = text.strip()
        
        # 优先按句末标点分割
        end_puncts = "。！？；"
        avg_len = max(1, len(remaining) // n)
        
        for i in range(n - 1):
            if not remaining:
                sentences.append("")
                continue
            
            # 在目标位置前后50%的范围内寻找最佳分割点
            target_pos = avg_len
            start_search = max(0, target_pos - avg_len // 2)
            end_search = min(len(remaining), target_pos + avg_len // 2)
            
            best_pos = -1
            
            # 1. 找句末标点
            for pos in range(start_search, end_search):
                if remaining[pos] in end_puncts:
                    best_pos = pos + 1  # 包含标点
                    break
            
            # 2. 没找到句末标点，找逗号
            if best_pos == -1:
                for pos in range(start_search, end_search):
                    if remaining[pos] in "，、":
                        best_pos = pos + 1
                        break
            
            # 3. 没找到逗号，找换行
            if best_pos == -1:
                for pos in range(start_search, end_search):
                    if remaining[pos] == "\n":
                        best_pos = pos + 1
                        break
            
            # 4. 还没找到，找空格
            if best_pos == -1:
                for pos in range(start_search, end_search):
                    if remaining[pos].isspace():
                        best_pos = pos + 1
                        break
            
            # 5. 实在找不到，在目标位置附近切分
            if best_pos == -1:
                best_pos = target_pos
            
            sentences.append(remaining[:best_pos].strip())
            remaining = remaining[best_pos:].strip()
        
        sentences.append(remaining)
        return sentences

    def _correct_chunk_with_retry(self, chunk: str) -> str:
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._call_llm(chunk)
            except Exception as e:
                if attempt < self.max_retries:
                    wait = min(self.backoff_base ** attempt, self.backoff_max)
                    logger.warning(
                        f"LLM请求失败 (第{attempt}次): {e}, "
                        f"{wait}秒后重试..."
                    )
                    time.sleep(wait)
                else:
                    logger.error(f"LLM请求最终失败 (已重试{self.max_retries}次): {e}")

        logger.warning("LLM矫正失败, 返回原文片段")
        return chunk

    def _call_llm(self, chunk: str) -> str:
        client = self._get_client()
        prompt = self.prompt_template.format(text=chunk)

        model = self.llm_config.get("model", "qwen2.5:14b")
        temperature = self.llm_config.get("temperature", 0.3)
        max_tokens = self.llm_config.get("max_tokens", 8192)

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

        content = response.choices[0].message.content
        if content is None:
            raise RuntimeError("LLM返回空内容")

        return content.strip()

    def _split_chunks(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:])
                break

            split_pos = self._find_split_point(text, end)
            chunks.append(text[start:split_pos])
            next_start = split_pos - self.chunk_overlap if self.chunk_overlap > 0 else split_pos
            if next_start <= start:
                next_start = split_pos
            start = next_start

        return chunks

    @staticmethod
    def _find_split_point(text: str, pos: int) -> int:
        search_range = min(200, pos)
        for i in range(pos, max(pos - search_range, 0), -1):
            if text[i] in "\n。！？；，、":
                return i + 1
        return pos
