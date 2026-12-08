"""PTT용 로컬 RAG: Chroma + Hugging Face Phi-4-mini-instruct.

기존 ptt_llm_hf.py의 ``from retriever_hf import RagChat`` 인터페이스와 호환됩니다.
Ollama 및 클라우드 LLM API가 필요하지 않습니다.
"""

import os
import re
from pathlib import Path

import torch
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

load_dotenv()

HF_MODEL_ID = os.getenv("HF_MODEL_ID", "microsoft/Phi-4-mini-instruct")
EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_NEW_TOKENS = 384
MAX_INPUT_TOKENS = 3072
MAX_HISTORY_TURNS = 3  # user + assistant 1쌍이 한 턴
RAG_TOP_K = 3
RAG_DEBUG = os.getenv("RAG_DEBUG", "1") == "1"
# Chroma 거리: 작을수록 유사함. DB 거리 척도에 맞춰 실험 후 지정할 것.
# 기본값 None은 필터를 비활성화하며, 검색 문서의 관련성을 보장하지 않습니다.
RAG_MAX_DISTANCE = (
    float(os.environ["RAG_MAX_DISTANCE"])
    if os.getenv("RAG_MAX_DISTANCE")
    else None
)


def locate_chroma() -> Path:
    """실행 위치와 관계없이 기존 chroma_store를 찾는다."""
    specified = os.getenv("CHROMA_DIR")
    if specified:
        path = Path(specified).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"CHROMA_DIR이 존재하지 않습니다: {path}")
        return path

    here = Path(__file__).resolve().parent
    for path in (
        here / "chroma_store",
        here.parent / "chroma_store",
        Path.cwd() / "chroma_store",
    ):
        if path.is_dir():
            return path.resolve()
    raise FileNotFoundError("chroma_store를 찾지 못했습니다. CHROMA_DIR 환경변수를 지정하세요.")


class LocalLLM:
    """Phi-4 Mini를 한 번 적재하고 Transformers로 직접 생성한다."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            HF_MODEL_ID, trust_remote_code=False
        )
        if torch.cuda.is_available():
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                HF_MODEL_ID,
                trust_remote_code=False,
                quantization_config=quantization,
                device_map={"": 0},
                dtype=torch.float16,
                attn_implementation="eager",
            )
            mode = "CUDA / NF4 4비트"
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                HF_MODEL_ID,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            mode = "CPU / FP32"

        self.model.eval()
        print(f"LLM: {HF_MODEL_ID}, {mode}")

    def token_count(self, messages: list[dict[str, str]]) -> int:
        """실제 chat_template 기준 입력 토큰 수 계산."""
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        return len(encoded)

    def generate(self, messages: list[dict[str, str]]) -> str:
        tokens = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        input_length = tokens["input_ids"].shape[-1]
        if input_length > MAX_INPUT_TOKENS:
            raise ValueError(f"입력 길이 {input_length} > {MAX_INPUT_TOKENS} 토큰")

        tokens = tokens.to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(
                **tokens,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=1.12,
                no_repeat_ngram_size=5,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        result = self.tokenizer.decode(
            output[0][input_length:], skip_special_tokens=True
        ).strip()
        if output.shape[-1] - input_length >= MAX_NEW_TOKENS and RAG_DEBUG:
            print("[LLM] 최대 생성 토큰에 도달했습니다. 답변이 잘렸을 수 있습니다.")
        return result


class RagChat:
    """문서 검색과 답변. 대화 기록은 오래된 턴부터 제거한다."""

    def __init__(self):
        chroma_dir = locate_chroma()
        embedding = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_ID,
            model_kwargs={"device": "cpu"},
        )
        self.vectorstore = Chroma(
            persist_directory=str(chroma_dir),
            embedding_function=embedding,
        )
        count = self.vectorstore._collection.count()
        print(f"Chroma: {chroma_dir} ({count} documents)")
        if count == 0:
            raise RuntimeError("Chroma DB가 비어 있습니다.")

        self.llm = LocalLLM()
        self.history: list[dict[str, str]] = []

    @staticmethod
    def _needs_rewrite(question: str) -> bool:
        """문맥 의존 표현이 있을 때만 검색어 재구성."""
        return bool(re.search(
            r"그중|그 중|그것|그런|그 경우|그 정책|그 방법|그 내용|그걸|"
            r"이것|이런|앞서|앞에서|위에서|방금|해당|그러면|그렇다면|"
            r"거기|이전 질문",
            question,
        ))

    @staticmethod
    def _is_greeting(question: str) -> bool:
        normalized = re.sub(r"[\s.!?~]+", "", question)
        return normalized in {
            "안녕", "안녕하세요", "반갑습니다", "안녕하세요반갑습니다",
            "감사합니다", "고마워요", "고마워",
        }

    def _trimmed_messages(self, system_text: str, question: str):
        """입력 토큰 한도를 초과하면 오래된 질문/답변 1쌍씩 실제 삭제."""
        while True:
            messages = [
                {"role": "system", "content": system_text},
                *self.history,
                {"role": "user", "content": question},
            ]
            tokens = self.llm.token_count(messages)
            if tokens <= MAX_INPUT_TOKENS:
                return messages
            if len(self.history) >= 2:
                del self.history[:2]
                if RAG_DEBUG:
                    print(f"[RAG] 입력 {tokens} 토큰 초과: 오래된 대화 1턴 삭제")
                continue
            # 시스템 지시문 + 최신 질문만으로 제한을 초과한다면 문서를 줄여야 함
            return None

    def _rewrite_question(self, question: str) -> str:
        if not self.history or not self._needs_rewrite(question):
            return question
        prompt = self._trimmed_messages(
            "마지막 질문에 포함된 지시어를 이전 대화의 명사로 치환하여 "
            "검색용 독립 질문 한 문장으로 작성하라. "
            "답변하거나 부연하지 말고 질문만 출력하라.",
            question,
        )
        if prompt is None:
            return question
        rewritten = self.llm.generate(prompt).strip()
        candidate = rewritten.splitlines()[0].strip() if rewritten else ""
        # 형식이 어긋나면 원본 질의를 보존한다.
        if (
            not candidate
            or len(candidate) > 150
            or any(s in candidate for s in ("제공할 수", "알려드리", "도와드리"))
        ):
            if RAG_DEBUG:
                print("[RAG] 질문 재구성 결과가 부적절하여 원문을 사용합니다.")
            return question
        return candidate

    def _answer_messages(self, question: str, docs):
        """대화부터 제거하고, 그래도 길면 문서 인용량을 단계적으로 축소."""
        excerpt_chars = 900
        active_docs = list(docs)
        while True:
            context = "\n\n".join(
                f"[문서 {i}] 출처: {doc.metadata.get('source', '알 수 없음')}\n"
                f"{doc.page_content[:excerpt_chars]}"
                for i, doc in enumerate(active_docs, start=1)
            )
            system = (
                "너는 한국어 문서 기반 RAG 도우미다. 아래 검색 결과가 답변의 유일한 근거다. "
                "검색 문서에서 질문의 답을 찾을 수 없다면 '제공된 문서로는 알 수 없습니다.'라고 답하라. "
                "문서에 없는 구체적 사실을 만들어내지 말고, 같은 문장을 반복하지 말라. "
                "최대 세 문장으로 간결하게 답하라.\n\n"
                f"검색 결과:\n{context}"
            )
            messages = self._trimmed_messages(system, question)
            if messages is not None:
                return messages

            if excerpt_chars > 150:
                excerpt_chars = max(150, excerpt_chars // 2)
                if RAG_DEBUG:
                    print(f"[RAG] 문서 인용량 축소: 각 문서 최대 {excerpt_chars}자")
            elif len(active_docs) > 1:
                active_docs.pop()
                if RAG_DEBUG:
                    print("[RAG] 토큰 예산 초과: 최하위 검색 문서 1개 제외")
            else:
                raise ValueError(
                    "최신 질문과 최소 문서 1개만으로 입력 토큰 한도를 초과합니다. "
                    "MAX_INPUT_TOKENS 또는 질문 길이를 확인하세요."
                )

    def ask(self, question: str) -> str:
        question = question.strip()
        if not question:
            return "질문을 인식하지 못했습니다."
        if self._is_greeting(question):
            return "안녕하세요. 문서에 관한 질문을 해주세요."

        search_query = self._rewrite_question(question)
        results = self.vectorstore.similarity_search_with_score(
            search_query, k=RAG_TOP_K
        )
        if RAG_DEBUG:
            print(f"[RAG] 검색어: {search_query}")
            print(f"[RAG] 검색 후보: {len(results)}개 (거리 작을수록 가까움)")
            for index, (doc, distance) in enumerate(results, start=1):
                print(
                    f"  {index}. 거리={distance:.4f} "
                    f"{doc.metadata.get('source', '출처 없음')}: "
                    f"{doc.page_content[:120]!r}"
                )

        # 임곗값이 지정된 경우에만 검색 거리로 후보 필터링
        if RAG_MAX_DISTANCE is not None:
            results = [
                (doc, distance)
                for doc, distance in results
                if distance <= RAG_MAX_DISTANCE
            ]
            if RAG_DEBUG:
                print(f"[RAG] 거리 필터 통과: {len(results)}개")

        docs = [doc for doc, _ in results]
        if not docs:
            answer = "관련 문서를 찾지 못해 제공된 자료만으로 답할 수 없습니다."
        else:
            answer = self.llm.generate(self._answer_messages(question, docs))
            if not answer:
                answer = "제공된 문서로는 답변을 생성하지 못했습니다."

        self.history.extend([
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ])
        # 토큰 한도에 도달하기 전에도 최근 N턴만 유지
        while len(self.history) > MAX_HISTORY_TURNS * 2:
            del self.history[:2]
            if RAG_DEBUG:
                print("[RAG] 보관 턴 수 제한: 오래된 대화 1턴 삭제")
        return answer
