# AI Agent with LLM

<Do it! LLM을 활용한 AI 에이전트 개발 입문>을 실습하며 Gemini와 Streamlit으로 챗봇을 만들었습니다.  
실습을 확장해 마이크로 받은 질문을 faster-whisper로 전사하고, Chroma에서 관련 문서를 찾아 Ollama 모델로 답변하는 음성 문서 질의(STT → RAG)를 구현했습니다.

1. 기본 챗봇 — Gemini API 호출, 대화 이력 관리, Streamlit UI
2. 요약과 도구 호출 — PDF·음성 요약, 시각·주가 조회, 웹 검색
3. LangChain과 RAG — 대화 이력을 반영한 검색 질문 재작성, Chroma 문서 검색
4. 로컬 음성 질의 — Ollama 로컬 채팅, 마이크 입력을 STT로 전사해 RAG와 연결

![Jarvis 로컬 RAG 실행 화면 — 서울도시기본계획 검색 결과와 답변](docs/local-rag.png)

## 실행 방법

Windows PowerShell과 Python 3.12 기준입니다. 아래 명령은 같은 PowerShell 창에서 실행합니다.

```powershell
git clone https://github.com/cjw7823/AI_Agent_with_LLM.git
cd AI_Agent_with_LLM
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
```

### Gemini 웹 채팅

[Google AI Studio](https://aistudio.google.com/apikey)에서 키를 발급받아 저장소 루트의 `.env`에 입력합니다.

```dotenv
GEMINI_API_KEY=발급받은_키
GEMINI_API_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
```

```powershell
& $py -m pip install openai python-dotenv streamlit
& $py -m streamlit run .\_01_1_StreamLit\p04_streamlit_basic.py
```

### Ollama 로컬 문서 채팅

이 예제는 문서 임베딩에 CUDA를 사용합니다. 아래 순서대로 CUDA용 PyTorch를 먼저 설치한 뒤 RAG 패키지를 설치합니다.  
RAG 패키지부터 설치하면 `sentence-transformers`의 의존성으로 CPU용 `torch`가 설치될 수 있습니다.

#### 1. CUDA용 PyTorch 설치

[PyTorch 설치 페이지](https://pytorch.org/get-started/locally/)에서 Windows, Pip, NVIDIA 드라이버에 맞는 CUDA 빌드를 확인합니다.  
아래는 CUDA 13.2 빌드를 사용하는 예시입니다. `+cu132`까지 지정하면 이미 설치된 CPU용 `torch`도 CUDA 빌드로 교체됩니다.

```powershell
& $py -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
```

#### 2. RAG 패키지 설치 및 확인

```powershell
& $py -m pip install streamlit python-dotenv langchain-ollama langchain-chroma langchain-classic langchain-huggingface sentence-transformers
& $py -c "import torch, sentence_transformers; print(torch.__version__); print(torch.cuda.is_available())"
```

마지막 줄에 `True`가 출력되면 실행합니다.  
기존에 `torchvision`을 설치했고 `torchvision::nms does not exist` 오류가 뜨면 `& $py -m pip uninstall -y torchvision`을 실행한 뒤 다시 확인합니다.

#### 3. 문서 채팅 실행

[Ollama](https://ollama.com/download/windows)를 설치하고 실행합니다. 저장소 루트에서 `deepseek-r1:8b` 모델을 내려받은 뒤 문서 채팅을 시작합니다.

```powershell
ollama pull deepseek-r1:8b
& $py -m streamlit run .\_07_LocalLLM\p29_RAG_Local.py
```

### 마이크로 문서 질의

[Ollama](https://ollama.com/download/windows)와 마이크가 필요합니다.

- CPU로 전사하려면 `p013_ptt_llm.py`에서 `USE_GPU = False`로 설정합니다.  
  PyTorch가 아직 없다면 `& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu`를 먼저 실행합니다.
- GPU로 전사하려면 `USE_GPU = True`를 유지하고, CUDA용 PyTorch와 [faster-whisper용 cuBLAS·cuDNN](https://github.com/SYSTRAN/faster-whisper#gpu)을 설치합니다.

```powershell
ollama pull phi4-mini
& $py -m pip install numpy sounddevice pynput faster-whisper python-dotenv langchain-ollama langchain-chroma langchain-classic langchain-huggingface sentence-transformers
& $py .\_01_2_STT\p013_ptt_llm.py
```

스페이스바를 누른 채 질문하고 떼면 콘솔에 전사 결과와 답변이 표시됩니다. `Esc`로 종료합니다. 문서 질의는 저장소에 포함된 `chroma_store/`를 사용합니다.