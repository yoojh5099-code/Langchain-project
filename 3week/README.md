# 🏠 주택청약 FAQ 챗봇 시스템

주택청약에 관한 질문에 답변하는 RAG 기반 챗봇 시스템입니다.

## 📋 프로젝트 개요

이 프로젝트는 PRJ01_W3 학습 내용을 바탕으로 구현한 실습 프로젝트입니다.

### 주요 기능

#### 1. 응답 품질 향상 ✅
- **답변 품질 평가**: LLM을 활용하여 생성된 답변의 충분성과 관련성을 자동 평가
- **고급 문서 검색**: MMR(Maximal Marginal Relevance) 검색으로 다양하고 관련성 높은 문서 검색
- **품질 경고**: 답변 품질이 낮을 경우 사용자에게 경고 표시

#### 2. 사용자 경험 개선 ✅
- **대화 이력 관리**: 최근 5개 대화를 자동으로 관리 (오래된 대화 자동 삭제)
- **컨텍스트 기반 응답**: 이전 대화 내용을 고려한 자연스러운 답변
- **직관적인 UI**: Gradio ChatInterface를 활용한 사용자 친화적 인터페이스

## 🛠️ 기술 스택

- **LLM**: OpenAI GPT-4.1-mini
- **임베딩**: OpenAI text-embedding-3-small
- **벡터 DB**: Chroma
- **프레임워크**: LangChain
- **UI**: Gradio
- **언어**: Python 3.11+

## 📦 설치 방법

### 1. 필수 패키지 설치

```bash
pip install -r requirements.txt
```

### 2. 환경 변수 설정

`.env.example` 파일을 `.env`로 복사하고 OpenAI API 키를 추가하세요:

```bash
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

그 다음 `.env` 파일을 열어서 실제 API 키로 수정:

```
OPENAI_API_KEY=sk-your-actual-api-key-here
```

## 🚀 실행 방법

### 1단계: 데이터 로드

먼저 FAQ 데이터를 벡터 스토어에 로드합니다:

```bash
python data_loader.py
```

이 스크립트는:
- FAQ 텍스트 파일을 파싱
- 문서를 임베딩하여 Chroma 벡터 DB에 저장
- `./chroma_db` 디렉토리에 데이터 저장

### 2단계: 챗봇 실행

```bash
python housing_faq_chatbot.py
```

브라우저에서 자동으로 열리며, 다음 주소로 접속할 수 있습니다:
- 로컬: http://localhost:7860
- 네트워크: http://0.0.0.0:7860

## 📁 프로젝트 구조

```
Project-3week_유재혁/
├── housing_faq_chatbot.py    # 메인 챗봇 애플리케이션
├── data_loader.py             # 데이터 로더 스크립트
├── housing_faq.txt            # FAQ 데이터 (자동 생성)
├── chroma_db/                 # 벡터 스토어 (자동 생성)
├── requirements.txt           # 필수 패키지 목록 ✅
├── .env.example               # 환경 변수 템플릿 ✅
├── .env                       # 환경 변수 (직접 생성 필요)
└── README.md                  # 프로젝트 문서
```

## 💡 사용 예시

### 질문 예시:
- "청약통장이 뭔가요?"
- "1순위 자격 조건이 어떻게 되나요?"
- "특별공급과 일반공급의 차이는?"
- "청약 당첨 후 절차가 궁금합니다"

### 시스템 응답:
- 관련 FAQ 문서를 검색하여 답변 생성
- 이전 대화 내용을 고려한 자연스러운 응답
- 답변 품질이 낮을 경우 경고 표시
- 참고한 문서 개수 표시

## 🔧 주요 구현 내용

### 1. 답변 품질 평가 (`evaluate_answer_quality`)
```python
- 답변 충분성 평가 (is_sufficient)
- 관련성 점수 계산 (relevance_score: 0-10)
- 개선 피드백 제공
```

### 2. 대화 이력 관리 (`manage_chat_history`)
```python
- 최근 5개 대화만 유지
- 오래된 대화 자동 삭제
- HumanMessage, AIMessage 형식으로 저장
```

### 3. 고급 문서 검색 (`get_relevant_context`)
```python
- MMR 검색 알고리즘 사용
- fetch_k: 더 많은 후보에서 선택
- lambda_mult: 다양성 vs 관련성 균형 조절
```

### 4. RAG 체인 (`create_rag_chain`)
```python
- 대화 이력 포함 프롬프트
- 참고 문서 기반 답변 생성
- 친절하고 정확한 응답 유도
```

## 📊 성능 최적화

- **임베딩 모델**: text-embedding-3-small (빠르고 효율적)
- **LLM 모델**: gpt-4.1-mini (비용 효율적)
- **Temperature**: 0.3 (일관성 있는 답변)
- **검색 개수**: 3개 문서 (적절한 컨텍스트 크기)

## 🎯 학습 내용 적용

이 프로젝트는 다음 학습 내용을 적용했습니다:

1. **PRJ01_W3_001**: 기본 프롬프트 엔지니어링
2. **PRJ01_W3_002**: Few-shot 프롬프팅 (답변 품질 평가)
3. **PRJ01_W3_003**: Chain of Thought (단계별 추론)
4. **PRJ01_W3_004**: Langfuse 프롬프트 관리 (선택사항)
5. **PRJ01_W3_005**: 대화 이력 관리
6. **PRJ01_W3_006**: RAG 기반 챗봇 구현

## 🐛 문제 해결

### 벡터 스토어 초기화 실패
```bash
# 해결: data_loader.py를 먼저 실행
python data_loader.py
```

### OpenAI API 키 오류
```bash
# 해결: .env 파일에 올바른 API 키 설정
OPENAI_API_KEY=sk-...
```

### 포트 충돌
```bash
# 해결: housing_faq_chatbot.py에서 포트 변경
demo.launch(server_port=7861)  # 다른 포트 사용
```

## 📝 향후 개선 사항

- [ ] 사용자 프로필 기반 맞춤 응답
- [ ] 대화 요약 기능 (긴 대화 이력 압축)
- [ ] 다국어 지원
- [ ] 음성 입력/출력 기능
- [ ] Langfuse 트레이싱 통합

## 👨‍💻 개발자

유재혁 - PRJ01_W3 실습 프로젝트

## 📄 라이선스

이 프로젝트는 학습 목적으로 제작되었습니다.
