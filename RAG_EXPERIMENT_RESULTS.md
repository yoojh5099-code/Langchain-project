# RAG 시스템 실험 결과 분석

## 개요

RAG(Retrieval-Augmented Generation) 기반 챗봇 시스템에서 다양한 파라미터를 조정하며 성능을 분석한 실험 결과입니다. 임베딩 모델의 차원, 모델 종류, 검색 방법, 검색 문서 개수, LLM temperature 등의 변수를 테스트했습니다.

## 실험 변수

- **Chunk Size**: 문서 분할 크기 (100-2000)
- **Embedding Model**: OpenAI, HuggingFace, Ollama
- **Embedding Dimension**: 256-3072 (OpenAI text-embedding-3 모델)
- **Search Type**: Similarity, MMR, Score Threshold
- **k (검색 문서 수)**: 1-10
- **LLM Temperature**: 0.0-2.0

---

## 실험 결과 및 분석

### 1. Chunk 크기와 답변 길이의 관계 ✅

**결론**: Chunk의 크기가 클수록 답변의 길이가 길다.

**분석**:
- **큰 청크 (1500-2000)**: 
  - 더 많은 컨텍스트 정보 제공
  - LLM이 풍부한 배경 지식으로 상세한 답변 생성
  - 답변이 길고 포괄적
  
- **작은 청크 (500-800)**:
  - 제한된 컨텍스트
  - 핵심 정보만 추출
  - 답변이 간결하고 집중적

**권장사항**:
- 상세한 설명 필요: 1500-2000
- 빠른 답변 필요: 500-800
- 균형잡힌 답변: 1000-1500

---

### 2. 임베딩 차원과 검색 정확도의 관계 ✅

**수정된 결론**: 차원이 높을수록 검색이 더 정밀하고 정확하다.

**중요한 이해**:
- 텍스트 임베딩 모델(`text-embedding-3-small/large`)은 **텍스트만** 처리
- PDF의 이미지는 `PyPDFLoader`에서 **추출되지 않음**
- 이미지 주변의 **설명 텍스트**만 임베딩됨

**차원별 특성**:

**높은 차원 (2048-3072)**:
- 더 세밀한 의미 구분 가능
- 정확히 일치하는 문서만 검색
- 검색 정밀도 ↑, 재현율 ↓
- 노이즈 감소

**낮은 차원 (256-512)**:
- 거친 의미 구분
- 유사한 문서를 더 많이 검색
- 검색 정밀도 ↓, 재현율 ↑
- 관련성 낮은 문서도 포함 가능

**실제 관찰**:
```
높은 차원 → 엄격한 유사도 판단 → 정확한 문서만 검색
낮은 차원 → 느슨한 유사도 판단 → 더 많은 문서 검색 (노이즈 포함)
```

**이미지 분석이 필요한 경우**:
- Vision 모델 (GPT-4V, GPT-4o) 사용 필요
- 또는 이미지 → 텍스트 변환 (OCR, Image Captioning) 후 RAG 적용

**권장사항**:
- 정확한 검색: 1536-3072 차원
- 빠른 검색: 512-1024 차원
- 균형잡힌 검색: 1024-1536 차원

---

### 3. 모델별 응답 속도 차이 ✅

**결론**: OpenAI 모델이 HuggingFace나 Ollama보다 응답 속도가 빠르다.

**모델별 특성**:

**OpenAI (가장 빠름)**:
- 최적화된 클라우드 인프라
- 전용 GPU 클러스터
- 낮은 레이턴시
- 안정적인 성능

**HuggingFace (중간)**:
- 로컬 모델 로딩 시간 필요
- CPU/GPU 성능에 의존
- 첫 실행 시 모델 다운로드
- 이후 실행은 빠름

**Ollama (하드웨어 의존)**:
- 로컬 실행
- 하드웨어 성능에 크게 의존
- GPU 없으면 매우 느림
- 인터넷 연결 불필요

**속도 순서**:
```
OpenAI > HuggingFace (GPU) > HuggingFace (CPU) ≈ Ollama (GPU) > Ollama (CPU)
```

**권장사항**:
- 프로덕션 환경: OpenAI
- 개발/테스트: HuggingFace
- 오프라인 환경: Ollama (GPU 필수)

---

### 4. 검색 문서 개수(k)와 답변 정확도 ⚠️

**결론**: 검색 문서 개수가 적을수록 더 정확한 답변을 하려고 하며, 정보가 부족하면 "모른다"고 답변한다.

**분석**:

**k가 작을 때 (1-3)**:
- 가장 관련성 높은 문서만 사용
- 집중된 답변
- 정보 부족 시 "모른다" 답변 가능성 ↑
- 노이즈 최소화

**k가 클 때 (7-10)**:
- 많은 컨텍스트 제공
- 포괄적인 답변
- 관련 없는 정보 포함 가능 (노이즈 ↑)
- 답변이 산만해질 수 있음

**최적값**:
- 일반적인 경우: k=3-5
- 복잡한 질문: k=5-7
- 간단한 질문: k=2-3

**주의사항**:
- k가 너무 작으면 필요한 정보 누락
- k가 너무 크면 노이즈 증가
- 문서 품질과 질문 복잡도에 따라 조정 필요

**권장사항**:
- 정확한 답변 우선: k=3-4
- 포괄적인 답변: k=5-7
- 빠른 답변: k=2-3

---

### 5. Temperature와 답변 다양성 ✅

**결론**: Temperature를 높일수록 더 다양하고 창의적인 답변을 생성한다.

**Temperature별 특성**:

**0.0-0.3 (결정론적)**:
- 가장 확률 높은 토큰 선택
- 일관되고 예측 가능한 답변
- 사실 기반 질문에 적합
- 반복 실행 시 동일한 답변

**0.4-0.7 (균형)**:
- 적절한 창의성
- 자연스러운 답변
- 대부분의 경우에 권장
- 약간의 변화 허용

**0.8-1.2 (창의적)**:
- 다양한 표현 사용
- 창의적인 답변
- 브레인스토밍에 적합
- 예측 불가능성 증가

**1.3-2.0 (매우 창의적)**:
- 매우 다양한 답변
- 예측 불가능
- 일관성 감소
- 실험적 용도

**권장사항**:
- 사실 확인: 0.0-0.3
- 일반 질의응답: 0.5-0.7
- 창의적 작업: 0.8-1.2
- 브레인스토밍: 1.2-1.5

---

## 변수 간 상호작용

### 1. Chunk Size × k

**큰 청크 + 작은 k**:
- 충분한 컨텍스트
- 집중된 답변
- 권장: chunk=1500, k=3

**작은 청크 + 큰 k**:
- 파편화된 정보
- 포괄적이지만 산만할 수 있음
- 권장: chunk=800, k=6

### 2. Embedding Dimension × Search Type

**높은 차원 + Similarity**:
- 매우 정확한 검색
- 정밀도 최우선
- 권장: dim=3072, similarity

**낮은 차원 + MMR**:
- 다양성 확보
- 넓은 범위 검색
- 권장: dim=512, MMR

### 3. Temperature × k

**높은 Temperature + 많은 k**:
- 창의적이지만 산만
- 브레인스토밍 적합
- 권장: temp=1.2, k=7

**낮은 Temperature + 적은 k**:
- 정확하고 집중된 답변
- 사실 확인 적합
- 권장: temp=0.3, k=3

---

## 권장 설정 (시나리오별)

### 시나리오 1: 정확한 답변이 최우선

```yaml
목적: 사실 기반 질의응답, 기술 문서 검색

설정:
  chunk_size: 1000-1500
  chunk_overlap: 200
  embedding_model: text-embedding-3-large
  embedding_dimensions: 2048-3072
  vector_store: chroma
  search_type: similarity
  k: 3-4
  llm_model: gpt-4o
  temperature: 0.3-0.5
  max_tokens: 1000

특징:
  - 높은 정확도
  - 일관된 답변
  - 노이즈 최소화
```

### 시나리오 2: 빠른 응답이 필요

```yaml
목적: 실시간 챗봇, 간단한 FAQ

설정:
  chunk_size: 500-800
  chunk_overlap: 100
  embedding_model: text-embedding-3-small
  embedding_dimensions: 512-1024
  vector_store: faiss
  search_type: similarity
  k: 2-3
  llm_model: gpt-4o-mini
  temperature: 0.3
  max_tokens: 500

특징:
  - 빠른 응답 속도
  - 낮은 비용
  - 간결한 답변
```

### 시나리오 3: 창의적 답변이 필요

```yaml
목적: 브레인스토밍, 아이디어 생성

설정:
  chunk_size: 1000-1500
  chunk_overlap: 200
  embedding_model: text-embedding-3-small
  embedding_dimensions: 1536
  vector_store: chroma
  search_type: mmr
  k: 5-6
  lambda_mult: 0.3
  llm_model: gpt-4o
  temperature: 1.0-1.5
  max_tokens: 2000

특징:
  - 다양한 관점
  - 창의적 답변
  - 풍부한 컨텍스트
```

### 시나리오 4: 균형잡힌 범용 설정

```yaml
목적: 일반적인 문서 질의응답

설정:
  chunk_size: 1000
  chunk_overlap: 200
  embedding_model: text-embedding-3-small
  embedding_dimensions: 1536
  vector_store: chroma
  search_type: similarity
  k: 4
  llm_model: gpt-4o-mini
  temperature: 0.7
  max_tokens: 1000

특징:
  - 균형잡힌 성능
  - 적절한 비용
  - 범용적 사용
```

---

## 추가 실험 제안

### 1. Chunk Overlap 효과 측정

**실험 설계**:
- 고정: chunk_size=1000, k=4
- 변수: chunk_overlap = 0%, 10%, 20%, 30%
- 측정: 답변 품질, 중복 정보 비율

**가설**:
- 적절한 overlap → 문맥 연속성 향상
- 과도한 overlap → 중복 정보 증가

### 2. Search Type 비교

**실험 설계**:
- Similarity vs MMR vs Score Threshold
- 동일한 질문 세트로 비교
- 측정: 정확도, 다양성, 응답 시간

**가설**:
- Similarity: 가장 정확
- MMR: 가장 다양
- Score Threshold: 가장 엄격

### 3. 실제 이미지 분석 구현

**방법 1: Vision 모델 사용**:
- GPT-4V 또는 GPT-4o 사용
- 이미지 직접 분석
- 텍스트와 이미지 통합 검색

**방법 2: 이미지 → 텍스트 변환**:
- OCR (Tesseract, EasyOCR)
- Image Captioning (BLIP, LLaVA)
- 변환된 텍스트를 RAG에 포함

### 4. 하이브리드 검색 전략

**실험 설계**:
- Keyword 검색 + Semantic 검색 결합
- BM25 + Dense Retrieval
- 측정: 검색 품질 향상도

---

## 결론

1. **Chunk Size**: 용도에 따라 500-2000 범위에서 조정
2. **Embedding Dimension**: 높을수록 정확, 낮을수록 빠름 (1024-1536 권장)
3. **Model**: OpenAI가 가장 빠르고 안정적
4. **k**: 3-5가 최적, 질문 복잡도에 따라 조정
5. **Temperature**: 0.3-0.7이 범용적, 용도에 따라 조정

**핵심 인사이트**:
- 모든 파라미터는 트레이드오프 관계
- 사용 사례에 맞는 최적화 필요
- 실험과 측정을 통한 지속적 개선 중요

---

## 참고 자료

- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- [RAG Best Practices](https://www.pinecone.io/learn/retrieval-augmented-generation/)

---

**작성일**: 2026-02-21  
**실험 환경**: Python 3.8+, LangChain, Gradio, OpenAI API
