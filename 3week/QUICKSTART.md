# 🚀 빠른 시작 가이드

주택청약 FAQ 챗봇을 5분 안에 실행하는 방법입니다.

## 1단계: 패키지 설치 (1분)

```bash
cd Project-3week_유재혁
pip install -r requirements.txt
```

## 2단계: API 키 설정 (1분)

```bash
# .env.example을 .env로 복사
copy .env.example .env
```

`.env` 파일을 열어서 실제 OpenAI API 키 입력:
```
OPENAI_API_KEY=sk-your-actual-key-here
```

## 3단계: 데이터 로드 (2분)

```bash
python data_loader.py
```

출력 예시:
```
================================================================================
주택청약 FAQ 데이터 로더
================================================================================

⚠️ FAQ 파일이 없습니다: ../001_CHATBOT/data/housing_faq.txt
샘플 FAQ 파일을 생성합니다...

✅ 샘플 FAQ 파일 생성 완료: ./housing_faq.txt

================================================================================
📄 FAQ 파일 로드 중: ./housing_faq.txt
✅ 10개 문서 파싱 완료
💾 벡터 스토어 생성 중: ./chroma_db
✅ 벡터 스토어 생성 완료: 10개 문서 저장

✅ 데이터 로드 완료!
이제 housing_faq_chatbot.py를 실행하여 챗봇을 시작할 수 있습니다.
```

## 4단계: 챗봇 실행 (1분)

```bash
python housing_faq_chatbot.py
```

브라우저가 자동으로 열리며 챗봇 인터페이스가 표시됩니다!

주소: http://localhost:7860

## 테스트 질문

챗봇에 다음 질문을 해보세요:

- "청약통장이 뭔가요?"
- "1순위 자격 조건이 어떻게 되나요?"
- "특별공급과 일반공급의 차이는?"
- "청약 당첨 후 절차가 궁금합니다"

## 문제 해결

### 포트 충돌 오류
```
OSError: [Errno 48] Address already in use
```

해결: `housing_faq_chatbot.py` 파일에서 포트 번호 변경
```python
demo.launch(server_port=7861)  # 다른 포트 사용
```

### API 키 오류
```
openai.error.AuthenticationError: Incorrect API key provided
```

해결: `.env` 파일의 API 키가 올바른지 확인

### 벡터 스토어 없음
```
❌ 벡터 스토어가 없습니다
```

해결: `python data_loader.py`를 먼저 실행

## 다음 단계

- 자신만의 FAQ 데이터 추가하기
- 프롬프트 커스터마이징
- 답변 품질 평가 기준 조정
- UI 테마 변경

자세한 내용은 `README.md`를 참고하세요!
