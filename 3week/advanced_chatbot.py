"""
주택청약 FAQ 시스템 - 고급 버전
- 고급 응답 품질 향상: 다단계 평가, 자동 재생성, 하이브리드 검색, 리랭킹
- 고급 사용자 경험: 대화 요약, 사용자 프로필, 맞춤형 응답, 의도 분류
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from dotenv import load_dotenv
import gradio as gr
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.retrievers import BM25Retriever
# EnsembleRetriever 대신 직접 구현
from pydantic import BaseModel, Field

# 환경 변수 로드
load_dotenv()

# 전역 변수
vectorstore = None
chat_history = []
conversation_summary = ""
user_profiles = {}  # 사용자 프로필 저장
MAX_HISTORY = 10  # 최대 대화 이력
SUMMARY_THRESHOLD = 8  # 요약 트리거 임계값

# LLM 초기화
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
llm_creative = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# 임베딩 모델 초기화
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ============================================================================
# 데이터 모델
# ============================================================================

class IntentClassification(BaseModel):
    """질문 의도 분류"""
    intent: str = Field(description="질문 의도: information, comparison, procedure, calculation, other")
    confidence: float = Field(description="신뢰도 (0-1)")
    keywords: List[str] = Field(description="핵심 키워드 리스트")


class AnswerQuality(BaseModel):
    """답변 품질 평가"""
    is_sufficient: bool = Field(description="답변이 충분한가?")
    is_relevant: bool = Field(description="답변이 관련성 있는가?")
    is_accurate: bool = Field(description="답변이 정확한가?")
    overall_score: float = Field(description="전체 점수 (0-10)")
    feedback: str = Field(description="개선 피드백")
    needs_regeneration: bool = Field(description="재생성 필요 여부")


class UserProfile(BaseModel):
    """사용자 프로필"""
    user_id: str
    interests: List[str] = []  # 관심 주제
    question_history: List[str] = []  # 질문 이력
    preferences: Dict[str, str] = {}  # 선호도
    created_at: str = ""
    last_active: str = ""


# ============================================================================
# 벡터 스토어 초기화
# ============================================================================

def initialize_vectorstore():
    """벡터 스토어 초기화"""
    global vectorstore
    
    persist_directory = "./chroma_db"
    
    if os.path.exists(persist_directory):
        print("✅ 기존 벡터 스토어 로드 중...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
        print(f"✅ 벡터 스토어 로드 완료: {vectorstore._collection.count()} 문서")
    else:
        print("❌ 벡터 스토어가 없습니다. 먼저 데이터를 로드해주세요.")
        return False
    
    return True


# ============================================================================
# 질문 의도 분류
# ============================================================================

def classify_intent(question: str) -> IntentClassification:
    """질문 의도 분류"""
    prompt = ChatPromptTemplate.from_template(
        """다음 질문의 의도를 분류하세요.

질문: {question}

의도 카테고리:
- information: 정보 요청 (예: "청약통장이 뭔가요?")
- comparison: 비교 요청 (예: "특별공급과 일반공급의 차이는?")
- procedure: 절차 문의 (예: "청약 신청은 어떻게 하나요?")
- calculation: 계산/자격 확인 (예: "가점은 어떻게 계산하나요?")
- other: 기타

JSON 형식으로 응답:
{{"intent": "...", "confidence": 0.9, "keywords": ["키워드1", "키워드2"]}}
"""
    )
    
    chain = prompt | llm.with_structured_output(IntentClassification)
    
    try:
        result = chain.invoke({"question": question})
        return result
    except Exception as e:
        print(f"의도 분류 오류: {e}")
        return IntentClassification(
            intent="other",
            confidence=0.5,
            keywords=[]
        )


# ============================================================================
# 하이브리드 검색 (시맨틱 + 키워드)
# ============================================================================

def hybrid_search(question: str, k: int = 5) -> List:
    """하이브리드 검색: 시맨틱 검색 + BM25 키워드 검색"""
    if vectorstore is None:
        return []
    
    # 1. 시맨틱 검색 (MMR)
    semantic_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": k * 3,
            "lambda_mult": 0.7
        }
    )
    
    semantic_docs = semantic_retriever.invoke(question)
    
    # 2. BM25 키워드 검색
    all_docs_data = vectorstore.get()
    if all_docs_data and 'documents' in all_docs_data:
        from langchain.schema import Document
        docs_for_bm25 = [
            Document(page_content=doc, metadata=meta)
            for doc, meta in zip(all_docs_data['documents'], all_docs_data['metadatas'])
        ]
        
        # BM25 검색기 생성
        bm25_retriever = BM25Retriever.from_documents(docs_for_bm25)
        bm25_retriever.k = k
        
        bm25_docs = bm25_retriever.invoke(question)
        
        # 수동으로 앙상블 (중복 제거 및 가중치 적용)
        doc_dict = {}
        
        # 시맨틱 검색 결과 (가중치 0.7)
        for i, doc in enumerate(semantic_docs):
            doc_key = doc.page_content[:100]  # 문서 식별자
            doc_dict[doc_key] = (doc, 0.7 * (k - i) / k)
        
        # BM25 검색 결과 (가중치 0.3)
        for i, doc in enumerate(bm25_docs):
            doc_key = doc.page_content[:100]
            if doc_key in doc_dict:
                # 기존 점수에 추가
                doc_dict[doc_key] = (doc_dict[doc_key][0], doc_dict[doc_key][1] + 0.3 * (k - i) / k)
            else:
                doc_dict[doc_key] = (doc, 0.3 * (k - i) / k)
        
        # 점수 순으로 정렬
        sorted_docs = sorted(doc_dict.values(), key=lambda x: x[1], reverse=True)
        docs = [doc for doc, score in sorted_docs[:k]]
    else:
        # BM25 실패 시 시맨틱 검색만 사용
        docs = semantic_docs
    
    return docs[:k]


# ============================================================================
# 리랭킹 (간단한 점수 기반)
# ============================================================================

def rerank_documents(question: str, docs: List, top_k: int = 3) -> List:
    """문서 리랭킹"""
    if not docs:
        return []
    
    # 간단한 리랭킹: 질문과의 유사도 재계산
    prompt = ChatPromptTemplate.from_template(
        """다음 문서가 질문에 얼마나 관련이 있는지 0-10 점수로 평가하세요.

질문: {question}

문서: {document}

점수만 숫자로 응답하세요 (예: 8.5)
"""
    )
    
    chain = prompt | llm | StrOutputParser()
    
    scored_docs = []
    for doc in docs:
        try:
            score_str = chain.invoke({
                "question": question,
                "document": doc.page_content[:500]  # 처음 500자만 사용
            })
            score = float(score_str.strip())
            scored_docs.append((doc, score))
        except:
            scored_docs.append((doc, 5.0))  # 기본 점수
    
    # 점수 순으로 정렬
    scored_docs.sort(key=lambda x: x[1], reverse=True)
    
    return [doc for doc, score in scored_docs[:top_k]]


# ============================================================================
# 답변 품질 평가 (고급)
# ============================================================================

def evaluate_answer_advanced(question: str, answer: str, context: str) -> AnswerQuality:
    """고급 답변 품질 평가"""
    prompt = ChatPromptTemplate.from_template(
        """다음 답변의 품질을 다각도로 평가하세요.

질문: {question}

참고 문서:
{context}

생성된 답변:
{answer}

평가 기준:
1. is_sufficient: 답변이 질문에 충분히 답하는가?
2. is_relevant: 답변이 질문과 관련이 있는가?
3. is_accurate: 답변이 참고 문서 기반으로 정확한가?
4. overall_score: 전체 품질 점수 (0-10)
5. feedback: 구체적인 개선 피드백
6. needs_regeneration: 재생성이 필요한가? (점수 6점 미만이면 true)

JSON 형식으로 응답하세요.
"""
    )
    
    chain = prompt | llm.with_structured_output(AnswerQuality)
    
    try:
        result = chain.invoke({
            "question": question,
            "context": context,
            "answer": answer
        })
        return result
    except Exception as e:
        print(f"평가 오류: {e}")
        return AnswerQuality(
            is_sufficient=True,
            is_relevant=True,
            is_accurate=True,
            overall_score=7.0,
            feedback="평가 실패",
            needs_regeneration=False
        )


# ============================================================================
# 대화 이력 관리 및 요약
# ============================================================================

def summarize_conversation(history: List) -> str:
    """대화 이력 요약"""
    if len(history) < 4:
        return ""
    
    # 대화 내용 구성
    conversation_text = "\n".join([
        f"{'사용자' if isinstance(msg, HumanMessage) else 'AI'}: {msg.content}"
        for msg in history
    ])
    
    prompt = ChatPromptTemplate.from_template(
        """다음 대화를 간결하게 요약하세요. 주요 질문과 답변 내용을 포함하세요.

대화:
{conversation}

요약 (3-4문장):
"""
    )
    
    chain = prompt | llm | StrOutputParser()
    
    try:
        summary = chain.invoke({"conversation": conversation_text})
        return summary
    except Exception as e:
        print(f"요약 오류: {e}")
        return ""


def manage_chat_history(new_human_msg: str, new_ai_msg: str):
    """대화 이력 관리 (요약 포함)"""
    global chat_history, conversation_summary
    
    # 새 메시지 추가
    chat_history.append(HumanMessage(content=new_human_msg))
    chat_history.append(AIMessage(content=new_ai_msg))
    
    # 임계값 초과 시 요약
    if len(chat_history) > SUMMARY_THRESHOLD * 2:
        print("📝 대화 이력 요약 중...")
        summary = summarize_conversation(chat_history[:-4])  # 최근 2개 대화 제외
        
        if summary:
            conversation_summary = summary
            # 오래된 대화 삭제, 최근 4개만 유지
            chat_history = chat_history[-4:]
            print(f"✅ 요약 완료: {summary[:50]}...")


# ============================================================================
# 사용자 프로필 관리
# ============================================================================

def get_or_create_profile(user_id: str = "default") -> UserProfile:
    """사용자 프로필 가져오기 또는 생성"""
    global user_profiles
    
    if user_id not in user_profiles:
        user_profiles[user_id] = UserProfile(
            user_id=user_id,
            created_at=datetime.now().isoformat(),
            last_active=datetime.now().isoformat()
        )
    
    user_profiles[user_id].last_active = datetime.now().isoformat()
    return user_profiles[user_id]


def update_user_profile(user_id: str, question: str, intent: IntentClassification):
    """사용자 프로필 업데이트"""
    profile = get_or_create_profile(user_id)
    
    # 질문 이력 추가
    profile.question_history.append(question)
    if len(profile.question_history) > 20:
        profile.question_history = profile.question_history[-20:]
    
    # 관심사 업데이트
    for keyword in intent.keywords:
        if keyword not in profile.interests:
            profile.interests.append(keyword)
    
    # 최대 10개 관심사 유지
    if len(profile.interests) > 10:
        profile.interests = profile.interests[-10:]


def get_personalized_context(profile: UserProfile) -> str:
    """사용자 프로필 기반 컨텍스트"""
    if not profile.interests:
        return ""
    
    return f"\n\n사용자 관심사: {', '.join(profile.interests[-5:])}"


# ============================================================================
# RAG 체인 (고급)
# ============================================================================

def create_advanced_rag_chain(user_profile: Optional[UserProfile] = None):
    """고급 RAG 체인 생성"""
    
    # 프로필 기반 추가 컨텍스트
    profile_context = ""
    if user_profile:
        profile_context = get_personalized_context(user_profile)
    
    system_message = f"""당신은 주택청약 전문 상담사입니다.
다음 참고 문서와 대화 이력을 바탕으로 사용자의 질문에 친절하고 정확하게 답변해주세요.

{{context}}

{profile_context}

{f"이전 대화 요약: {conversation_summary}" if conversation_summary else ""}

답변 시 주의사항:
1. 참고 문서의 내용을 기반으로 답변하세요
2. 확실하지 않은 내용은 추측하지 마세요
3. 이전 대화 내용을 고려하여 자연스럽게 답변하세요
4. 사용자의 관심사를 고려하여 맞춤형 정보를 제공하세요
5. 친절하고 이해하기 쉬운 표현을 사용하세요"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    chain = (
        {
            "context": lambda x: x["context"],
            "question": lambda x: x["question"],
            "chat_history": lambda x: x["chat_history"]
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain


# ============================================================================
# 메인 챗봇 응답 함수
# ============================================================================

def advanced_chatbot_response(message: str, history, user_id: str = "default") -> str:
    """고급 챗봇 응답"""
    global chat_history
    
    if vectorstore is None:
        return "❌ 벡터 스토어가 초기화되지 않았습니다."
    
    try:
        # 1. 질문 의도 분류
        intent = classify_intent(message)
        print(f"🎯 의도: {intent.intent} (신뢰도: {intent.confidence:.2f})")
        
        # 2. 사용자 프로필 업데이트
        profile = get_or_create_profile(user_id)
        update_user_profile(user_id, message, intent)
        
        # 3. 하이브리드 검색
        docs = hybrid_search(message, k=5)
        
        if not docs:
            return "죄송합니다. 관련된 정보를 찾을 수 없습니다."
        
        # 4. 리랭킹
        ranked_docs = rerank_documents(message, docs, top_k=3)
        
        # 컨텍스트 구성
        context = "\n\n".join([
            f"[문서 {i+1}]\n{doc.page_content}"
            for i, doc in enumerate(ranked_docs)
        ])
        
        # 5. 답변 생성 (최대 2회 재시도)
        max_attempts = 2
        best_answer = None
        best_score = 0
        
        for attempt in range(max_attempts):
            # RAG 체인 실행
            chain = create_advanced_rag_chain(profile)
            answer = chain.invoke({
                "context": context,
                "question": message,
                "chat_history": chat_history
            })
            
            # 6. 답변 품질 평가
            quality = evaluate_answer_advanced(message, answer, context)
            print(f"📊 품질 점수: {quality.overall_score}/10 (시도 {attempt+1})")
            
            if quality.overall_score > best_score:
                best_answer = answer
                best_score = quality.overall_score
            
            # 품질이 충분하면 중단
            if not quality.needs_regeneration:
                break
            
            if attempt < max_attempts - 1:
                print(f"🔄 답변 재생성 중... (피드백: {quality.feedback})")
        
        answer = best_answer
        
        # 7. 대화 이력 관리
        manage_chat_history(message, answer)
        
        # 8. 메타 정보 추가
        meta_info = f"\n\n📊 의도: {intent.intent} | 품질: {best_score:.1f}/10 | 문서: {len(ranked_docs)}개"
        
        return answer + meta_info
        
    except Exception as e:
        print(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()
        return f"죄송합니다. 오류가 발생했습니다: {str(e)}"


# ============================================================================
# Gradio 인터페이스
# ============================================================================

def create_gradio_interface():
    """Gradio 인터페이스 생성"""
    
    demo = gr.ChatInterface(
        fn=lambda msg, hist: advanced_chatbot_response(msg, hist),
        examples=[
            "청약통장이 뭔가요?",
            "특별공급과 일반공급의 차이를 비교해주세요",
            "청약 신청 절차를 단계별로 알려주세요",
            "가점은 어떻게 계산하나요?"
        ],
        title="🏠 주택청약 FAQ 챗봇 (고급 버전)",
        description="""
### 🚀 고급 기능:
- ✅ **질문 의도 자동 분류** (정보/비교/절차/계산)
- ✅ **하이브리드 검색** (시맨틱 + 키워드)
- ✅ **문서 리랭킹** (관련성 재평가)
- ✅ **다단계 품질 평가** (충분성/관련성/정확성)
- ✅ **자동 답변 재생성** (품질 낮을 시)
- ✅ **대화 자동 요약** (긴 대화 압축)
- ✅ **사용자 프로필 관리** (관심사 추적)
- ✅ **맞춤형 응답** (프로필 기반)
        """
    )
    
    return demo


# ============================================================================
# 메인 실행
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("주택청약 FAQ 챗봇 (고급 버전) 시작")
    print("=" * 80)
    
    if initialize_vectorstore():
        print("\n✅ 모든 준비 완료!")
        print("🚀 Gradio 인터페이스 시작 중...\n")
        
        demo = create_gradio_interface()
        demo.launch(
            server_name="0.0.0.0",
            server_port=7861,
            share=False
        )
    else:
        print("\n❌ 벡터 스토어 초기화 실패")
