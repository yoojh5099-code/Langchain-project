"""
주택청약 FAQ 시스템 - 개선 버전
- 응답 품질 향상: 답변 품질 평가, 관련성 높은 문서 검색
- 사용자 경험 개선: 대화 이력 관리, 컨텍스트 기반 응답
"""

import os
from dotenv import load_dotenv
import gradio as gr
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage

# 환경 변수 로드
load_dotenv()

# 전역 변수
vectorstore = None
chat_history = []
MAX_HISTORY = 5  # 최근 5개 대화만 유지

# LLM 초기화
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0.3
)

# 임베딩 모델 초기화
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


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


def evaluate_answer_quality(question: str, answer: str, context: str) -> dict:
    """
    답변 품질 평가
    - 답변이 충분한지 확인
    - 관련성 점수 계산
    """
    evaluation_prompt = ChatPromptTemplate.from_template(
        """다음 답변의 품질을 평가해주세요.

질문: {question}

참고 문서:
{context}

생성된 답변:
{answer}

다음 기준으로 평가하고 JSON 형식으로 답변해주세요:
1. is_sufficient: 답변이 질문에 충분히 답하는가? (true/false)
2. relevance_score: 답변의 관련성 점수 (0-10)
3. feedback: 개선이 필요한 부분 (문자열)

JSON 형식:
{{"is_sufficient": true/false, "relevance_score": 8, "feedback": "..."}}
"""
    )
    
    chain = evaluation_prompt | llm | StrOutputParser()
    
    try:
        result = chain.invoke({
            "question": question,
            "context": context,
            "answer": answer
        })
        
        # JSON 파싱
        import json
        evaluation = json.loads(result)
        return evaluation
    except Exception as e:
        print(f"평가 중 오류: {e}")
        return {
            "is_sufficient": True,
            "relevance_score": 5,
            "feedback": "평가 실패"
        }


def manage_chat_history(new_human_msg: str, new_ai_msg: str):
    """
    대화 이력 관리
    - 최근 N개 대화만 유지
    - 오래된 대화는 자동 삭제
    """
    global chat_history
    
    # 새 메시지 추가
    chat_history.append(HumanMessage(content=new_human_msg))
    chat_history.append(AIMessage(content=new_ai_msg))
    
    # 최대 개수 초과 시 오래된 대화 삭제
    if len(chat_history) > MAX_HISTORY * 2:
        chat_history = chat_history[-(MAX_HISTORY * 2):]


def get_relevant_context(question: str, k: int = 3) -> tuple:
    """
    관련성 높은 문서 검색
    - MMR 검색 사용 (다양성 확보)
    - 메타데이터 활용
    """
    if vectorstore is None:
        return "", []
    
    # MMR 검색 (Maximal Marginal Relevance)
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": k * 2,  # 더 많은 후보에서 선택
            "lambda_mult": 0.7  # 다양성 vs 관련성 균형
        }
    )
    
    docs = retriever.invoke(question)
    
    # 컨텍스트 구성
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(f"[문서 {i}]\n{doc.page_content}")
    
    context = "\n\n".join(context_parts)
    
    return context, docs


def create_rag_chain():
    """RAG 체인 생성 (대화 이력 포함)"""
    
    # 프롬프트 템플릿
    prompt = ChatPromptTemplate.from_messages([
        ("system", """당신은 주택청약 전문 상담사입니다.
다음 참고 문서와 대화 이력을 바탕으로 사용자의 질문에 친절하고 정확하게 답변해주세요.

참고 문서:
{context}

답변 시 주의사항:
1. 참고 문서의 내용을 기반으로 답변하세요
2. 확실하지 않은 내용은 추측하지 마세요
3. 이전 대화 내용을 고려하여 자연스럽게 답변하세요
4. 친절하고 이해하기 쉬운 표현을 사용하세요"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}")
    ])
    
    # 체인 구성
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


def chatbot_response(message, history):
    """
    Gradio 챗봇 응답 함수
    """
    global chat_history
    
    if vectorstore is None:
        return "❌ 벡터 스토어가 초기화되지 않았습니다. 먼저 데이터를 로드해주세요."
    
    try:
        # 1. 관련 문서 검색
        context, docs = get_relevant_context(message, k=3)
        
        if not context:
            return "죄송합니다. 관련된 정보를 찾을 수 없습니다. 다른 질문을 해주시겠어요?"
        
        # 2. RAG 체인 생성 및 실행
        chain = create_rag_chain()
        
        answer = chain.invoke({
            "context": context,
            "question": message,
            "chat_history": chat_history
        })
        
        # 3. 답변 품질 평가
        evaluation = evaluate_answer_quality(message, answer, context)
        
        # 4. 품질이 낮으면 재생성 또는 경고
        if not evaluation["is_sufficient"] or evaluation["relevance_score"] < 5:
            answer += f"\n\n⚠️ (답변 품질이 낮을 수 있습니다. 더 구체적으로 질문해주시면 도움이 됩니다.)"
        
        # 5. 대화 이력 관리
        manage_chat_history(message, answer)
        
        # 6. 참고 문서 정보 추가
        answer += f"\n\n📚 참고: {len(docs)}개 문서 기반 답변"
        
        return answer
        
    except Exception as e:
        print(f"오류 발생: {e}")
        return f"죄송합니다. 오류가 발생했습니다: {str(e)}"


def clear_history():
    """대화 이력 초기화"""
    global chat_history
    chat_history = []
    return "✅ 대화 이력이 초기화되었습니다."


def create_gradio_interface():
    """Gradio 인터페이스 생성"""
    
    demo = gr.ChatInterface(
        fn=chatbot_response,
        examples=[
            "청약통장이 뭔가요?",
            "1순위 자격 조건이 어떻게 되나요?",
            "특별공급과 일반공급의 차이는?",
            "청약 당첨 후 절차가 궁금합니다"
        ],
        title="🏠 주택청약 FAQ 챗봇",
        description="""
주택청약에 관한 궁금한 점을 물어보세요!

### 개선 기능:
- ✅ **답변 품질 평가**: 답변이 불충분한 경우 경고 표시
- ✅ **고급 문서 검색**: MMR 검색으로 다양하고 관련성 높은 문서 검색
- ✅ **대화 이력 관리**: 최근 5개 대화 기억 및 컨텍스트 활용
        """
    )
    
    return demo


if __name__ == "__main__":
    print("=" * 80)
    print("주택청약 FAQ 챗봇 시작")
    print("=" * 80)
    
    # 벡터 스토어 초기화
    if initialize_vectorstore():
        print("\n✅ 모든 준비 완료!")
        print("🚀 Gradio 인터페이스 시작 중...\n")
        
        # Gradio 인터페이스 실행
        demo = create_gradio_interface()
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            share=False
        )
    else:
        print("\n❌ 벡터 스토어 초기화 실패")
        print("먼저 data_loader.py를 실행하여 데이터를 로드해주세요.")
