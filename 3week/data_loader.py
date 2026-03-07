"""
주택청약 FAQ 데이터 로더
- 텍스트 파일에서 Q&A 파싱
- 벡터 스토어에 저장
"""

import os
import re
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# 환경 변수 로드
load_dotenv()

# 임베딩 모델 초기화
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


def parse_faq_file(file_path: str) -> list[Document]:
    """
    FAQ 텍스트 파일 파싱
    형식: Q: 질문\nA: 답변\n\n
    """
    if not os.path.exists(file_path):
        print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
        return []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Q&A 쌍 추출
    qa_pattern = r'Q:\s*(.*?)\s*A:\s*(.*?)(?=\n\nQ:|\Z)'
    matches = re.findall(qa_pattern, content, re.DOTALL)
    
    documents = []
    for i, (question, answer) in enumerate(matches, 1):
        question = question.strip()
        answer = answer.strip()
        
        # Document 생성
        doc = Document(
            page_content=f"질문: {question}\n\n답변: {answer}",
            metadata={
                "source": "housing_faq.txt",
                "question": question,
                "answer": answer,
                "id": i
            }
        )
        documents.append(doc)
    
    return documents


def create_sample_faq_file(file_path: str):
    """샘플 FAQ 파일 생성"""
    sample_content = """Q: 청약통장이 무엇인가요?
A: 청약통장은 주택 청약을 위해 필요한 저축 상품입니다. 주택청약종합저축, 청약저축, 청약예금, 청약부금 등이 있으며, 현재는 주택청약종합저축으로 통합되어 운영되고 있습니다.

Q: 청약 1순위 자격 조건은 무엇인가요?
A: 청약 1순위 자격은 지역별로 다르지만, 일반적으로 청약통장 가입 후 일정 기간(지역별 6개월~2년) 경과, 일정 횟수 이상 납입, 예치금액 충족 등의 조건을 만족해야 합니다. 투기과열지구와 청약과열지역은 2년, 그 외 지역은 6개월 이상 가입 및 납입이 필요합니다.

Q: 특별공급과 일반공급의 차이는 무엇인가요?
A: 특별공급은 신혼부부, 다자녀가구, 노부모부양자, 생애최초 구입자 등 특정 조건을 만족하는 사람들에게 우선 공급하는 제도입니다. 일반공급은 특별공급 이후 남은 물량을 일반 청약자들에게 공급하는 것으로, 가점제와 추첨제로 나뉩니다.

Q: 청약 가점제는 어떻게 계산하나요?
A: 청약 가점은 무주택 기간(32점), 부양가족 수(35점), 청약통장 가입 기간(17점)을 합산하여 최대 84점까지 부여됩니다. 가점이 높을수록 당첨 확률이 높아집니다.

Q: 청약 당첨 후 절차는 어떻게 되나요?
A: 청약 당첨 후에는 당첨자 발표 확인 → 계약 체결 → 중도금 납부 → 잔금 납부 및 입주 순서로 진행됩니다. 당첨자 발표일로부터 일정 기간 내에 계약을 체결해야 하며, 계약금, 중도금, 잔금을 순차적으로 납부해야 합니다.

Q: 생애최초 특별공급이란 무엇인가요?
A: 생애최초 특별공급은 생애 처음으로 주택을 구입하는 무주택 세대주에게 주택을 우선 공급하는 제도입니다. 소득 및 자산 요건을 충족해야 하며, 5년 이상 소득세를 납부한 이력이 있어야 합니다.

Q: 청약통장 예치금은 얼마나 필요한가요?
A: 예치금은 주택 규모에 따라 다릅니다. 전용면적 85㎡ 이하는 지역별로 200만원~300만원, 85㎡ 초과 102㎡ 이하는 300만원~600만원, 102㎡ 초과는 400만원~1,500만원이 필요합니다.

Q: 재당첨 제한이란 무엇인가요?
A: 재당첨 제한은 투기 방지를 위해 일정 기간 동안 다시 청약에 당첨될 수 없도록 하는 제도입니다. 지역과 주택 유형에 따라 제한 기간이 다르며, 일반적으로 투기과열지구는 10년, 청약과열지역은 7년의 제한이 있습니다.

Q: 청약 신청은 어떻게 하나요?
A: 청약 신청은 청약Home 웹사이트(www.applyhome.co.kr) 또는 모바일 앱을 통해 할 수 있습니다. 공인인증서 또는 간편인증으로 로그인 후 원하는 주택의 청약 공고를 확인하고 신청하면 됩니다.

Q: 청약통장 해지하면 불이익이 있나요?
A: 청약통장을 해지하면 그동안 쌓아온 가입 기간과 납입 인정 횟수가 모두 소멸됩니다. 재가입 시 처음부터 다시 시작해야 하므로, 신중하게 결정해야 합니다. 단, 당첨 후 계약을 체결하지 않거나 부적격 당첨된 경우에는 일정 기간 청약 제한을 받을 수 있습니다.
"""
    
    os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else ".", exist_ok=True)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(sample_content)
    
    print(f"✅ 샘플 FAQ 파일 생성 완료: {file_path}")


def load_data_to_vectorstore(file_path: str, persist_directory: str = "./chroma_db"):
    """데이터를 벡터 스토어에 로드"""
    
    # FAQ 파일 파싱
    print(f"📄 FAQ 파일 로드 중: {file_path}")
    documents = parse_faq_file(file_path)
    
    if not documents:
        print("❌ 문서를 찾을 수 없습니다.")
        return False
    
    print(f"✅ {len(documents)}개 문서 파싱 완료")
    
    # 벡터 스토어 생성
    print(f"💾 벡터 스토어 생성 중: {persist_directory}")
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    print(f"✅ 벡터 스토어 생성 완료: {vectorstore._collection.count()}개 문서 저장")
    
    return True


if __name__ == "__main__":
    print("=" * 80)
    print("주택청약 FAQ 데이터 로더")
    print("=" * 80)
    
    # 파일 경로 - 현재 폴더의 housing_faq.txt 사용
    faq_file = "./housing_faq.txt"
    
    # 파일이 없으면 샘플 생성
    if not os.path.exists(faq_file):
        print(f"\n⚠️ FAQ 파일이 없습니다: {faq_file}")
        print("샘플 FAQ 파일을 생성합니다...\n")
        create_sample_faq_file(faq_file)
    
    # 데이터 로드
    print("\n" + "=" * 80)
    if load_data_to_vectorstore(faq_file):
        print("\n✅ 데이터 로드 완료!")
        print("이제 housing_faq_chatbot.py를 실행하여 챗봇을 시작할 수 있습니다.")
    else:
        print("\n❌ 데이터 로드 실패")
