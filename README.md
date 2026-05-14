# Streamlit AI 이동약자 경로 추천

## 실행 방법
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 배포 시
Streamlit Community Cloud의 Secrets에 아래를 넣으세요.

```toml
OPENAI_API_KEY = "YOUR_OPENAI_KEY"
ORS_API_KEY = "YOUR_ORS_KEY"
```

## 이번 수정 내용
- 결과 글자가 어둡게 보이도록 고정
- AI 결론 형식을 원래 코랩의 1~5번 형식에 맞춤
- 마이크 입력 시 전사 실패/빈 결과에 대한 안내 추가
- 결과는 세션에 저장되어 화면에 계속 표시됨
