# 문서발행규칙

## 1. 역할별 폴더와 Git 분류

- `docs/{interview,plan,devlog,checklist}/doc_gen_guide.md`만 Git으로 추적·배포한다.
- 실제 과업 문서는 같은 폴더에 생성하고 `.gitignore`로 로컬 보관한다.

## 2. 명명과 frontmatter

- 파일명: `<YYMMDDHH>_<한글제목>.md` (Asia/Seoul 시각, 동일 시간대 충돌 시 `<YYMMDDHH_MM_SS>_<한글제목>.md`).
- 공통 `task_id`와 `document_type`, `title`, `status`, `created`, `updated`, `related_*`(저장소 상대 경로)를 frontmatter에 둔다.
- 사건 경위는 `devlog`에만, 현재 판정은 `checklist`에만 적는다. 큰 학습 로그는 복사하지 않고 원시 로그 파일 경로를 참조한다.

## 3. 위키 입고

문서를 발행·갱신한 작업 안에서 로컬 `wiki-desk` 동기화를 수행해 근거 포인터를 최신으로 유지한다.
