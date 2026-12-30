# 하네스규칙

## 1. 3종 이너 하네스 애그노스틱 계층

`easy-torch-trainer`의 아우터 하네스(`AGENTS.md`, `rules/`, `skills/`, `schemas/`, `manifest.template.yaml`)는 하네스 중립 정본이다.

| 이음매 | 정본 | Codex CLI | Claude Code | Antigravity CLI (`agy`) |
|---|---|---|---|---|
| 진입 지침 | `AGENTS.md` | `AGENTS.md` 자동 발견 | `CLAUDE.md` = `@AGENTS.md` | `AGENTS.md` 자동 발견 |
| 공통 스킬 (7종) | `skills/<name>/` | `.agents/skills/<name>` 상대 심볼릭 링크 | `.claude/skills/<name>` 상대 심볼릭 링크 | `.agents/skills/<name>` 상대 심볼릭 링크 공유 |
| 선택 스킬 (2종) | `skills/<name>/` + `skill-activation.yaml` | 전역 링크 금지 · 정본 온디맨드 로드 | 전역 링크 금지 · 정본 온디맨드 로드 | 전역 링크 금지 · 정본 온디맨드 로드 |
| 로컬 설정 | 비추적 | `.codex/config.toml` | `.claude/settings.local.json` | `.agents/agy-settings.local.json` |

- 하네스를 전환해도 과업·승인·체크포인트는 이어받되, 네이티브 세션 ID는 하네스 간 재사용하지 않는다.
- 저장소 외부 경로를 가리키는 심볼릭 링크는 금지한다(공개 배포 자기완결성 보장).

## 2. 역할 판정 (호출 형태 기반 동적 판정 · manifest 고정 금지)

- `easy-torch-trainer`는 기본적으로 단독 기동이 가능하며, `manifest.yaml`에 `standalone` / `orchestrated` 중 하나를 고정하지 않는다.
- 사용자가 직접 대화 세션을 열면(오케스트레이터 미연결) `standalone` 모드(로컬 정책 자율 보정)로 동작한다.
- 상위 오케스트레이터가 `worker-agent-control`(headless)로 연결·호출하면 그 호출에 한해 `orchestrated` 모드(게이트 기반 진행 + 평면 2 보정 상신)로 동작한다.

## 3. 공통 금지선 (하네스 무관 사용자 승인 필수)

- 원격 발행(`git push`, 4절의 절차), 이력 파괴(`reset --hard`, `clean -f`, force push).
- 작업 공간 밖 쓰기, 무인 모델/데이터 다운로드, `build_method: native` 환경에서의 Docker 실행.
- 기존 설치된 노드 블랙박스(호스트 안전체계)의 무단 덮어쓰기(멱등성 확인 후 `already_installed` 건너뜀).

## 4. 원격 발행 절차

푸시는 `scripts/publish.py`로만 한다. `git push`를 직접 부르지 않는다.

1. 커밋하기 전에 `python3 -m scripts.publish --identity`로 작성자를 정한다. 사용자가 이름이나 이메일을 알려 주었으면 `--name "<이름>" --email "<이메일>"`을 붙인다.
2. `python3 -m scripts.publish`로 계획(원격, 브랜치, 커밋 수, 커밋하지 않은 변경, 작성자 이름과 이메일, 인증 방식)을 확인해 사용자에게 보여 준다.
3. 사용자가 그 푸시를 승인하면 같은 명령에 `--approved`를 붙인다. 승인은 그 푸시 1회에만 유효하다.

스크립트가 정하는 것:

- **인증 순서**: `envs/.env`에 `GIT_PAT_TOKEN`이 있고 원격이 GitHub이면 토큰으로 푸시한다(원격 주소가 SSH여도 HTTPS로 바꿔 보낸다). 토큰이 비어 있거나 다른 호스트이면 이 컴퓨터의 git 인증(HTTPS 자격 증명 또는 SSH 키)을 쓴다. 토큰은 명령줄, 원격 주소, git 설정에 남기지 않는다.
- **작성자**: 아래 순서로 정하고 이 저장소의 git 설정에만 적는다.
  1. 사용자가 알려 준 이름과 이메일
  2. 이미 설정된 git config 값
  3. 둘 다 없고 토큰으로 푸시하면 기본값 `Outis <outis@noreply.invalid>`. Outis는 오디세우스가 키클롭스에게 댄 이름으로 "아무도 아니다"라는 뜻이다. 빠진 항목만 채운다.
  4. 둘 다 없고 HTTPS·SSH로 푸시하면 거부한다.
- **거부 조건**: 원격이나 커밋이 없음, 원격 주소에 토큰이 들어 있음, 추적하지 않기로 한 파일이 커밋됨, 아직 발행하지 않은 커밋(지운 내용 포함)에 `envs/.env`의 값이나 알려진 형식의 키가 들어 있음.
- **덮어쓰기 금지**: 원격에 이쪽에 없는 커밋이 있으면 실패로 끝낸다. 강제 푸시 기능은 없다.

공개 저장소에서는 커밋의 이름과 이메일을 누구나 볼 수 있다. 사용자가 알려 준 적 없는 개인 이메일이 계획에 보이면 푸시하기 전에 그 사실을 알리고 묻는다. 에이전트가 이름을 지어내거나 GitHub 형식의 noreply 주소를 추측해 쓰지 않는다. 다른 사람의 계정으로 표시될 수 있다.

## 5. 3종 이너 하네스 자율 실행 (Auto / YOLO / agy-gate)

최초 클론 뒤 저장소 루트에서 `bash scripts/init_harness.sh`를 한 번 실행하면, Git에서 제외된 로컬 자율 실행 설정 4종(`.codex/config.toml`, `.claude/settings.local.json`, `.agents/agy-settings.local.json`, `.agents/hooks.json`)이 생성된다. 파괴적 Git 명령(`reset --hard`, `push --force`, `clean -f`, `branch -D`)과 전역 설정 쓰기는 공통 금지선(`.claude/settings.json` · `.agents/agy-settings.local.json`)으로 유지된다.

- **Claude Code (auto mode)**: `claude --permission-mode auto` (또는 `bash scripts/e2e.sh claude`)
- **Codex CLI (YOLO mode)**: `codex` (`.codex/config.toml` 자동 적용, 또는 `bash scripts/e2e.sh codex`)
- **Antigravity CLI (`agy`)**: `agy` (`.agents/hooks.json`의 `scripts/agy_gate.py`가 `.agents/agy-settings.local.json`을 적용, 또는 `bash scripts/e2e.sh agy`)
