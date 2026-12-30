# easy-torch-trainer

3종 이너 하네스(Codex CLI · Claude Code · Antigravity CLI `agy`) 애그노스틱 **범용 GPU 모델 학습 워커 에이전트** 스켈레톤 + 실행 코어.

## 핵심 특징

- **단독 기동 기본 · 오케스트레이터 동적 연결**: 초기화 시 실행 모드를 고정하지 않고 기본 단독 기동하며, 오케스트레이터가 연결될 때만 `orchestrated`로 동작한다. 데이터셋은 `nas` | `custom` 2종 경로에서 Full/Chunk를 자동 판별한다(`custom`만 다음 청크 수신 후 이전 청크 삭제, `nas`는 삭제 금지).
- **하드웨어 스캔 기반 `build_method` 계약**: `docker info` 통과 시 `docker` 우선, 불가 시 `manifest.yaml`에 `native`(venv)로 고정하고 Docker 경로를 fail-closed 차단한다.
- **노드 블랙박스(호스트 안전체계) 멱등성**: `easy-vllm-simulator` 등 동일 GPU 노드의 타 에이전트가 이미 OOM·열·전력 모니터링을 설치했다면 충돌 없이 `already_installed`로 건너뛴다.
- **2+1 스킬 계층**: 공통 7종 + 선택 2종(`skill-activation.yaml`) + 오케스트레이터 지시용 커스텀 레시피 슬롯.

## 빠른 시작

1. 최초 클론 직후 3종 이너 하네스 자율 실행 설정(Auto / YOLO / agy-gate)을 초기화한다:
   ```bash
   bash scripts/init_harness.sh
   ```
2. 이 저장소 루트에서 선호하는 이너 하네스로 대화 세션을 연다:
   ```bash
   bash scripts/e2e.sh agy      # 또는 agy (agy-gate 훅 자동 적용)
   bash scripts/e2e.sh claude   # claude --permission-mode auto
   bash scripts/e2e.sh codex    # codex YOLO full-access
   ```
3. 에이전트가 미테라포밍 상태를 감지하면 온보딩 인터뷰(토폴로지·`build_method`·호스트 안전체계·NAS/모델·데이터셋 루트 경로)를 진행한다.
3. 하드웨어 스캔(승인 후):
   ```bash
   python3 scripts/scan_node.py --topology single --write-manifest
   ```
4. 정적 계약 확인:
   ```bash
   python3 scripts/check_project_contract.py
   ```
5. 학습 이미지 빌드(NGC PyTorch 기반, 최초 1회):
   ```bash
   python3 -m scripts.container build
   ```
6. 프리플라이트 → 학습 → 허깅페이스 표준 폴더로 내보내기 → 기능 검사:
   ```bash
   python3 -m scripts.pipeline --config output/<run_id>/run.yaml --validation <validation.jsonl>
   ```
   한 단계만 따로 실행할 때:
   ```bash
   python3 -m trainer.cli preflight --config <run.yaml> --validate-only --json
   python3 -m scripts.container run -- python3 -m trainer.cli train --config <run.yaml>
   python3 -m scripts.container run -- python3 -m trainer.cli export --base <원본> --adapter <output_dir>/final --output models/<이름>
   python3 -m scripts.container run -- python3 -m trainer.cli evaluate --model models/<이름> --data <validation.jsonl>
   ```
7. GitHub 푸시(작성자 확인 → 커밋 → 계획 확인 → 사용자 승인 → 실행). `envs/.env`의 `GIT_PAT_TOKEN`을 먼저 쓰고, 없으면 이 컴퓨터의 git 인증을 쓴다:
   ```bash
   python3 -m scripts.publish --identity   # 커밋 전. 이름과 이메일은 --name, --email로 준다
   python3 -m scripts.publish
   python3 -m scripts.publish --approved
   ```
