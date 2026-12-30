# easy-torch-trainer 프로젝트 지침

이 파일은 모든 이너 하네스(Codex CLI, Claude Code, Antigravity CLI `agy`)가 공통으로 읽는 정본 진입 지침이다. Codex와 `agy`는 이 파일을 직접 읽고, Claude Code는 `CLAUDE.md`를 통해 읽는다.

> **목적**: 임의 사용자 GPU 환경에서 PyTorch·Hugging Face Transformers/TRL·NVIDIA 학습 도구를 활용해 **대상 모델의 학습을 안정적이고 GPU 효율 높게 수행·관측·보정**하는 이식 가능한 범용 학습 에이전트다.
> - 기본적으로 **단독 기동(`standalone`)**으로 동작하며, 상위 오케스트레이터 에이전트가 연결(호출)하면 그 호출에 한해 **오케스트레이션 기동(`orchestrated`)**으로 자동 동작한다. 초기화(`manifest.yaml`)에서 한쪽 모드를 고정하지 않는다.

작업을 시작하거나 긴 작업을 재개할 때 다음 세 헌장을 먼저 읽는다.
- [작업수행규칙](rules/workflow.md): 학습 단계, 자율 보정 2평면, 프리플라이트·게이트, 중단·재개.
- [문서발행규칙](rules/docs.md): 역할별 문서 4종, `task_id`·링크, 명명·갱신, 위키 입고.
- [하네스규칙](rules/harness.md): 3종 이너 하네스 애그노스틱 어댑터, 공통/선택 스킬 2원화, 권한·금지선.

## 불변식

1. **3종 이너 하네스 애그노스틱(기저 레이어)**: 헌장(`rules/`), 정본 스킬(`skills/`), 매니페스트(`output/<topology>/manifest.yaml`), 실행 코어(`trainer/`)는 하네스 중립 경로에만 둔다. 하네스별 폴더(`.agents/`, `.claude/`, `.codex/`)에는 발견용 상대 심볼릭 링크와 로컬 설정만 둔다.
2. **테라포밍 선행 및 능동 온보딩**: `output/<topology>/manifest.yaml`이 없거나 `terraforming.complete != true`이면, 에이전트는 학습 착수 전에 온보딩(하드웨어·토폴로지·`build_method`·호스트 안전체계·NAS/모델·데이터셋 확보 모드 인터뷰 및 승인 후 스캔)을 능동 제안한다. 무단 스캔·무단 다운로드는 금지한다.
3. **실행 방식(`build_method`) 스캔 계약**:
   - 하드웨어 스캔 시 `docker info`가 통과하면 **`docker`를 우선**한다(`build_method: docker`, `docker_capable: true`).
   - Docker가 불가능하고 Python venv만 가능하면 `output/<topology>/manifest.yaml`에 **`build_method: native`, `docker_capable: false`**로 기록하며, 이 상태에서는 **Docker 실행 경로를 fail-closed 차단**한다.
4. **노드 블랙박스(호스트 안전체계) 멱등성 정책**: OOM·열·전력 모니터링(호스트 안전체계)은 `easy-vllm-simulator` 등 동일 GPU 호스트의 타 에이전트와 공존할 수 있다. 설치 전 기존 설치·활성 상태를 먼저 탐지하고, 이미 설치되어 있으면 덮어쓰거나 충돌시키지 않고 `already_installed`로 건너뛴다(`host_safety.idempotent_skip: true`).
5. **모델·데이터 확보 정책 & 무인 다운로드 금지**:
   - `model_source`: `managed`(NAS 모델 루트 `nas_model_path` read-only 마운트) | `ephemeral`(임시 HF 캐시) | `custom`(사용자 지정 모델 루트 `custom_model_path`). 원본 모델 가중치는 read-only로 취급하며, 부재 시 중단·보고 후 사용자 승인을 받아 확보한다. `manifest.yaml`에는 모델·데이터셋 루트 경로(색인 기준 디렉터리)만 기록하고 개별 모델·데이터 목록은 열거하지 않는다.
   - `dataset_source`: **`nas`**(공유 NAS 경로 `nas_dataset_path`) | **`custom`**(로컬·사용자 지정 경로 `custom_dataset_path`) 2종만 지원한다.
     - **Full / Chunk 자동 판별**: 지정된 경로에 적재된 데이터셋이 Full이면 Full 학습을 수행하고, Chunk이면 현재 청크 학습·체크포인트 게이트 통과 후 다음 데이터 청크를 요청한다(초기화 시 Full/Chunk를 고정 선택하지 않는다).
     - **이전 청크 삭제(GC) 정책**: `custom` 경로에서는 **다음 청크를 수신한 뒤 이전 청크를 삭제**해 로컬 디스크를 확보한다. `nas` 경로에서는 **이전 데이터를 절대 삭제하지 않는다**.
   - **Hidden-State 불변식**: 텍스트 JSONL과 Hidden-State를 분리한다. 보조 모듈(DFlash/MTP)의 중간층 Hidden-State는 디스크에 수십 TB로 적재하지 않고 GPU 내부 온라인 추출·즉시 폐기(디스크 0 TB)를 기본으로 한다.
6. **프리플라이트 & First-Step Health Check 의무화**: 본 학습 실행 전 반드시 CPU-only `python3 -m trainer.cli preflight --config <cfg> --validate-only`를 통과하고, 착수 직후 첫 유효 옵티마이저 스텝(`TRAIN_STEP`)의 유한 loss·pre-clip grad_norm·supervised_tokens > 0을 확인한다.
7. **자율 보정 2평면 경계**:
   - **평면 1 (의미론 불변 · 항상 워커 자율)**: `micro_batch_size` ↓ + `grad_accum` ↑(유효 토큰 배치 유지), `gradient_checkpointing(use_reentrant=False)`, dataloader `num_workers`/`pin_memory`/prefetch, `packing`/`padding_free`/`use_liger_kernel`, NaN/Inf 스텝의 갱신 폐기(직전 정상 상태 유지, 상한 내).
   - **평면 2 (의미론 변경 · 호출 형태에 따른 동적 분기)**: `learning_rate` 하향, `warmup_ratio` 연장, `max_length`/목적함수/데이터 필터 변경은 단독 기동(`standalone`, 기본)에서 로컬 정책 범위 내 자율 적용+기록, 오케스트레이터 연결 호출(`orchestrated`)에서 안전 경계 중단 + 상위 오케스트레이터에 질문/게이트 JSON 상신.
8. **공통/선택 스킬 2원화 + 커스텀 레시피 슬롯**:
   - 공통 7종(`wiki-desk`, `progress-monitor`, `terraforming_node`, `aihub-dataset`, `pytorch-train-core`, `hf-sft-peft`, `training-observe-recover`)은 `.agents/skills/`·`.claude/skills/`에 상대 심볼릭 링크로 상시 노출한다.
   - 선택 2종(`modelopt-speculative-qat`, `specforge-torchspec`)은 `skill-activation.yaml`에만 등록하고 전역 심볼릭 링크를 절대 두지 않는다(필요 시 정본 `skills/<name>/SKILL.md` 온디맨드 로드).
   - 신규 논문·특수 모델은 [schemas/custom_recipe_contract.md](schemas/custom_recipe_contract.md) 계약에 따라 공통 학습 코어만으로 안전 실행한다.

## Git 분류

- **추적 대상**: `AGENTS.md`, `CLAUDE.md`, `README.md`, `.gitignore`, `manifest.template.yaml`, `skill-activation.yaml`, `rules/`, `schemas/`, `skills/`, `.agents/skills/`, `.claude/skills/`, `trainer/`, `docker/`, `scripts/`, `docs/*/doc_gen_guide.md`, `envs/.env.example`.
- **로컬 비추적**: `output/`, `envs/.env`, `checkpoints/`, `datasets/`, `models/`, `logs/`, `temp/`, `tests/`(이 컴퓨터에서만 쓰는 시험 코드), 로컬 과업 문서(`docs/*/*.md` 중 가이드 제외), `__llm-wiki/` 로컬 인덱스·카드, 하네스별 로컬 설정.
