# easy-torch-trainer

> **복잡한 로컬 GPU 모델 학습·관측·복구 절차를 코드에이전트와의 협업으로 위임합니다.**
>
> *3-Harness-Agnostic GPU Training Worker Agent — portable skeleton + 7-step training pipeline + 3-layer active observability & 2-plane recovery.*

---

## 프로젝트가 해결하는 문제

자체 GPU 노드에서 LLM을 파인튜닝하거나 LoRA·SFT를 안정적으로 완주하려면 단순한 학습 스크립트 한 장으로는 부족합니다. 실제 학습 현장에서는 매번 세 가지 난제가 반복됩니다.

1. **환경·메모리 불일치**: PyTorch·CUDA·Transformers·TRL 버전과 GPU 아키텍처, 모델 구조(CausalLM vs VLM 래퍼), `chat_template` 차이, 30B+ 병합 시 호스트 RAM OOM 때문에 실행 자체가 막힙니다.
2. **장기 학습의 무음 붕괴**: 이종 데이터(단답형+서술형 혼합) 배치에서 단순 손실 스파이크 감지가 오탐을 일으켜 학습률(LR)이 붕괴하거나, 열 스로틀링·디스크 고갈·정체(plateau)가 야간 학습 중 감지되지 못한 채 수십 시간이 낭비됩니다.
3. **단독 기동과 분산 오케스트레이션의 괴리**: 단일 GPU PC에서는 혼자 끝까지 학습해야 하고, 상위 오케스트레이터와 연결될 때는 데이터 청크 수신·게이트 승인(`gate_request.json` / `gate_decision.json`)을 지켜야 합니다.

**easy-torch-trainer는 LLM의 훈련과 학습을 잘 수행하도록 보조하는 범용 GPU 학습 워커 에이전트입니다.** `easy-vllm-simulator`가 "최적의 추론 엔진 빌드·서빙"을 전담한다면, `easy-torch-trainer`는 "대상 모델의 안정적인 학습·관측·복구·내보내기"를 전담합니다.

<img src="./assets/skill-ecosystem.svg" alt="easy-torch-trainer 2+1 스킬 생태계 및 7단계 종단간 학습 파이프라인 — 상단의 wiki-desk와 3종 이너하네스(Claude Code, Codex CLI, Antigravity CLI) 위에서 terraforming_node, aihub-dataset, pytorch-train-core, hf-sft-peft, training-observe-recover가 7단계 파이프라인으로 연결되고, 하단의 progress-monitor와 선택 스킬 2종(modelopt-speculative-qat, specforge-torchspec)이 장기 캠페인과 특화 학습을 지원한다" width="100%">

> **핵심 개발 철학**: easy-torch-trainer는 특정 모델에 하드코딩된 학습 스크립트 모음이 아니라 **스켈레톤 + 검증된 학습 코어 + 3계층 관측 하네스**입니다. 저장소를 클론해 에이전트를 실행하면 사용자의 GPU·스토리지 환경을 스캔해 `manifest.yaml` 계약서를 만들고, 7단계 파이프라인(`preflight → fit → evaluate_base → train → resume → export → evaluate`)으로 재현 가능한 학습과 표준 Hugging Face 모델 병합·기능 평가까지 완주합니다.

### 2+1 스킬 계층 한눈에 보기

| 계층 | 이름 | 핵심 역할 |
|---|---|---|
| **공통 · 설치 (1종)** | `terraforming_node` | HW 스캔 → `manifest.yaml` 단일 계약서 작성, `docker \| native` fail-closed 확정, 기존 노드 블랙박스 멱등성 확인 + Layer-0 `training_hw_monitor` 등록, `nas \| custom` 루트 경로 인터뷰 |
| **공통 · 데이터 (1종)** | `aihub-dataset` | AI Hub 공식 카탈로그 조회·의존성 `doctor` 점검·사용자 승인 게이트 다운로드(원시 학습 데이터 직접 열람 금지) |
| **공통 · 학습 코어 (2종)** | `pytorch-train-core` · `hf-sft-peft` | NGC PyTorch 컨테이너/venv 실행, VLM/CausalLM 자동 분기, `chat_template` 폴백, LoRA/Full SFT 학습, 원자적 체크포인트·재개 검증, 저메모리 샤드 스트리밍 LoRA 병합(`export`) 및 기능 검사(`evaluate`) |
| **공통 · 관측·복구 (1종)** | `training-observe-recover` | Layer 1 — 5상태 수렴 분류, 복합 스파이크·`LR_COLLAPSE_GUARD`, 2평면 자율 보정, 장기 학습 주기 워치독(`schedule` cron · GREEN/YELLOW/RED), W&B 선택 추적 |
| **공통 · 캠페인 (1종)** | `progress-monitor` | Layer 2 — 다중 실험·청크 캠페인의 셀(cell)·단계(phase) 관리, 게이트 단일 실행, 반복 실패 상한 `ESCALATE` |
| **공통 · 근거 서고 (1종)** | `wiki-desk` | 과거 실험·승인·실패 이력 원문 위치(`path:start-end`) 조회 및 문서 입고 |
| **선택 스킬 (+2종)** | `modelopt-speculative-qat` · `specforge-torchspec` | `skill-activation.yaml`로 필요 시 활성화하는 특화 학습(Draft 모델·Speculative Decoding·QAT/PTQ) |
| **확장 슬롯 (+1)** | 오케스트레이터 커스텀 레시피 | 상위 오케스트레이터가 신규 논문·특수 아키텍처 레시피를 지시할 때 수용하는 작업 슬롯 |

---

## 0. 이너 하네스 에그노스틱 정책 — Claude Code · Codex CLI · Antigravity CLI

easy-torch-trainer는 특정 코드에이전트 제품에 종속되지 않습니다. 이 저장소가 제공하는 것은 사람이 설계한 **아우터 하네스(outer harness)** — 헌장(`AGENTS.md`·`rules/`), 2+1 스킬, `manifest.yaml` 계약, 학습·관측 코어(`scripts/`·`trainer/`) — 이며, 그 위에서 명령을 실행하는 **이너 하네스(inner harness)** 는 교체 가능한 실행기입니다.

| 구분 | 아우터 하네스 (이 저장소 · 단일 정본) | 이너 하네스 (교체 가능 · 실행 도구) |
|---|---|---|
| 구성 요소 | `AGENTS.md` · `rules/{workflow,docs,harness}.md` · `skills/` · `scripts/` · `trainer/` · `manifest.yaml` | `Claude Code` · `Codex CLI` · `Antigravity CLI (agy)` |
| 권위 | 학습 절차 · 안전 경계 · 승인 · 검증 근거의 **단일 정본** | 진입문서 · 스킬 발견 · 로컬 권한 · 세션의 **어댑터** |
| 전환 방식 | 과업·체크포인트·`pipeline.json` 상태 유지 | 어댑터 교체만으로 동일 과업 이어받기 |

### 3종 이너하네스 권한 해제 및 동기화 방법

최초 클론 직후 1회 `bash scripts/init_harness.sh`를 실행하면 3종 이너 하네스의 로컬 자율 실행 권한과 위험 명령 금지선(`rm`, `git push --force`, `git reset --hard`, `/etc`·`.agents` 쓰기 차단 등)이 동일한 정책으로 동기화됩니다. Antigravity CLI(`agy`)는 `.agents/hooks.json`에 등록되는 `scripts/agy_gate.py` `PreToolUse` 훅이 `.agents/agy-settings.local.json`을 직접 판정하므로 별도 플래그 없이 `agy`만 실행해도 자동 승인과 금지선이 함께 동작합니다.

<img src="./assets/harness-permission-sync.svg" alt="easy-torch-trainer 3종 이너하네스 권한 해제 및 동기화 명령 — init_harness.sh 1회 초기화 후 agy, claude --permission-mode auto, codex, scripts/e2e.sh 실행 흐름" width="100%">

```bash
bash scripts/init_harness.sh        # 최초 1회 — 3종 권한·agy_gate 훅 생성
agy                                 # Antigravity CLI — 옵션 없이 자동 승인
claude --permission-mode auto       # Claude — auto 모드 (금지선 유지)
codex                               # Codex — YOLO 권한 자동 적용
bash scripts/e2e.sh agy             # 표준 런처 (agy | claude | codex)
```

| 이너 하네스 | 진입문서 | 스킬 링크 | 로컬 권한 / 훅 | 권장 실행 |
|---|---|---|---|---|
| **Claude Code** | `CLAUDE.md` (`@AGENTS.md`) | `.claude/skills/` | `.claude/settings.json` · `.claude/settings.local.json` | `claude --permission-mode auto` |
| **Codex CLI** | `AGENTS.md` | `.agents/skills/` | `.codex/config.toml` | `codex` |
| **Antigravity CLI (`agy`)** | `AGENTS.md` | `.agents/skills/` | `.agents/agy-settings.local.json` · `.agents/hooks.json` (`agy_gate.py`) | `agy` 또는 `bash scripts/e2e.sh agy` |

---

## 1. 설치 스킬 — `terraforming_node` (환경 스캔 · 계약서 · 안전체계)

저장소를 클론하고 이너 하네스를 열면, 에이전트가 `output/<topology>/manifest.yaml` 부재를 감지해 온보딩 인터뷰와 하드웨어 스캔(`scripts/scan_node.py`)을 수행합니다.

- **실행 방식(`build_method`) fail-closed 계약**: `docker info`가 통과하면 **`docker` (`docker_capable: true`)를 우선 선택**합니다. Docker가 불가한 환경에서는 **`native` (`docker_capable: false`)** 로 고정하고 이후 Docker 실행 경로를 fail-closed 차단합니다.
- **노드 블랙박스 멱등성 + Layer-0 HW 관측 공존**: 같은 GPU 호스트에 `easy-vllm-simulator`가 설치한 호스트 안전체계(`earlyoom`, `systemd-oomd`, `evs-host-watchdog` 등)가 이미 있으면 덮어쓰지 않고 `idempotent_skip: true`로 건너뜁니다. 이와 함께 OS 블랙박스와 충돌하지 않는 무-sudo 학습 전용 실시간 HW 관측 설정(`host_safety.training_hw_monitor`)을 `manifest.yaml`에 기록합니다.
- **루트 색인 포인터 원칙**: 모델(`nas_model_path` / `custom_model_path`)과 데이터셋(`nas_dataset_path` / `custom_dataset_path`)은 **단일 루트 디렉터리 포인터만 기록**합니다. 개별 모델명이나 데이터셋 파일 목록을 `manifest.yaml`에 열거하지 않으며, 매 실행 시 루트 아래를 동적으로 색인합니다.

```yaml
# output/single/manifest.yaml 핵심 발췌
topology: single
build_method: docker                  # docker(우선) | native(docker fail-closed)
docker_capable: true
host_safety:
  installed: true
  idempotent_skip: true               # 기존 OS 블랙박스 감지 시 중복 설치 금지
  training_hw_monitor:                # Layer-0 무-sudo 학습 전용 실시간 HW 관측
    enabled: true
    interval_sec: 30
    temp_warn_c: 88
    temp_crit_c: 92
    disk_warn_gib: 100
    disk_crit_gib: 30
    host_ram_warn_mib: 4096
    host_ram_crit_mib: 1024
model_source: custom                  # managed(NAS) | custom | ephemeral
custom_model_path: "/path/to/models"  # 개별 모델 열거 금지 · 루트 경로만 기록
dataset_source: custom                # nas | custom (Full/Chunk 자동 판별)
custom_dataset_path: "/path/to/train_dataset"
```

---

## 2. 학습 실행 코어 — `pytorch-train-core` · `hf-sft-peft` · `aihub-dataset`

`scripts.pipeline`은 단일 명령으로 아래 **7단계 종단간 파이프라인**을 실행하고 `output/<run_id>/pipeline.json`에 각 단계의 결과·코드 해시·로그 경로를 기록합니다. 이미 통과한 단계는 건너뛰므로 중단 후 같은 명령으로 이어갈 수 있습니다.

| 단계 | 실행 모듈 | 핵심 역할 및 안전 장치 |
|---|---|---|
| **1. `preflight`** | `trainer/preflight.py` | CPU-only 사전 검증(`--validate-only`): 매니페스트, `build_method`, 경로, 디스크, 체크포인트 모드(`scratch` \| `warm_start` \| `resume`), 무인 다운로드 차단 |
| **2. `fit`** | `trainer/sft_runner.py` | 데이터셋에서 가장 긴 문항으로 3스텝 실측 학습해 실제 VRAM 상한과 `dropped_samples == 0` 확인 |
| **3. `evaluate_base`** | `trainer/evaluate.py` | 학습 전 원본 모델의 기준 손실(`answer_loss`)과 생성 품질(`finished`, `repeating`, `mean_overlap`) 측정 |
| **4. `train`** | `trainer/sft_runner.py` + `scripts/hw_watchdog.py` | 본 학습 실행. `hw_watchdog` 백그라운드 HW 샘플링 + `HealthCheck` 매 스텝 관측·2평면 보정·원자적 체크포인트 커밋 |
| **5. `resume`** | `trainer/sft_runner.py` + `scripts/pipeline.py` | 중간 체크포인트에서 실제 재개해 공통 스텝 평균 손실(`max(0.02 * \|mean\|, 0.01)`) 일치로 복구 가능성 증명 |
| **6. `export`** | `trainer/export.py` | **샤드별 FP32 스트리밍 LoRA 병합**(`_streaming_lora_merge`): 33B 모델도 호스트 RAM ~5 GB 피크로 병합해 64 GB RAM 호스트에서 OOM 없이 표준 HF 폴더 출력 |
| **7. `evaluate`** | `trainer/evaluate.py` | 병합 완료 모델의 손실 개선과 실제 생성 결과 검증 (**vLLM 추론 서빙 검증은 `easy-vllm-simulator` 영역으로 분리**) |

### 모델·데이터 범용성 장치
- **CausalLM / VLM 래퍼 자동 분기 (`trainer/model_loader.py`)**: `EXAONE-4.5-33B`(`Exaone4_5_ForConditionalGeneration`)처럼 VLM 래퍼로 패키징된 모델도 `AutoModelForImageTextToText`와 `text_config.dtype` 폴백으로 자동 로드합니다.
- **`chat_template` 자동 폴백 (`trainer/sft_runner.py`)**: 토크나이저 템플릿에 `{% generation %}` 태그가 없으면 `messages`를 `prompt`/`completion`(`completion_only_loss=True`) 형식으로 자동 변환해 `supervised_tokens == 0` 사고를 방지합니다.
- **AI Hub 데이터셋 연동 (`aihub-dataset`)**: 스킬 활성화 시 `scripts/aihub_catalog.py doctor`로 Python/Java 17+ 의존성을 먼저 점검하고, dry-run 계획을 사용자에게 제시해 승인받은 뒤에만 `scripts/fetch_aihub.py`로 다운로드합니다. 다운로드한 원시 데이터 파일은 에이전트가 직접 열람하지 않습니다.

---

## 3. 3계층 학습 관측 · 수렴 보정 · 능동 워치독

장기 학습에서 가장 치명적인 사고는 "프로세스는 살아 있지만 학습률이 붕괴하거나 열 스로틀링·정체에 빠져 수십 시간을 허비하는 것"입니다. easy-torch-trainer는 이를 막기 위해 **3계층 관측 체계**와 **2평면 자율 보정**을 결합합니다.

<img src="./assets/observability-3layer.svg" alt="easy-torch-trainer 3계층 능동 학습 관측 및 2평면 자율 보정 아키텍처 — Layer 0 hw_watchdog.py, Layer 1 training-observe-recover의 5상태 수렴 분류와 LR_COLLAPSE_GUARD, Layer 2 progress-monitor, 그리고 우측 장기 학습 주기 워치독 GREEN/YELLOW/RED 대응 규칙" width="100%">

### 3-1. Layer 0 — 학습용 실시간 HW 워치독 (`scripts/hw_watchdog.py`)
- `scripts.pipeline`의 `train` 단계 동안 백그라운드 데몬 스레드로 동작하며, GPU 온도·전력·`hw_thermal_slowdown`·VRAM·호스트 RAM 여유·실제 체크포인트 `output_dir` 파티션의 디스크 여유를 `output/<run_id>/hw_telemetry.jsonl`에 기록합니다.
- `manifest.yaml`의 `host_safety.training_hw_monitor.enabled: false`로 끌 수 있으며, `sudo` 없이 기존 OS 블랙박스와 충돌 없이 공존합니다.

### 3-2. Layer 1 — 5상태 수렴 분류 · 복합 스파이크 · `LR_COLLAPSE_GUARD` (`trainer/safety.py` · `health.py`)
- **실시간 텔레메트리**: 매 로깅 스텝·개입·체크포인트마다 `<output_dir>/telemetry.jsonl`에 구조화 지표를 기록하고, 각 `checkpoint-<N>/health.json`에 `convergence_state`, `interval_mean_loss`, `cumulative_lr_factor`, `lr_reductions`를 저장합니다.
- **5상태 수렴 모델 (`convergence_state`)**: `converging` · `plateau` · `spiking` · `diverging` · `lr_collapsed`. 재시작 후 정상 스텝을 관측하면 `diverging`에서 `converging`으로 복귀합니다.
- **복합 스파이크 판정**: `loss > max(ema * 2.0, ema + 0.35)` **AND** (`pre_clip_grad_norm > 2.5 * ema_grad_norm` OR `loss > ema + 1.0`). 이종 데이터 혼합 배치에서 `grad_norm`이 정상인 도메인 전환으로 인한 오탐을 차단합니다.
- **`LR_COLLAPSE_GUARD`**: 누적 LR 하향이 `max_lr_reductions=3` 또는 `cumulative_lr_factor < 0.125`에 도달하면(`go_back=True` 롤백 경로 포함) `standalone` 모드에서도 즉시 안전 체크포인트를 저장하고 `gate_request.json`으로 중단(HITL)합니다. 사용자가 `gate_decision.json`으로 승인해 재개하면 붕괴 래치와 LR 카운터를 초기화해 새 예산을 적용합니다.
- **2평면 자율 보정**:
  - **평면 1 (의미론 불변 · 항상 자율)**: `CUDA OOM` 시 `micro_batch` ↓ + `grad_accum` ↑(유효 배치 보존), `gradient_checkpointing(use_reentrant=False)`, NaN/Inf 스텝 갱신 폐기(최대 3회).
  - **평면 2 (의미론 변경 · 동적 분기)**: LR 하향·롤백 재시작. `standalone`에서는 상한 내 자율 적용 후 사후 브리핑·`devlog` 기록, 상한 초과 시 HITL. `orchestrated`에서는 즉시 `gate_request.json` 상신 후 승인 대기.

### 3-3. 장기 학습 능동 워치독 & Layer 2 (`progress-monitor`)
- 예상 소요 시간 **1시간 이상** 또는 **`max_steps >= 500`** 인 장기 학습에서는 에이전트가 주기 워치독(`schedule` cron)을 등록해 `telemetry.jsonl` · `health.json` · `hw_telemetry.jsonl` 3종을 감사하고 **GREEN**(유지·마일스톤 보고) / **YELLOW**(보정 후 안정화 사후 보고) / **RED**(즉시 안전 중단 + HITL 호출)로 능동 대응합니다.
- **W&B 실험 추적 (선택)**: 기본값 `report_to: none`. `envs/.env`의 `WANDB_API_KEY`가 있을 때만 지표·HW 수치·설정만 전송하며 콘솔 출력·코드·git 상태·호스트명·가중치는 `trainer/tracking.py`가 강제 차단합니다. 복구 판정의 정본은 항상 로컬 로그입니다.

---

## 4. 단독 기동 vs 오케스트레이터 동적 연결

- **단독 기동 (`standalone`, 기본)**: 사용자가 직접 GPU 노드에서 세션을 열어 전체 데이터셋(Full)으로 처음부터 끝까지 학습·병합·평가합니다.
- **오케스트레이터 연결 (`orchestrated`, 동적)**: 상위 오케스트레이터가 작업을 위임할 때만 활성화됩니다. 데이터셋 경로(`nas` | `custom`) 안의 레이아웃(Full vs Chunk)을 자동 판별하며, 청크 완료 후 다음 청크를 요청합니다. **`custom` 로컬 경로만** 다음 청크 수신이 완료된 뒤 이전 청크를 삭제해 디스크를 확보하고, **`nas` 공유 경로는 절대 삭제하지 않습니다.**

---

## 5. 빠른 시작 · 실증 이력 · GitHub 발행

### 빠른 시작

```bash
# 1) 최초 1회: 3종 이너하네스 권한 동기화 및 agy_gate 훅 설치
bash scripts/init_harness.sh

# 2) 선호하는 이너하네스 실행 (온보딩 인터뷰 및 HW 스캔 진행)
agy                                # 또는 claude --permission-mode auto / codex

# 3) 하드웨어 스캔(승인 후) 및 프로젝트 계약 검사
python3 scripts/scan_node.py --topology single --write-manifest
python3 scripts/check_project_contract.py

# 4) 학습 전용 Docker 이미지 빌드 (NGC PyTorch 26.11 기반, 최초 1회)
python3 -m scripts.container build

# 5) 7단계 종단간 파이프라인 실행
python3 -m scripts.pipeline --config output/<run_id>/run.yaml --validation <validation.jsonl>
```

<details>
<summary>단일 단계별 실행 명령 (preflight / train / export / evaluate)</summary>

```bash
python3 -m trainer.cli preflight --config <run.yaml> --validate-only --json
python3 -m scripts.container run -- python3 -m trainer.cli train --config <run.yaml>
python3 -m scripts.container run -- python3 -m trainer.cli export --base <원본모델> --adapter <output_dir>/final --output models/<이름>
python3 -m scripts.container run -- python3 -m trainer.cli evaluate --model models/<이름> --data <validation.jsonl>
```

</details>

### 실증 이력

| 호스트 / GPU | 모델 / 방식 | 검증 결과 |
|---|---|---|
| **RTX PRO 6000 (96 GB VRAM · 62.4 GB RAM)** | `EXAONE-4.5-33B` (64 GB VLM 래퍼) · LoRA 20스텝 종단간 스모크 (`9eaeb47`) | 7단계 **ALL PASS** · `export` 1,064/1,064 텐서 232.5s(OOM 0) · `answer_loss` `3.2949 → 0.1207` (-96.3%) · `mean_overlap` `0.0839 → 0.9054` (10.8×) |
| **RTX PRO 6000 (96 GB VRAM)** | `EXAONE-4.5-33B` 한국어 법률·행정 통합본 (`checkpoint-4250`, ~13.6만 건) | `answer_loss` `2.2702 → 0.7771` (-65.8%) · `finished` `92/100 → 100/100` · `mean_overlap` `0.1266 → 0.8538` (6.7×) |
| **WSL (RTX 5090 32 GB)** | 정본 단위·회귀 테스트 스위트 (`0a9545f`) | `pytest -q` **178 passed, 0 failed** · 3계층 관측/보정 2회차 독립 검토 **CLEAN** |

### GitHub 발행 (2단계 승인 절차)

`envs/.env`의 `GIT_PAT_TOKEN`을 우선 사용하며, 없으면 로컬 git 인증을 사용합니다.

```bash
python3 -m scripts.publish --identity   # 커밋 전 작성자 확인 (--name, --email)
python3 -m scripts.publish              # dry-run 계획 확인
python3 -m scripts.publish --approved   # 사용자 승인 후 푸시
```
