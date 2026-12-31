---
name: terraforming_node
description: "새 GPU 호스트를 온보딩·스캔해 output/<topology>/manifest.yaml을 확정하고, 실행 방식(docker 우선 / native 시 docker 차단), 노드 블랙박스(OOM·열·전력) 멱등 설치, NAS 모델·데이터 확보 모드를 설정할 때 사용한다."
---

# 노드 테라포밍 · 블랙박스 · NAS 온보딩 (`terraforming_node`)

## 1. 온보딩 순서 (미테라포밍 시 능동 제안)

`output/<topology>/manifest.yaml`이 없거나 `terraforming.complete != true`이면, 학습에 착수하기 전에 사용자와 아래 인터뷰를 먼저 진행한다.

1. **토폴로지 확인**: 단일 노드(`single`) vs 멀티 노드(`multi`, 예: DGX Spark 2노드).
2. **하드웨어·실행 방식 스캔 승인**: 사용자 승인 후 `python3 scripts/scan_node.py --topology <single|multi> --write-manifest`를 실행한다.
   - **실행 방식(`build_method`) 계약**:
     - `docker info` 통과 → **`build_method: docker` (`docker_capable: true`) 우선 선택**.
     - Docker 불가(venv 전용) → **`build_method: native` (`docker_capable: false`)**로 기록하며, 이후 **Docker 실행 경로는 fail-closed 차단**한다.
3. **노드 블랙박스(호스트 안전체계: OOM · 열 · 전력 모니터링) 멱등성 확인 + Layer-0 학습 HW 관측 레이어**:
   - `scan_node.py`가 기존 호스트 안전체계(`easy-vllm-simulator` 설치분, `systemd-oomd`, `earlyoom`, `dcgm-exporter`, `pstore` 등)를 먼저 탐지한다.
   - **이미 설치·활성 상태가 확인되면 절대 덮어쓰거나 중복 설치하지 않고** `host_safety.installed: true`, `host_safety.detected_existing: true`, `host_safety.idempotent_skip: true`로 기록하고 건너뛴다.
   - 미설치 상태이면 사용자 Y/N 확인(HITL) 후에만 설치 여부를 확정한다.
   - **추가 레이어 (`host_safety.training_hw_monitor`)**: 기존 OS 블랙박스와 충돌 없이 공존하는 학습 전용 실시간 HW 관측 레이어(`scripts/hw_watchdog.py`, 무-sudo)를 `manifest.yaml`에 함께 기록한다. `scripts.pipeline`의 `train` 단계 동안 `enabled: true`일 때 GPU 온도(`temp_warn_c`/`temp_crit_c`), 열 스로틀링, VRAM, 호스트 RAM(`host_ram_warn_mib`/`host_ram_crit_mib`), 체크포인트 출력 경로의 디스크 여유(`disk_warn_gib`/`disk_crit_gib`)를 `output/<run_id>/hw_telemetry.jsonl`에 기록해 `training-observe-recover` 워치독에 제공한다.
4. **NAS 연동 및 모델·데이터셋 확보 모드 인터뷰 (`easy-vllm-simulator` 절차 계승)**:
   - **모델 확보 (`model_source`)**:
     - `managed`: 사전 배치된 관리 NAS 경로(`nas_model_path`, read-only 마운트).
     - `ephemeral`: 임시 HF 캐시(사용자 승인 후 다운로드).
     - `custom`: 사용자 지정 모델 루트 경로(`custom_model_path`).
   - **데이터셋 확보 (`dataset_source`) — `nas` | `custom` 2종만 질문한다**:
     - `nas`: 공유 NAS 경로(`nas_dataset_path`). Full 데이터셋이면 전체 학습, Chunk 데이터셋이면 청크 학습 후 다음 데이터 요청. **이전 데이터를 삭제하지 않는다**.
     - `custom`: 로컬/사용자 지정 경로(`custom_dataset_path`). Full 데이터셋이면 전체 학습, Chunk 데이터셋이면 청크 학습 후 **다음 청크를 수신한 뒤 이전 청크를 삭제**한다.
     - *(금지)* 초기화 인터뷰에서 `standalone` vs `orchestrated` 실행 모드나 `full` vs `chunk` 여부를 고정 선택지로 묻지 않는다. 기본은 단독 기동이며 오케스트레이터가 연결되면 자동으로 오케스트레이션 모드로 동작하고, Full/Chunk는 경로의 데이터셋 구조로 판별한다.
   - AI Hub 데이터셋을 찾거나 적재하는 일은 `aihub-dataset` 스킬을 따른다.
   - HF 토큰 등 비밀 키는 `manifest.yaml`에 적지 않고 로컬 `envs/.env`(비추적, 권한 600)에만 둔다.

## 2. 불변식

- 무단 스캔·무단 모델/데이터 다운로드 금지.
- `manifest.yaml`이 하드웨어·경로·`build_method`의 단일 권위다. 헌장이나 스킬에 호스트 경로를 하드코딩하지 않는다.
- `manifest.yaml`에는 모델·데이터셋의 **루트 경로(색인 기준 디렉터리)**만 기록한다. 해당 경로 아래의 개별 모델·데이터셋 목록을 열거하지 않는다(모델·데이터는 수시로 추가·삭제되므로 실행 시 루트에서 동적 색인한다).
- `build_method: native` 기록 상태에서 Docker 명령을 호출하면 즉시 fail-closed 중단한다.
