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
3. **노드 블랙박스(호스트 안전체계: OOM · 열 · 전력 모니터링) 멱등성 확인**:
   - `scan_node.py`가 기존 호스트 안전체계(`easy-vllm-simulator` 설치분, `systemd-oomd`, `earlyoom`, `dcgm-exporter`, `pstore` 등)를 먼저 탐지한다.
   - **이미 설치·활성 상태가 확인되면 절대 덮어쓰거나 중복 설치하지 않고** `host_safety.installed: true`, `host_safety.detected_existing: true`, `host_safety.idempotent_skip: true`로 기록하고 건너뛴다.
   - 미설치 상태이면 사용자 Y/N 확인(HITL) 후에만 설치 여부를 확정한다.
4. **NAS 연동 및 모델·데이터셋 확보 모드 인터뷰 (`easy-vllm-simulator` 절차 계승)**:
   - **모델 확보 (`model_source`)**:
     - `managed`: 사전 배치된 관리 NAS 경로(`nas_model_path`, read-only 마운트).
     - `ephemeral`: 임시 HF 캐시(사용자 승인 후 다운로드).
     - `custom`: 사용자 지정 경로(`custom_model_paths`).
   - **데이터셋 확보 (`dataset_source`)**:
     - `shared_nas`: 오케스트레이터와 동일 NAS 마운트(`nas_dataset_path`, read-only 스트리밍 — 복사/GC 불필요).
     - `staged_chunk`: NAS 비연결·제한 디스크 환경(승인된 현재 청크만 스테이징 + 게이트 통과 후 이전 청크 GC).
     - `local_full`: 단독 기동 로컬 전체 데이터셋.
   - AI Hub 데이터셋을 찾거나 적재하는 일은 `aihub-dataset` 스킬을 따른다.
   - HF 토큰 등 비밀 키는 `manifest.yaml`에 적지 않고 로컬 `envs/.env`(비추적, 권한 600)에만 둔다.
5. **실행 모드 (`autonomy_policy`) 확정**: 단독 기동이면 `standalone`, 오케스트레이터 연결이면 `orchestrated`.

## 2. 불변식

- 무단 스캔·무단 모델/데이터 다운로드 금지.
- `manifest.yaml`이 하드웨어·경로·`build_method`의 단일 권위다. 헌장이나 스킬에 호스트 경로를 하드코딩하지 않는다.
- `build_method: native` 기록 상태에서 Docker 명령을 호출하면 즉시 fail-closed 중단한다.
