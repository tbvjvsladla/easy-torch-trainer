# 작업수행규칙

## 1. 목적과 실행 순서

`easy-torch-trainer`는 대상 모델의 학습을 안정적이고 GPU 효율 높게 수행·관측·보정한다. 모든 학습 과업은 다음 순서를 따른다. 4~8단계는 `python3 -m scripts.pipeline --config output/<run_id>/run.yaml --validation <validation.jsonl>`가 순서대로 실행하고 증거를 `output/<run_id>/pipeline.json`에 남긴다. 임시 스크립트로 단계를 잇지 않는다. 실패하거나 끊기면 원인을 고친 뒤 같은 명령으로 이어간다. 끊긴 시도의 기록과 로그는 같은 파일에 남고, 남아 있던 컨테이너는 다음 시작 때 정리된다.

1. **테라포밍 확인**: `output/<topology>/manifest.yaml` 존재 및 `terraforming.complete == true` 확인. 미완료 시 학습을 시작하지 않고 온보딩 인터뷰를 제안한다.
2. **실행 방식(`build_method`) 강제**: `manifest.yaml`에 `build_method: native` (`docker_capable: false`)로 기록된 환경에서는 Docker 경로를 fail-closed 차단한다. `docker_capable: true`이면 `docker`를 우선한다. Docker 학습은 `docker/Dockerfile`(NGC PyTorch 기반 학습 전용 이미지)에서만 실행하고, 추론용 이미지에 얹지 않는다.
3. **모델·데이터 확보 게이트**: 원본 모델 가중치는 read-only로 취급한다. 부재 시 무인 자동 다운로드하지 않고 중단·보고 후 사용자 승인을 받는다.
4. **CPU-only 프리플라이트 (`--validate-only`)**: GPU 할당 전 `python3 -m trainer.cli preflight --config <cfg> --validate-only`로 매니페스트·경로·디스크·체크포인트 모드(`scratch` | `warm_start` | `resume`)를 검증한다. GPU 메모리는 CPU만으로 알 수 없으므로, 본 학습 전에 가장 긴 문항으로 3스텝을 학습해 확인한다(`fit` 단계).
5. **First-Step Health Check**: 첫 유효 옵티마이저 스텝(`TRAIN_STEP`)에서 유한 `loss`, 유한 `pre_clip_grad_norm`, `supervised_tokens > 0`, 체크포인트 로드 소스를 확인한다.
6. **3계층 능동 관측 및 2평면 자율 보정**:
   - **Layer 0 (학습용 HW 관측)**: `scripts/hw_watchdog.py`가 `train` 동안 `output/<run_id>/hw_telemetry.jsonl`에 GPU 온도·열 스로틀링·VRAM·호스트 RAM·디스크 여유를 기록한다(기존 노드 블랙박스와 무충돌 공존, `host_safety.training_hw_monitor.enabled: false`로 비활성화 가능).
   - **Layer 1 (수렴·발산 관측 및 보정)**: `trainer/safety.py`·`health.py`가 `<output_dir>/telemetry.jsonl`과 `checkpoint-<N>/health.json`에 5상태(`converging`/`plateau`/`spiking`/`diverging`/`lr_collapsed`)를 기록한다. 스파이크는 복합 조건(최소 절대 상승폭 + `grad_norm` 교차 검증 또는 급격한 손실 급등)으로 오탐을 차단하고, 누적 LR 하향이 상한(3회 또는 `0.125`)에 도달하면 `standalone` 포함 즉시 안전 체크포인트 저장 후 `gate_request.json`으로 중단(HITL)한다. 승인(`gate_decision.json`) 후 재개 시 붕괴 래치와 LR 하향 카운터를 초기화한다. 장기 학습(≥ 1시간 또는 `max_steps >= 500`) 시 에이전트는 주기 워치독(`schedule` cron)으로 GREEN/YELLOW/RED를 능동 점검한다.
   - **평면 1 (의미론 불변 · 항상 워커 자율)**: `micro_batch_size` ↓ + `grad_accum` ↑(유효 토큰 배치 유지), `gradient_checkpointing(use_reentrant=False)`, dataloader `num_workers`/`pin_memory`/prefetch, `packing`/`padding_free`/`use_liger_kernel`, NaN/Inf 스텝의 갱신 폐기(직전 정상 상태 유지, 최대 `max_nan_recoveries`회).
   - **평면 2 (의미론 변경 · 호출 형태 동적 분기)**: `learning_rate` 하향, `warmup_ratio` 연장, `max_length` 절단 조정, 목적함수/데이터 필터 변경.
     - `standalone` (기본 · 사용자 직접 기동): 로컬 정책 범위 내 자율 적용(상한 내) + 사후 브리핑 + `devlog` 기록. 상한 초과(`LR_COLLAPSE` 등) 시 안전 중단 + HITL 호출.
     - `orchestrated` (상위 오케스트레이터 연결 시): 안전 경계 중단 + 상위 오케스트레이터에 질문/게이트 JSON 상신, 승인 후 재개. `gate_decision.json`의 승인이 없으면 같은 명령으로도 이어지지 않는다.
7. **체크포인트 원자 커밋 & 평가**: 모델·옵티마이저·스케줄러·scaler·글로벌 스텝·RNG·데이터 커서를 원자적으로 저장하고, 복구 가능성(resume)과 peak VRAM·tokens/s·step time·손실, 패키지 버전, 이미지·데이터 해시를 기록한다.
8. **내보내기와 기능 검사**: 완성 모델은 `trainer.cli export`로 허깅페이스 표준 모델 폴더로 만든다. 텐서 이름·크기·자료형과 설정·토크나이저 파일은 원본 모델과 같아야 한다. 이어서 `trainer.cli evaluate`로 Transformers에서 불러오기·손실·답변 생성을 확인한다. **vLLM 등 추론 엔진 기동 검증은 이 프로젝트의 범위가 아니다**(`easy-vllm-simulator` 담당).

## 2. 과업 기록과 종료

- 과업은 `interview → plan → devlog → checklist` 4문서 한 묶음으로 연결한다.
- 프로세스 exit 0만으로 완료를 선언하지 않는다. 프리플라이트·First-step health·체크포인트·관측 근거를 `checklist`에 연결해 판정한다.
- 반복 실패(상한 초과)나 권한·목표 변경이 필요하면 `ESCALATE`로 사람(또는 상위 오케스트레이터)에게 넘긴다.
