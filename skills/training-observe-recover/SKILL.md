---
name: training-observe-recover
description: "학습 중 수렴·정체(plateau)·손실 스파이크·NaN/Inf·기울기 폭주·LR 붕괴·CUDA OOM·낮은 GPU 사용률·I/O 병목을 능동 관측·진단하고, 승인된 2평면 자율 보정 및 주기 워치독·HITL 정책에 따라 복구할 때, 그리고 W&B(wandb) 실험 추적을 켜거나 점검할 때 사용한다."
---

# 학습 수렴 관측 · 장애 진단 · 2평면 자율 보정 (`training-observe-recover`)

> **역할 경계 (3계층 관측 체계의 Layer 1)**:
> - **Layer 0 (`terraforming_node` + `scripts/hw_watchdog.py`)**: GPU 온도·전력 스로틀링·VRAM·호스트 RAM·출력 경로 디스크 여유를 `output/<run_id>/hw_telemetry.jsonl`에 기록(`host_safety.training_hw_monitor.enabled`로 제어).
> - **Layer 1 (`training-observe-recover` + `trainer/safety.py`·`health.py`)**: 학습이 **올바른 방향으로 수렴(converging)**하는지, **정체(plateau)·스파이크(spiking)·발산(diverging)·LR 붕괴(lr_collapsed)**에 빠지는지 관측·자율 보정·능동 보고.
> - **Layer 2 (`progress-monitor`)**: 다중 실험·청크 캠페인의 셀(cell)·단계(phase) 관리 및 게이트 오케스트레이션.

## 1. 5상태 수렴 관측 모델 & 필수 지표

러너(`trainer/health.py`)는 매 로깅 스텝·개입·체크포인트마다 `<output_dir>/telemetry.jsonl`에 구조화 지표를 기록하고, 체크포인트마다 `checkpoint-<N>/health.json`에 추세 요약을 남긴다.

- **핵심 관측 지표**: `loss`(HF Trainer 기본값 `logging_nan_inf_filter` 우회 실측), `ema_loss`, `pre_clip_grad_norm`(클리핑 직전 측정값), `ema_grad_norm`, `learning_rate`, `cumulative_lr_factor`, `lr_reductions`, `supervised_tokens`, `convergence_state`, `peak_vram_mib`, `step_time_sec`.
- **5상태 수렴 분류 (`convergence_state`)**:
  1. `converging`: 손실이 정상 범위에서 하강 중(재시작 후 정상 스텝을 관측하면 `diverging`에서 복귀).
  2. `plateau`: 체크포인트 구간 평균 손실 개선이 `plateau_min_delta`(기본 `0.005`) 미만으로 `plateau_patience`(기본 `4`체크포인트)회 연속 정체.
  3. `spiking`: **복합 조건** 충족 — `loss > max(ema * 2.0, ema + 0.35)` **AND** (`pre_clip_grad_norm > 2.5 * ema_grad_norm` OR `loss > ema + 1.0`). 이종 데이터(단답형+서술형 혼합)에서 `grad_norm`이 정상인 도메인 전환 배치는 오탐하지 않는다.
  4. `diverging`: LR 하향 후에도 손실이 회복되지 않거나 롤백 재시작 직후 회복 확인 전 상태.
  5. `lr_collapsed`: 누적 LR 하향이 `max_lr_reductions=3` 또는 `cumulative_lr_factor < 0.125`(1/8)에 도달. 무제한 LR 반감을 금지하고 안전 체크포인트 저장 후 `gate_request.json`으로 중단(HITL 호출).

## 2. 2평면 자율 보정 경계

러너가 매 스텝을 가중치에 반영하기 **직전에** 판정하고(`trainer/health.py`), 한 일은 `run_summary.json`의 `interventions`와 `telemetry.jsonl`에 남는다.

| 상황 | 러너의 처리 |
|---|---|
| NaN/Inf 손실·기울기 | 그 스텝의 갱신을 버린다. 4번째에는 오류로 멈춘다 |
| 복합 스파이크가 3스텝 이어짐 | `standalone`: 학습률을 절반(`0.5×`)으로 낮추고 계속한다(최대 3회, 누적 하한 `0.125`). `orchestrated`: 저장하고 멈춘 뒤 승인을 기다린다 |
| `LR_COLLAPSE_GUARD` (누적 LR 하향 3회 또는 `0.125` 미만 도달) | **`standalone` 포함 즉시 중단**: 안전 체크포인트 저장 + `gate_request.json`(`learning_rate_factor: 1.0` 기본 제안) 생성 후 사람/오케스트레이터에게 에스컬레이션 |
| 학습률을 낮춘 뒤에도 급등이 이어지거나 그대로 끝남 | 가중치가 손상된 것으로 보고 마지막 정상 체크포인트로 돌아가 학습률을 `0.25×`로 낮춰 재시작(`orchestrated`는 승인 후). 4번째에는 `DIVERGED` 오류로 멈춘다 |
| `CUDA OOM` | 배치를 줄이고 누적을 늘려 마지막 체크포인트부터 재시작. 배치 1에서도 부족하면 오류로 멈춘다 |
| FP16 오버플로 | 스케일러에 맡긴다. 17번 이어지면 오류로 멈춘다 |

급등 또는 `LR_COLLAPSE` 중에 저장한 체크포인트는 `health.json`에 `healthy: false`로 표시된다.

**`orchestrated` / `LR_COLLAPSE` 승인 방법**: `<output_dir>/gate_request.json`을 확인하고 같은 폴더에 `gate_decision.json`을 쓴 뒤 같은 명령으로 이어간다. 에이전트가 스스로 승인하지 않는다. 승인 후 재개 시 러너가 붕괴 래치와 LR 하향 카운터를 초기화해 새 예산을 적용한다.

```json
{"step": 17, "approved": true, "learning_rate_factor": 1.0}
```

단일 프로세스 기준으로만 검증했다. 여러 GPU에서는 프로세스마다 판정이 갈릴 수 있으므로 먼저 시험한다.

## 3. 장기 학습 능동 워치독 루프 (수동 질의 대기 금지)

예상 소요 시간 **1시간 이상** 또는 **`max_steps >= 500`**인 장기 학습을 백그라운드로 실행할 때, 에이전트는 1회성 알림에만 의존하지 않고 **주기적 워치독(`schedule` cron, 기본 30~60분 또는 체크포인트 예상 주기)**을 함께 등록한다. 학습 종료 시 워치독을 해제한다.

매 주기마다 아래 3개 원시 파일을 감사한다:
- `<output_dir>/telemetry.jsonl` (수렴·LR·개입 추이)
- 최신 `checkpoint-*/health.json` (`convergence_state`, `interval_mean_loss`, `cumulative_lr_factor`)
- `output/<run_id>/hw_telemetry.jsonl` (GPU 온도·열 스로틀링·VRAM·호스트 RAM·디스크 여유)

**3단계 능동 대응 규칙**:
- **GREEN (`converging`, 개입 0건, HW `ok`)**: 불필요한 중단 없이 유지하되 주요 마일스톤(25%·50%·75%·완료)에서만 간결 브리핑.
- **YELLOW (평면 1 또는 경미한 평면 2 자율 보정 1회 완료 후 안정화)**: 자동 조치 내역과 보정 후 안정화 수치를 **사후 브리핑**.
- **RED (`lr_collapsed`, 반복 개입 ≥ 2회, `plateau` 지속, `diverging`, 프로세스 hang > 10분, HW `crit` 지속)**: 즉시 안전 중단 또는 경보 발령 후 원인·대안을 제시해 **능동 HITL 호출**.

## 4. 빠른 장애 진단표 (ModelOpt Triage 계승)

| 증상 / 오류 패턴 | 주요 원인 | 대응 |
|---|---|---|
| 가중치 로드 중 `CUDA OOM` | 모델 자체 크기가 VRAM 초과 | 정밀도(BF16/QLoRA) 또는 FSDP2/TP 전환 |
| Forward/Backward 중 `CUDA OOM` | 활성치·배치·시퀀스 압력 | 평면 1: micro-batch ↓ + grad_accum ↑ + `gradient_checkpointing(use_reentrant=False)` |
| `supervised_tokens == 0` | `max_length` 절단으로 응답부 유실 또는 chat template 불일치 | `trainer.cli inspect` 길이 감사 및 필터링/템플릿 교정 |
| 복합 Loss+Grad Spike 또는 `LR_COLLAPSE` | 과도한 LR, 오염된 샘플, 이종 도메인 불균형 | 직전 정상 체크포인트 확인, LR·데이터 구성 재설계 → HITL 보고 |
| `plateau` 지속 | LR 과소 또는 데이터 반복/포화 | 체크포인트 평가(`evaluate`)로 조기 종료 또는 LR 스케줄 조정 판단 |
| GPU Util 낮음 · `data_wait_sec` 높음 | NAS/디스크 I/O 또는 토크나이징 병목 | 로컬 캐시·`num_workers`·사전 토크나이징·`packing=True` 점검 |
| HW `crit` (`temp >= 92°C`, `hw_thermal_slowdown`, `disk_free <= 30GiB`, `host_ram <= 1024MiB`) | 호스트 냉각·디스크·RAM 압박 | 사용자에게 `sudo nvidia-smi -pl <W>` 전력 제한·디스크 정리 등 호스트 조치 안내 |

## 5. 실험 추적 (W&B)

기본값은 추적 없음(`none`)이다. 외부 전송이므로 사용자가 원하는 실행에서만 run config에 켠다.

```yaml
tracking:
  report_to: wandb              # none | wandb
  project: easy-torch-trainer   # 생략 가능
  entity: null                  # 생략하면 계정 기본 entity
```

- **키**: `envs/.env`의 `WANDB_API_KEY`(CoreWeave Forge 발급 키). 키가 없으면 프리플라이트가 `WANDB_API_KEY_MISSING`으로 차단한다. 키 값을 출력하거나 config에 적지 않는다.
- **패키지**: 실제 학습 환경(컨테이너 또는 venv)에 `wandb>=0.31`이 필요하다. 이 버전부터 Forge가 기본 접속 주소다.
- **전송 범위**: 지표, GPU 사용률·온도·전력, 학습 설정(모델·출력 경로 포함)만 보낸다. 콘솔 출력, 코드, git 상태, 호스트 이름, 모델 가중치는 `trainer/tracking.py`가 강제로 끈다. 데이터 샘플이 콘솔에 찍힐 수 있으므로 이 제한을 풀지 않는다.
- **판정 근거**: 복구 판단은 로컬 로그(`telemetry.jsonl`, `health.json`, `pipeline.json`)로 한다. W&B는 비교·열람용이며 접속이 끊겨도 로컬 기록이 정본이다.
