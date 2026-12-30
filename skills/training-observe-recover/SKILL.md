---
name: training-observe-recover
description: "학습 중 손실 스파이크, NaN/Inf, 기울기 폭주, CUDA OOM, 낮은 GPU 사용률·MFU·I/O 병목을 관측·진단하고, 승인된 2평면 자율 보정 정책에 따라 복구할 때, 그리고 W&B(wandb) 실험 추적을 켜거나 점검할 때 사용한다."
---

# 학습 관측 · 장애 진단 · 2평면 자율 보정 (`training-observe-recover`)

## 1. 필수 관측 지표 (매 로깅 스텝)

- 수치/학습: `loss`(주의: HF Trainer는 기본값 `logging_nan_inf_filter`로 NaN/Inf 손실을 로그에서 정상 숫자로 바꾼다), `pre_clip_grad_norm`(HF 로그의 `grad_norm`이 클리핑 전 값이다. `on_pre_optimizer_step`은 클리핑 **후** 실행되므로 거기서 재지 않는다), `learning_rate`, `supervised_tokens`, `nonfinite_count`.
- 시스템/효율: `peak_vram_mib`, `step_time_sec`, `data_wait_sec`, `tokens_per_sec`, GPU 온도·전력(`nvidia-smi` / DCGM).

## 2. 2평면 자율 보정 경계

러너가 매 스텝을 가중치에 반영하기 **직전에** 판정하고(`trainer/health.py`), 아래 상황은 스스로 처리한다. 한 일은 `run_summary.json`의 `interventions`에 스텝 번호와 이유로 남으므로, 학습이 끝나면 반드시 확인하고 `devlog`에 옮긴다.

| 상황 | 러너의 처리 |
|---|---|
| NaN/Inf 손실·기울기 | 그 스텝의 갱신을 버린다. 4번째에는 오류로 멈춘다 |
| 손실이 평균의 2배를 넘는 스텝이 3번 이어짐 | `standalone`: 학습률을 절반으로 낮추고 계속한다. `orchestrated`: 저장하고 멈춘 뒤 승인을 기다린다(아래) |
| 학습률을 낮춘 뒤에도 급등이 3번 더 이어지거나 그대로 학습이 끝남 | 가중치가 손상된 것으로 보고 마지막 정상 체크포인트로 돌아가 학습률을 1/4로 낮춰 다시 시작한다(`orchestrated`는 승인 후). 4번째에는 `DIVERGED` 오류로 멈춘다 |
| `CUDA OOM` | 배치를 줄이고 누적을 늘려 마지막 체크포인트부터 다시 시작한다. 배치 1에서도 부족하면 오류로 멈춘다 |
| FP16 오버플로 | 스케일러에 맡긴다. 17번 이어지면 오류로 멈춘다 |

급등 중에 저장한 체크포인트는 `health.json`에 `healthy: false`로 표시되고, 이어 갈 때 쓰지 않는다.

**`orchestrated` 승인 방법**: 러너는 `<output_dir>/gate_request.json`에 이유와 제안(`continue_from`, `learning_rate_factor`)을 남기고 `status: waiting_for_gate`로 끝난다. 상위 오케스트레이터가 같은 폴더에 `gate_decision.json`을 쓰면 같은 명령으로 이어진다. 에이전트가 스스로 승인하지 않는다.

```json
{"step": 17, "approved": true}
```

`step`은 요청의 값과 같아야 한다. 제안과 다른 학습률을 쓰려면 `"learning_rate_factor": 0.1`처럼 더한다(1 이하). 반영된 요청과 결정은 `gate_*.step-17.json`으로 남는다.

단일 프로세스 기준으로만 검증했다. 여러 GPU에서는 프로세스마다 판정이 갈릴 수 있으므로 먼저 시험한다.

- **평면 1 (의미론 불변 · 항상 워커 자율)**:
  - `CUDA OOM` (forward/backward/activation 단계): `per_device_train_batch_size` 절반 축소 + `gradient_accumulation_steps` 2배 증가(유효 배치 불변), `gradient_checkpointing=True`(`use_reentrant=False`) 활성화 후 재개.
  - `Data-bound` (`data_wait_sec` 비중 과다): `dataloader_num_workers`, `pin_memory`, `prefetch_factor`, `packing` 튜닝.
  - `NaN/Inf` 감지: 옵티마이저 스텝 스킵(최대 `max_nan_recoveries=3`). 가중치가 이미 오염된 경우에만 직전 정상 체크포인트에서 `--resume`으로 재개한다.
- **평면 2 (의미론 변경 · 모드별 분기)**:
  - `learning_rate` 하향, `warmup_ratio` 연장, `max_length` 축소, 데이터 샘플 격리·목적함수 변경.
  - `standalone` 모드: 로컬 정책 범위 내 자율 적용 + `devlog`에 개입 전후 수치 기록.
  - `orchestrated` 모드: 안전 경계에서 중단하고 진단·보정 패치 제안을 질문/게이트 JSON으로 상신 후 승인 대기.

## 3. 빠른 장애 진단표 (ModelOpt Triage 계승)

| 증상 / 오류 패턴 | 주요 원인 | 대응 |
|---|---|---|
| 가중치 로드 중 `CUDA OOM` | 모델 자체 크기가 VRAM 초과 | `max_length` 축소로 해결 불가 → 정밀도(BF16/QLoRA) 또는 FSDP2/TP 전환 |
| Forward/Backward 중 `CUDA OOM` | 활성치·배치·시퀀스 압력 | 평면 1: micro-batch ↓ + grad_accum ↑ + `gradient_checkpointing(use_reentrant=False)` |
| `supervised_tokens == 0` | `max_length` 절단으로 응답부 유실 또는 chat template 불일치 | 데이터 길이 감사 실행(`trainer.cli inspect`) 및 `max_length`/템플릿 교정 |
| 지속적 Loss Spike (> 2× EMA) 또는 `pre_clip_grad_norm` 폭주 | 과도한 LR, 오염된 샘플, FP16 오버플로 | BF16 확인, 직전 체크포인트 복구, 해당 샘플 ID 점검 → 평면 2 LR/warmup 보정 |
| GPU Util 낮음 · `data_wait_sec` 높음 | NAS/디스크 I/O 또는 토크나이징 병목 | 로컬 캐시·`num_workers`·사전 토크나이징·`packing=True` 점검 |
| 동일 오류 3회 반복 | 구조적 설정/하드웨어 결함 | 무한 재시도 금지 → `ESCALATE` 보고 |

## 4. 실험 추적 (W&B)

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
- **판정 근거**: 복구 판단은 로컬 로그로 한다. W&B는 비교·열람용이며 접속이 끊겨도 로컬 기록이 정본이다.
