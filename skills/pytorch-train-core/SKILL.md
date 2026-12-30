---
name: pytorch-train-core
description: "PyTorch 학습 루프, AMP(BF16/FP16), 분산 전략(단일 GPU/DDP/FSDP2), 체크포인트(scratch/warm_start/resume), CPU-only --validate-only 프리플라이트 및 First-step health check를 설계·실행할 때 사용한다."
---

# PyTorch 학습 코어 · 프리플라이트 · 분산 전략 (`pytorch-train-core`)

## 0. 학습 컨테이너 (`build_method: docker`)

```bash
python3 -m scripts.container build                                   # NGC PyTorch 기반 이미지 빌드
python3 -m scripts.container run -- python3 -m trainer.cli train --config <run.yaml>
```

- 저장소와 NAS는 호스트와 같은 경로로 연결되고 NAS는 읽기 전용이다. 그래서 설정 파일 하나를 호스트 프리플라이트와 컨테이너 학습에 그대로 쓴다.
- 네트워크는 기본으로 막혀 있다. W&B 기록이 필요할 때만 `run --network`를 쓴다.
- 라이브러리 버전은 `docker/requirements.txt`에서 고정한다. PyTorch는 NGC 빌드를 쓰므로 적지 않는다. 버전을 바꾸면 이미지를 다시 빌드하고 로컬에 `tests/`(비추적)가 있으면 그 안에서 `python3 -m pytest -q tests`를 통과시킨다.

## 1. 분산 전략 결정 트리 (NeMo AutoModel 패턴)

| 환경 / 모델 규모 | 권장 전략 | 핵심 주의사항 |
|---|---|---|
| 단일 GPU (`world_size == 1`) | 분산 래퍼 미사용(단일 프로세스) | 불필요한 DDP/FSDP 오버헤드 금지 |
| 단일 노드 멀티 GPU | `fsdp2` 기본 (`ddp`는 단순 소형 모델) | 모든 rank가 동일한 collective 순서로 진입해야 함 |
| 멀티 노드 / 70B+ / 장문 8K+ | `fsdp2` + TP/PP/CP(`cp_size > 1`) | 이종 GPU(예: RTX PRO 6000 + GB10) 간 WAN 동기 DDP 금지 |

## 2. 필수 3단계 착수 게이트 (TorchSpec 패턴)

한 과업 전체(프리플라이트 → 메모리 확인 → 원본 평가 → 학습 → 재개 시험 → 내보내기 → 평가)는 한 명령으로 실행한다. 단계별 판정은 `output/<run_id>/pipeline.json`에 남는다.

```bash
python3 -m scripts.pipeline --config output/<run_id>/run.yaml --validation <validation.jsonl>
```

- 재개 시험은 마지막 스텝 전의 체크포인트에서 이어 학습해 손실을 비교한다. `save_steps`를 `max_steps`보다 조금 작은 배수로 두면 짧게 끝난다(예: 250스텝이면 120).
- 설정·학습 데이터·이미지를 바꾸면 새 `run_id`를 쓴다. 같은 원본 모델의 평가는 `--base-report`로 재사용한다.

1. **CPU-only 프리플라이트 (`--validate-only`)**:
   ```bash
   python3 -m trainer.cli preflight --config <run.yaml> --validate-only --json
   ```
   GPU 할당 전에 매니페스트 스키마, `build_method` 계약, 모델/데이터 경로 존재 여부(무인 다운로드 차단), 디스크/VRAM 예산, `checkpoint.mode` 일관성을 검증한다. 실패 시 즉시 중단한다.
2. **체크포인트 모드 엄격 구분**:
   - `scratch`: `load_path=null`, `restores_optimizer=false`
   - `warm_start`: 가중치만 로드(`restores_optimizer=false`, 새 옵티마이저/LR)
   - `resume`: 장애 복구·재개(`load_path` 필수, `restores_optimizer=true`, 모델+옵티마이저+스케줄러+RNG+데이터 커서 복원)
3. **First-Step Health Check**:
   러너가 자동으로 수행하고(`trainer/health.py`), 하나라도 어긋나면 체크포인트를 저장하기 전에 오류로 멈춘다. 통과한 값은 `run_summary.json`의 `first_step`에 남는다.
   첫 유효 옵티마이저 스텝 로그(`TRAIN_STEP step=<N> loss=<L> pre_clip_grad_norm=<G> supervised_tokens=<T> peak_vram_mib=<V> tokens_per_sec=<S>`)에서 다음 4가지를 확인한다:
   - `loss`가 유한(not NaN/Inf)
   - `pre_clip_grad_norm`이 유한
   - `supervised_tokens > 0` (chat template/truncation 침묵 탈락 방지)
   - 의도한 `checkpoint.mode`와 실제 로드 상태 일치 (`resume`은 스텝과 옵티마이저 상태 복원, `warm_start`는 `load_path`와 `model_name_or_path`가 같은 경로)

## 3. 정밀도 및 체크포인트 원칙

- Blackwell(`sm_120`/`sm_121`) 및 Ampere+ GPU에서는 기본 `bfloat16`을 우선한다.
- Activation checkpointing은 `use_reentrant=False`를 기본으로 한다.
- 체크포인트는 임시 경로 기록 → 검증 → 원자적 교체를 지키며, 저장뿐 아니라 실제 `--resume` 복원까지 검증한다.
