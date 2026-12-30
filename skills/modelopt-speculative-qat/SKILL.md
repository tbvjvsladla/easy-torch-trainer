---
name: modelopt-speculative-qat
description: "[선택 스킬] NVIDIA Model-Optimizer로 DFlash/DFlash2/MTP/EAGLE3 추측 디코딩 드래프터 학습, QAT/QAD, Distillation, Pruning을 수행할 때 온디맨드로 로드한다."
---

# NVIDIA Model-Optimizer 특화 학습 (`modelopt-speculative-qat`)

> 이 스킬은 `skill-activation.yaml`에 등록된 **선택 특화 스킬**이다(전역 심볼릭 링크 금지).

## 핵심 판단 및 치명적 함정 (ModelOpt 코드베이스 분석 기반)

1. **DFlash2는 별도 파이프라인이 아닌 DFlash 변종** (`projector_type: dflash2`):
   - 필수 기하 4키(정수): `conv_kernel_size`(≤ `dflash_block_size`), `conv_group_size`(draft `hidden_size`의 약수), `selector_rank`, `selector_top_k`.
   - `training_seq_len`은 반드시 `dflash_block_size`의 배수여야 한다.
   - 비-Qwen3 타깃 모델에서 레시피 기본값 `dflash_mask_token_id: 151669`를 그대로 쓰면 침묵 오염 발생 → 반드시 타깃 vocab 내부의 미사용 예약 토큰 ID로 오버라이드한다.
   - Draft는 베이스 모델의 GQA/FFN 차원을 자동 상속하지 않으므로 `dflash_architecture_config`에 명시한다.
2. **목적함수 (`dflash_lk_loss_type`)**:
   - `ce` | `tv` | `lambda`(CE→수락률 어닐링). `lambda`/`tv`는 `dflash_self_logit_distillation: false`가 필수다.
   - `dflash_selector_loss_alpha == 0`이면 선택기 파라미터 미사용이므로 `ddp_find_unused_parameters: true` 유지.
3. **평가 함정 (`estimate_ar: false`)**:
   - DFlash2의 학습 중 내장 AR 추정은 candidate selector를 적용하지 않아 성능을 과소평가한다. 반드시 **체크포인트 export 후 실제 서빙 엔진(vLLM V2, BF16 고정)**에서 수락 길이(τ)와 출력 `tok/s`를 실측한다.
4. **Hidden-State 용량 폭증 방지**:
   - 오프라인 디스크 덤프(수십 TB)는 5K~20K 스모크에만 제한하고, 본 학습은 `data.mode=online` 또는 스트리밍 경로를 사용한다.
