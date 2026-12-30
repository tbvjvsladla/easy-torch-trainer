---
name: hf-sft-peft
description: "Hugging Face Transformers, TRL SFTTrainer, PEFT LoraConfig를 사용해 Full SFT 및 LoRA 파인튜닝을 구성·실행·디버깅할 때 사용한다."
---

# Hugging Face SFT & LoRA 파인튜닝 (`hf-sft-peft`)

## 1. 기본 원칙 (Hugging Face `trl-training` 패턴)

- **대화형 데이터셋 포맷**: `{"messages": [{"role": "user"|"assistant"|"system", "content": "..."}]}` 또는 `{"prompt": ..., "completion": ...}` JSONL을 표준으로 사용한다.
- **Chat template 이중 적용 금지**: `SFTTrainer`가 토크나이저의 chat template을 자동 적용하므로 전처리에서 템플릿을 수동 중복 적용하지 않는다.
- **답변만 학습 (`data.assistant_only_loss`, 기본 `true`)**: 러너가 형식에 맞춰 적용한다. `messages`는 assistant 발화만, `prompt`/`completion`은 completion만 손실에 넣는다. 답변 구분이 없는 `text` 데이터(추가 사전학습 등)는 오류로 멈추므로 `false`로 명시한다. 템플릿에 `{% generation %}` 태그가 없으면 TRL이 알려진 모델은 자동 보완하고, 그 밖에는 오류를 낸다.
- **잘린 답변 확인**: TRL은 답변이 `max_length` 밖으로 모두 잘린 문항을 경고 없이 뺀다. 러너가 이를 세어 경고하고 `run_summary.json`의 `dropped_samples`에 남긴다(`packing` 사용 시 제외). 일부만 잘린 답변은 세지 않으므로, 긴 원문이 앞에 오는 데이터는 `trainer.cli inspect`로 길이를 먼저 본다.

## 2. LoRA vs Full SFT 선택 기준 (1B~7B sLLM 단일 GPU 기준)

| 항목 | LoRA (`method: lora`) | Full SFT (`method: full_sft`) |
|---|---|---|
| 메모리/속도 | 낮은 VRAM, 빠른 반복 검증(1차 기준선 권장) | 전체 가중치+옵티마이저 상태(BF16 + AdamW 8-bit 또는 `gradient_checkpointing` 권장) |
| 학습률 시작점 | `1e-4 ~ 2e-4` (cosine/linear, `warmup_ratio=0.03`) | `1e-5 ~ 3e-5` (과적합·망각 주의) |
| 주의 | 어댑터는 FP32로 학습된다 | 가중치 자체가 BF16이라 작은 갱신이 반올림으로 사라진다(실측: 학습률 2e-5, 4스텝 후 19.4%만 변경). 프리플라이트가 `FULL_SFT_BF16_ROUNDING`으로 경고하며, 해결 전에는 쓰지 않는다 |
| 핵심 옵션 | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]` | `gradient_checkpointing=True` (`use_reentrant=False`), `bf16=True` |

## 3. 학습 후 내보내기·기능 검사

```bash
python3 -m trainer.cli export --base <원본 모델> --adapter <output_dir>/final --output models/<이름> --base-model-id Qwen/Qwen3-1.7B
python3 -m trainer.cli evaluate --model models/<이름> --data <validation.jsonl> --answers output/<이름>/answers.jsonl
```

- `export`는 fp32에서 병합한 뒤 원본 자료형으로 저장하고, 가중치 외 파일은 원본을 그대로 복사한다. 텐서 구성이 원본과 다르거나 바뀐 가중치가 없으면 오류로 멈춘다.
- `evaluate`는 답변 토큰의 손실과 통계만 출력한다. 같은 검증 파일로 원본 모델도 재서 비교한다. 생성 답변은 데이터 문장을 담을 수 있으므로 파일에만 쓴다.
- **손실만으로 합격을 판정하지 않는다.** 손실이 절반으로 줄어도 근거 없는 내용을 지어낼 수 있다. `finished`(스스로 끝낸 답), `repeating`(같은 말을 되풀이하는 답)을 원본 모델과 비교하고, 100건 이상 생성한다(`--num-answers 100`).
- 법률 데이터는 질문에 준 원문에 없는 조문을 인용하는지 센다. 정답 데이터에도 그런 답이 많으면 모델이 조문 번호를 지어내는 법을 배우므로, 학습 전에 정답부터 검사한다.
  ```bash
  python3 -m scripts.legal_citations output/<이름>/answers.jsonl
  ```
  이 수가 0에 가까워도 조문이 맞다는 뜻은 아니다. 판결문에 적힌 무관한 조문(예: 제1심 인용 근거인 민사소송법 420조)을 골라 댈 수 있으므로, 일부는 법령 원문과 대조한다.

## 4. 처리량·메모리 최적화 노브

- `packing=True` / `padding_free=True`(FlashAttention 환경)로 패딩 토큰 낭비를 줄인다.
- 길이가 제각각인 긴 문항은 `per_device_train_batch_size: 1`에 누적을 늘리는 편이 빠르다. 패딩이 없어지기 때문이며, 유효 배치는 같다(실측: 1건당 0.49초 → 0.38초).
- `use_liger_kernel=True`(설치된 경우)로 fused cross-entropy 피크 메모리를 절감한다.
- 실행 전 반드시 설치된 `transformers`/`trl`/`peft`/`torch` 버전과 실제 `--help`/시그니처를 확인한다(버전 간 인자명 차이로 실패하지 않도록).
